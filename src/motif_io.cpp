#include "motif_io.hpp"
#include "common.hpp"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace motif {

namespace {

// Exact discrete dynamic-programming PWM score distribution (TFMPvalue, Touzet & Varre 2007)!
// Computes exact P(Score >= s) across 256 quantized bins spanning [min_score .. max_score],
// AND returns exact raw score threshold for target p_cutoff (e.g. 1e-4).
static void compute_exact_tfmpvalue_cdf(MotifMatrix& m, const double bg[4], double p_cutoff) {
    // Discretize PWM scores with fine stepGRAN = 0.02 bits (~2000-4000 DP states -> <0.05 ms/motif!)
    const double gran = 0.02;
    int q[MAX_MOTIF_LEN][4];
    int qmin_tot = 0, qmax_tot = 0;
    for (int j = 0; j < m.length; ++j) {
        int lo = 1000000, hi = -1000000;
        for (int b = 0; b < 4; ++b) {
            int v = static_cast<int>(std::llround(static_cast<double>(m.pwm[j * 4 + b]) / gran));
            q[j][b] = v;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        qmin_tot += lo;
        qmax_tot += hi;
    }
    int span = std::max(1, qmax_tot - qmin_tot + 1);
    std::vector<double> dp(static_cast<size_t>(span), 0.0);
    std::vector<double> nxt(static_cast<size_t>(span), 0.0);
    dp[static_cast<size_t>(-qmin_tot >= 0 && -qmin_tot < span ? 0 : 0)] = 0.0; // init below

    // Track running [cur_lo .. cur_hi] so DP stays exact & shifted cleanly
    int cur_lo = 0, cur_hi = 0;
    std::vector<double> dist(1, 1.0);
    for (int j = 0; j < m.length; ++j) {
        int jlo = std::min({q[j][0], q[j][1], q[j][2], q[j][3]});
        int jhi = std::max({q[j][0], q[j][1], q[j][2], q[j][3]});
        int nlo = cur_lo + jlo;
        int nhi = cur_hi + jhi;
        std::vector<double> nd(static_cast<size_t>(nhi - nlo + 1), 0.0);
        for (int s = cur_lo; s <= cur_hi; ++s) {
            double p = dist[static_cast<size_t>(s - cur_lo)];
            if (p == 0.0) continue;
            for (int b = 0; b < 4; ++b) {
                nd[static_cast<size_t>((s + q[j][b]) - nlo)] += p * bg[b];
            }
        }
        cur_lo = nlo;
        cur_hi = nhi;
        dist.swap(nd);
    }

    // Reverse cumulative sum: tail[idx] = P(Score >= (cur_lo + idx) * gran)
    std::vector<double> tail(dist.size(), 0.0);
    double acc = 0.0;
    for (int i = static_cast<int>(dist.size()) - 1; i >= 0; --i) {
        acc += dist[static_cast<size_t>(i)];
        tail[static_cast<size_t>(i)] = std::min(1.0, std::max(1e-30, acc));
    }

    // Find lowest score s with P(Score >= s) <= p_cutoff
    m.p_thresh_score = m.max_score;
    for (int i = 0; i < static_cast<int>(tail.size()); ++i) {
        if (tail[static_cast<size_t>(i)] <= p_cutoff) {
            m.p_thresh_score = static_cast<float>((cur_lo + i) * gran);
            break;
        }
    }

    // Populate 256-bin log10(p) lookup table spanning [min_score .. max_score]
    double range = std::max(1e-6, static_cast<double>(m.max_score - m.min_score));
    for (int bin = 0; bin < PVAL_BINS; ++bin) {
        double s_val = static_cast<double>(m.min_score) + range * (static_cast<double>(bin) / static_cast<double>(PVAL_BINS - 1));
        int qi = static_cast<int>(std::llround(s_val / gran)) - cur_lo;
        qi = std::max(0, std::min(static_cast<int>(tail.size()) - 1, qi));
        m.log10_pval_cdf[bin] = static_cast<float>(std::log10(tail[static_cast<size_t>(qi)]));
    }
}

static std::string extract_info_field(const std::string& info, const char* key) {
    size_t klen = std::strlen(key);
    size_t pos = 0;
    while (pos < info.size()) {
        size_t semi = info.find(';', pos);
        if (semi == std::string::npos) semi = info.size();
        if (semi - pos > klen + 1 && info.compare(pos, klen, key) == 0 && info[pos + klen] == '=') {
            return info.substr(pos + klen + 1, semi - (pos + klen + 1));
        }
        pos = semi + 1;
    }
    return "";
}

static uint8_t classify_clnsig(const std::string& s) {
    if (s.empty()) return 0;
    if (s.find("Conflicting") != std::string::npos) return 4;
    if (s.find("Pathogenic") != std::string::npos || s.find("Likely_pathogenic") != std::string::npos) return 1;
    if (s.find("Uncertain_significance") != std::string::npos) return 2;
    if (s.find("Benign") != std::string::npos || s.find("Likely_benign") != std::string::npos) return 3;
    return 0;
}

static uint8_t is_noncoding_mc(const std::string& mc) {
    if (mc.empty()) return 1;
    if (mc.find("intron") != std::string::npos ||
        mc.find("UTR") != std::string::npos ||
        mc.find("upstream") != std::string::npos ||
        mc.find("downstream") != std::string::npos ||
        mc.find("non-coding") != std::string::npos ||
        mc.find("non_coding") != std::string::npos ||
        mc.find("intergenic") != std::string::npos ||
        mc.find("splice") != std::string::npos ||
        mc.find("genic_upstream") != std::string::npos) {
        return 1;
    }
    return 0;
}

} // namespace

void MotifLibrary::load_jaspar(const std::string& path, double cutoff, bool human_bg) {
    Timer t;
    p_cutoff = cutoff;
    motifs.clear();

    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open JASPAR motif file: " + path);

    const double bg[4] = {
        human_bg ? 0.295 : 0.25,
        human_bg ? 0.205 : 0.25,
        human_bg ? 0.205 : 0.25,
        human_bg ? 0.295 : 0.25
    };
    const double pseudo = 0.8; // JASPAR/TFBSTools standard pseudocount

    std::string line;
    std::string cur_id, cur_name;
    std::vector<double> rows[4];
    int row_seen = 0;

    auto flush_motif = [&]() {
        if (cur_id.empty() || row_seen != 4) return;
        int L = static_cast<int>(rows[0].size());
        if (L < 4 || L > MAX_MOTIF_LEN) {
            cur_id.clear(); row_seen = 0;
            return;
        }
        for (int b = 1; b < 4; ++b) {
            if (static_cast<int>(rows[b].size()) != L) { cur_id.clear(); row_seen = 0; return; }
        }

        MotifMatrix m{};
        m.id = cur_id;
        m.name = cur_name.empty() ? cur_id : cur_name;
        m.length = L;
        std::memset(m.pwm, 0, sizeof(m.pwm));
        std::memset(m.pwm_rc, 0, sizeof(m.pwm_rc));

        double min_s = 0.0, max_s = 0.0, tot_ic = 0.0;
        for (int j = 0; j < L; ++j) {
            double col_sum = rows[0][j] + rows[1][j] + rows[2][j] + rows[3][j];
            double denom = col_sum + 4.0 * pseudo;
            double j_min = 1e9, j_max = -1e9, ic_j = 2.0;
            for (int b = 0; b < 4; ++b) {
                double p = (rows[b][j] + pseudo) / denom;
                double lod = std::log2(p / bg[b]);
                m.pwm[j * 4 + b] = static_cast<float>(lod);
                // Reverse-complement: position (L - 1 - j), base (3 - b)
                m.pwm_rc[(L - 1 - j) * 4 + (3 - b)] = static_cast<float>(lod);
                j_min = std::min(j_min, lod);
                j_max = std::max(j_max, lod);
                ic_j += p * std::log2(p);
            }
            min_s += j_min;
            max_s += j_max;
            tot_ic += std::max(0.0, ic_j);
        }
        m.min_score = static_cast<float>(min_s);
        m.max_score = static_cast<float>(max_s);
        m.inv_range = (max_s > min_s) ? static_cast<float>(1.0 / (max_s - min_s)) : 1.0f;
        m.total_ic = static_cast<float>(tot_ic);

        compute_exact_tfmpvalue_cdf(m, bg, p_cutoff);
        motifs.push_back(std::move(m));

        cur_id.clear();
        cur_name.clear();
        for (int b = 0; b < 4; ++b) rows[b].clear();
        row_seen = 0;
    };

    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            flush_motif();
            std::istringstream iss(line.substr(1));
            iss >> cur_id >> cur_name;
            for (int b = 0; b < 4; ++b) rows[b].clear();
            row_seen = 0;
        } else {
            int b = -1;
            char c0 = line[0];
            if (c0 == 'A' || c0 == 'a') b = 0;
            else if (c0 == 'C' || c0 == 'c') b = 1;
            else if (c0 == 'G' || c0 == 'g') b = 2;
            else if (c0 == 'T' || c0 == 't') b = 3;
            if (b < 0) continue;
            auto lb = line.find('[');
            auto rb = line.find(']');
            std::string body = (lb != std::string::npos && rb != std::string::npos && rb > lb)
                               ? line.substr(lb + 1, rb - lb - 1)
                               : line.substr(1);
            std::istringstream iss(body);
            double v = 0.0;
            rows[b].clear();
            while (iss >> v) rows[b].push_back(v);
            ++row_seen;
        }
    }
    flush_motif();

    std::printf("[motif-io] Loaded %zu JASPAR motifs (<=%d bp, exact TFMPvalue DP at p<=%.1e) in %.1f ms\n",
                motifs.size(), MAX_MOTIF_LEN, p_cutoff, t.ms());
}

std::string ReferenceGenome::norm_chrom(const std::string& s) {
    std::string r = s;
    if (r.size() > 3 && (r.compare(0, 3, "chr") == 0 || r.compare(0, 3, "CHR") == 0)) {
        r = r.substr(3);
    }
    if (r == "M") r = "MT";
    return r;
}

void ReferenceGenome::load_fasta(const std::string& path) {
    Timer t;
    chroms.clear();
    name_to_id.clear();

    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open reference FASTA: " + path);
    gzbuffer(gz, 1 << 22);

    std::vector<char> buf(1 << 16);
    int cur_cid = -1;
    bool keep_cur = false;
    uint64_t total_bp = 0;

    while (gzgets(gz, buf.data(), static_cast<int>(buf.size())) != nullptr) {
        if (buf[0] == '>') {
            char* p = buf.data() + 1;
            while (*p == ' ' || *p == '\t') ++p;
            char* e = p;
            while (*e && *e != ' ' && *e != '\t' && *e != '\r' && *e != '\n') ++e;
            std::string raw_name(p, static_cast<size_t>(e - p));
            std::string cname = norm_chrom(raw_name);
            // Keep primary human chromosomes (1..22, X, Y, MT) so RAM stays ~3.1 GB!
            bool primary = (cname == "X" || cname == "Y" || cname == "MT");
            if (!primary && cname.size() <= 2 && cname[0] >= '1' && cname[0] <= '9') {
                int num = std::atoi(cname.c_str());
                if (num >= 1 && num <= 22 && std::to_string(num) == cname) primary = true;
            }
            if (primary) {
                cur_cid = static_cast<int>(chroms.size());
                name_to_id[cname] = cur_cid;
                Chrom c;
                c.name = cname;
                c.seq.reserve(256u << 20);
                chroms.push_back(std::move(c));
                keep_cur = true;
            } else {
                keep_cur = false;
            }
        } else if (keep_cur) {
            auto& seq = chroms[static_cast<size_t>(cur_cid)].seq;
            for (const char* p = buf.data(); *p && *p != '\n' && *p != '\r'; ++p) {
                seq.push_back(base_to_2bit(*p));
            }
        }
    }
    gzclose(gz);

    for (auto& c : chroms) {
        c.length = static_cast<uint32_t>(c.seq.size());
        c.seq.shrink_to_fit();
        total_bp += c.length;
    }
    std::printf("[motif-io] Loaded %zu primary chromosomes (%.2f Gbp) in %.1f ms\n",
                chroms.size(), static_cast<double>(total_bp) / 1e9, t.ms());
}

bool ReferenceGenome::extract_window(int cid, uint32_t pos1, uint8_t out_win[64]) const {
    if (cid < 0 || cid >= static_cast<int>(chroms.size()) || pos1 == 0u) return false;
    const auto& c = chroms[static_cast<size_t>(cid)];
    uint32_t pos0 = pos1 - 1u;
    if (pos0 >= c.length) return false;
    for (int k = -WINDOW_HALF; k <= WINDOW_HALF; ++k) {
        int64_t idx = static_cast<int64_t>(pos0) + k;
        out_win[k + WINDOW_HALF] = (idx >= 0 && idx < static_cast<int64_t>(c.length))
                                   ? c.seq[static_cast<size_t>(idx)]
                                   : 4u;
    }
    out_win[63] = 4u;
    return true;
}

void VariantDataset::load_vcf(const std::string& vcf_path,
                              const ReferenceGenome& ref,
                              size_t max_variants,
                              bool noncoding_only) {
    Timer t;
    vars.clear();
    windows.clear();
    skipped_non_snv = 0;
    skipped_ref_mismatch = 0;

    gzFile gz = gzopen(vcf_path.c_str(), "rb");
    if (!gz) throw std::runtime_error("Cannot open VCF: " + vcf_path);
    gzbuffer(gz, 1 << 22);

    std::vector<char> buf(1 << 18);
    uint8_t win[64];

    while (gzgets(gz, buf.data(), static_cast<int>(buf.size())) != nullptr) {
        if (buf[0] == '#' || buf[0] == '\n' || buf[0] == '\0') continue;

        // Parse 8 tab-separated columns: CHROM POS ID REF ALT QUAL FILTER INFO
        const char* p = buf.data();
        const char* cols[8] = {nullptr};
        size_t clen[8] = {0};
        int nc = 0;
        while (nc < 8) {
            cols[nc] = p;
            const char* tab = std::strchr(p, '\t');
            if (!tab) {
                const char* nl = std::strpbrk(p, "\r\n");
                clen[nc] = nl ? static_cast<size_t>(nl - p) : std::strlen(p);
                ++nc;
                break;
            }
            clen[nc] = static_cast<size_t>(tab - p);
            p = tab + 1;
            ++nc;
        }
        if (nc < 5) continue;

        // SNV only (single-base REF and single-base ALT)
        if (clen[3] != 1) { ++skipped_non_snv; continue; }
        uint8_t rb = base_to_2bit(cols[3][0]);
        if (rb >= 4u) { ++skipped_non_snv; continue; }

        // Handle multi-allelic ALT separated by ',' -> emit each single-base ALT!
        std::string chrom_s = ReferenceGenome::norm_chrom(std::string(cols[0], clen[0]));
        auto it = ref.name_to_id.find(chrom_s);
        if (it == ref.name_to_id.end()) continue;
        int cid = it->second;
        uint32_t pos1 = static_cast<uint32_t>(std::strtoul(cols[1], nullptr, 10));

        if (!ref.extract_window(cid, pos1, win)) continue;
        if (win[WINDOW_HALF] != rb) {
            ++skipped_ref_mismatch;
            continue;
        }

        std::string info = (nc >= 8) ? std::string(cols[7], clen[7]) : "";
        std::string mc = extract_info_field(info, "MC");
        uint8_t is_nc = is_noncoding_mc(mc);
        if (noncoding_only && !is_nc) continue;

        std::string clnsig = extract_info_field(info, "CLNSIG");
        std::string gene = extract_info_field(info, "GENEINFO");
        auto colon = gene.find(':');
        if (colon != std::string::npos) gene = gene.substr(0, colon);

        std::string alt_s(cols[4], clen[4]);
        size_t ap = 0;
        while (ap < alt_s.size()) {
            size_t comma = alt_s.find(',', ap);
            if (comma == std::string::npos) comma = alt_s.size();
            if (comma - ap == 1) {
                uint8_t ab = base_to_2bit(alt_s[ap]);
                if (ab < 4u && ab != rb) {
                    VariantRecord vr;
                    vr.chrom_id = cid;
                    vr.pos1 = pos1;
                    vr.ref_base = rb;
                    vr.alt_base = ab;
                    vr.clnsig_cat = classify_clnsig(clnsig);
                    vr.is_noncoding = is_nc;
                    vr.id = std::string(cols[2], clen[2]);
                    vr.gene = gene;
                    vr.clnsig = clnsig;
                    vr.mc = mc;
                    vars.push_back(std::move(vr));

                    win[63] = ab;
                    windows.insert(windows.end(), win, win + 64);

                    if (max_variants > 0 && vars.size() >= max_variants) {
                        gzclose(gz);
                        std::printf("[motif-io] Loaded %zu SNVs (skipped %zu non-SNV, %zu ref-mismatch) in %.1f ms\n",
                                    vars.size(), skipped_non_snv, skipped_ref_mismatch, t.ms());
                        return;
                    }
                }
            } else {
                ++skipped_non_snv;
            }
            ap = comma + 1;
        }
    }
    gzclose(gz);
    std::printf("[motif-io] Loaded %zu SNVs (skipped %zu non-SNV, %zu ref-mismatch) in %.1f ms\n",
                vars.size(), skipped_non_snv, skipped_ref_mismatch, t.ms());
}

} // namespace motif
