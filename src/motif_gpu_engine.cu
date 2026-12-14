#include "motif_gpu_engine.cuh"
#include "common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace motif {

namespace {

// ============================================================================
// Human Canonical 5' Donor (9-mer: [-3..+6] MAG|GTRAGT) & 3' Acceptor (23-mer: [-20..+3] Y_18NYAG|G)
// Log2-odds PWMs calibrated to human intron/exon junctions (Yeo & Burge / Shapiro-Senapathy consensus)
// ============================================================================
static const float h_donor9_pwm[9][4] = {
    //  A       C       G       T
    {  0.42f,  0.58f, -0.60f, -1.20f }, // -3 (M: C/A)
    {  1.28f, -1.45f, -1.15f, -1.30f }, // -2 (A)
    { -1.40f, -2.50f,  1.65f, -2.10f }, // -1 (G)
    { -6.50f, -6.50f,  1.99f, -6.50f }, // +1 (G - invariant GT)
    { -6.50f, -4.20f, -6.50f,  1.98f }, // +2 (T - invariant GT)
    {  1.22f, -2.40f,  0.85f, -2.20f }, // +3 (R: A/G)
    {  1.48f, -1.80f, -1.20f, -1.90f }, // +4 (A)
    { -1.60f, -2.10f,  1.72f, -1.80f }, // +5 (G)
    { -0.55f, -0.45f, -0.40f,  0.92f }, // +6 (T)
};

static const float h_acc23_pwm[23][4] = {
    // Polypyrimidine tract [-20 .. -5]
    { -0.60f,  0.45f, -0.75f,  0.62f }, // -20
    { -0.62f,  0.46f, -0.78f,  0.64f }, // -19
    { -0.65f,  0.48f, -0.80f,  0.66f }, // -18
    { -0.68f,  0.50f, -0.82f,  0.68f }, // -17
    { -0.70f,  0.52f, -0.85f,  0.70f }, // -16
    { -0.72f,  0.55f, -0.88f,  0.72f }, // -15
    { -0.75f,  0.58f, -0.92f,  0.75f }, // -14
    { -0.78f,  0.60f, -0.96f,  0.78f }, // -13
    { -0.82f,  0.62f, -1.00f,  0.82f }, // -12
    { -0.85f,  0.64f, -1.05f,  0.85f }, // -11
    { -0.88f,  0.66f, -1.10f,  0.88f }, // -10
    { -0.90f,  0.68f, -1.15f,  0.90f }, // -9
    { -0.92f,  0.70f, -1.20f,  0.92f }, // -8
    { -0.95f,  0.72f, -1.25f,  0.94f }, // -7
    { -0.98f,  0.74f, -1.30f,  0.95f }, // -6
    { -0.85f,  0.65f, -1.10f,  0.85f }, // -5
    {  0.10f,  0.15f, -0.15f, -0.10f }, // -4 (N)
    { -2.40f,  1.45f, -4.00f,  0.55f }, // -3 (Y: C/T)
    {  1.99f, -6.50f, -6.50f, -6.50f }, // -2 (A - invariant AG)
    { -6.50f, -6.50f,  1.99f, -6.50f }, // -1 (G - invariant AG)
    {  0.22f, -0.60f,  0.92f, -0.95f }, // +1 (G)
    {  0.15f, -0.15f, -0.10f,  0.08f }, // +2
    {  0.05f,  0.05f,  0.05f, -0.15f }, // +3
};

__constant__ float c_donor9[9][4];
__constant__ float c_donor9_rc[9][4];
__constant__ float c_acc23[23][4];
__constant__ float c_acc23_rc[23][4];

static void ensure_splice_const() {
    static bool uploaded = false;
    if (uploaded) return;
    float d_rc[9][4], a_rc[23][4];
    for (int j = 0; j < 9; ++j)
        for (int b = 0; b < 4; ++b)
            d_rc[8 - j][3 - b] = h_donor9_pwm[j][b];
    for (int j = 0; j < 23; ++j)
        for (int b = 0; b < 4; ++b)
            a_rc[22 - j][3 - b] = h_acc23_pwm[j][b];
    CUDA_CHECK(cudaMemcpyToSymbol(c_donor9, h_donor9_pwm, sizeof(h_donor9_pwm)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_donor9_rc, d_rc, sizeof(d_rc)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_acc23, h_acc23_pwm, sizeof(h_acc23_pwm)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_acc23_rc, a_rc, sizeof(a_rc)));
    uploaded = true;
}

// Compact GPU motif descriptor stored in flat arrays for coalesced SMEM tile loads
struct GpuMotifMeta {
    int32_t length;
    float min_score;
    float inv_range;
    float p_thresh;
};

constexpr int MTILE = 16; // 16 motifs * (512 + 512 + 16 B) = 16.6 KB SMEM -> 3 CTAs/SM = 768 thr/SM!
constexpr int THREADS = 256;

__device__ __forceinline__ float lookup_log10_pval(const float* __restrict__ d_cdf_all,
                                                   int m,
                                                   float raw_score,
                                                   float min_s,
                                                   float inv_r) {
    float pct = (raw_score - min_s) * inv_r;
    if (pct < 0.0f) pct = 0.0f;
    if (pct > 1.0f) pct = 1.0f;
    int bin = static_cast<int>(pct * static_cast<float>(PVAL_BINS - 1) + 0.5f);
    if (bin < 0) bin = 0;
    if (bin >= PVAL_BINS) bin = PVAL_BINS - 1;
    return d_cdf_all[m * PVAL_BINS + bin];
}

__device__ __forceinline__ uint64_t extract_window_bits(uint64_t seq_lo, uint64_t seq_hi, int s) {
    if (s == 0) return seq_lo;
    if (s < 32) return (seq_lo >> (2 * s)) | (seq_hi << (64 - 2 * s));
    return seq_hi >> (2 * (s - 32));
}

// ============================================================================
// CORE CUDA KERNEL: Register-Packed 63-bp Variants x SMEM-Tiled JASPAR PWMs
//   + Exact TFMPvalue CDF + 5'/3' Clinical Splice-Site Disruption!
// ============================================================================
__global__ void gpu_scan_motifs_kernel(const uint8_t* __restrict__ d_wins,      // [n_vars * 64]
                                       const float* __restrict__ d_pwm_fwd,     // [n_motifs * 128]
                                       const float* __restrict__ d_pwm_rc,      // [n_motifs * 128]
                                       const GpuMotifMeta* __restrict__ d_meta, // [n_motifs]
                                       const float* __restrict__ d_cdf,         // [n_motifs * 256]
                                       VariantMotifResult* __restrict__ d_res,  // [n_vars]
                                       int n_vars,
                                       int n_motifs,
                                       float min_abs_delta_pct) {
    __shared__ float s_fwd[MTILE][MAX_MOTIF_LEN * 4]; // 8 KB
    __shared__ float s_rc[MTILE][MAX_MOTIF_LEN * 4];  // 8 KB
    __shared__ GpuMotifMeta s_meta[MTILE];            // 256 B

    const int tid = threadIdx.x;
    const int v = blockIdx.x * blockDim.x + tid;
    const bool valid = (v < n_vars);

    // 1. Pack 63-bp reference window into 3 x uint64_t registers ONCE (0 global reads during motif loop!)
    uint64_t seq_lo = 0ULL; // bases 0..31 (2 bits each)
    uint64_t seq_hi = 0ULL; // bases 32..62 (2 bits each)
    uint64_t n_mask = 0ULL; // bit i == 1 if base i is 'N'
    uint32_t ref_b = 0u, alt_b = 0u;

    if (valid) {
        const uint8_t* w = d_wins + static_cast<size_t>(v) * 64ULL;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            uint32_t b = w[i];
            if (b >= 4u) { n_mask |= (1ULL << i); b = 0u; }
            seq_lo |= (static_cast<uint64_t>(b) << (2 * i));
        }
        #pragma unroll
        for (int i = 32; i < 63; ++i) {
            uint32_t b = w[i];
            if (b >= 4u) { n_mask |= (1ULL << i); b = 0u; }
            seq_hi |= (static_cast<uint64_t>(b) << (2 * (i - 32)));
        }
        ref_b = w[WINDOW_HALF];
        alt_b = w[63];
    }

    int32_t best_m = -1;
    int16_t best_off = 0;
    uint8_t best_strand = 0;
    uint32_t n_disrupt = 0u;
    float best_abs_delta = -1.0f;
    float best_delta_pct = 0.0f;
    float best_ref_s = 0.0f, best_alt_s = 0.0f;

    // 2. Sweep all M motifs in SMEM tiles of MTILE = 16 (broadcast to all 256 threads!)
    for (int m0 = 0; m0 < n_motifs; m0 += MTILE) {
        int m_cnt = n_motifs - m0;
        if (m_cnt > MTILE) m_cnt = MTILE;

        // Cooperative coalesced SMEM load (256 threads load 16 * 128 = 2048 floats = 8 floats/thread!)
        int total_f = m_cnt * (MAX_MOTIF_LEN * 4);
        for (int idx = tid; idx < total_f; idx += THREADS) {
            int lm = idx >> 7;
            int off = idx & 127;
            s_fwd[lm][off] = d_pwm_fwd[(m0 + lm) * 128 + off];
            s_rc[lm][off]  = d_pwm_rc[(m0 + lm) * 128 + off];
        }
        if (tid < m_cnt) {
            s_meta[tid] = d_meta[m0 + tid];
        }
        __syncthreads();

        if (valid && ref_b < 4u && alt_b < 4u) {
            for (int lm = 0; lm < m_cnt; ++lm) {
                const int L = s_meta[lm].length;
                const float inv_r = s_meta[lm].inv_range;
                const float thresh = s_meta[lm].p_thresh;
                const float* pf = s_fwd[lm];
                const float* pr = s_rc[lm];

                const uint64_t len_mask = (L == 32) ? 0xFFFFFFFFULL : ((1ULL << L) - 1ULL);
                const int s_beg = WINDOW_HALF - L + 1;
                bool motif_hit = false;

                for (int s = s_beg; s <= WINDOW_HALF; ++s) {
                    if (((n_mask >> s) & len_mask) != 0ULL) continue;
                    uint64_t bits = extract_window_bits(seq_lo, seq_hi, s);

                    float rf = 0.0f, rr = 0.0f;
                    #pragma unroll 4
                    for (int k = 0; k < L; ++k) {
                        uint32_t b = static_cast<uint32_t>(bits & 3ULL);
                        bits >>= 2;
                        rf += pf[k * 4 + b];
                        rr += pr[k * 4 + b];
                    }

                    // Exact O(1) ALT allele score via single-position delta!
                    int vpos = WINDOW_HALF - s;
                    float af = rf - pf[vpos * 4 + ref_b] + pf[vpos * 4 + alt_b];
                    float ar = rr - pr[vpos * 4 + ref_b] + pr[vpos * 4 + alt_b];

                    // Forward strand check
                    float mx_f = (rf > af) ? rf : af;
                    if (mx_f >= thresh) {
                        float dp = (af - rf) * inv_r;
                        float adp = fabsf(dp);
                        if (adp >= min_abs_delta_pct) {
                            motif_hit = true;
                            if (adp > best_abs_delta) {
                                best_abs_delta = adp;
                                best_delta_pct = dp;
                                best_m = m0 + lm;
                                best_off = static_cast<int16_t>(s - WINDOW_HALF);
                                best_strand = 0u;
                                best_ref_s = rf;
                                best_alt_s = af;
                            }
                        }
                    }
                    // Reverse-complement strand check
                    float mx_r = (rr > ar) ? rr : ar;
                    if (mx_r >= thresh) {
                        float dp = (ar - rr) * inv_r;
                        float adp = fabsf(dp);
                        if (adp >= min_abs_delta_pct) {
                            motif_hit = true;
                            if (adp > best_abs_delta) {
                                best_abs_delta = adp;
                                best_delta_pct = dp;
                                best_m = m0 + lm;
                                best_off = static_cast<int16_t>(s - WINDOW_HALF);
                                best_strand = 1u;
                                best_ref_s = rr;
                                best_alt_s = ar;
                            }
                        }
                    }
                }
                if (motif_hit && n_disrupt < 255u) ++n_disrupt;
            }
        }
        __syncthreads();
    }

    if (!valid) return;

    // 3. Clinical 5' Donor (9-mer) & 3' Acceptor (23-mer) Splice-Site Disruption (both strands!)
    float d_ref_best = -99.0f, d_alt_best = -99.0f, d_best_ad = -1.0f;
    float a_ref_best = -99.0f, a_alt_best = -99.0f, a_best_ad = -1.0f;

    if (ref_b < 4u && alt_b < 4u) {
        // 5' Donor (9-mer, overlapping index 31 -> s = 23..31)
        const uint64_t m9 = (1ULL << 9) - 1ULL;
        for (int s = WINDOW_HALF - 8; s <= WINDOW_HALF; ++s) {
            if (((n_mask >> s) & m9) != 0ULL) continue;
            uint64_t bits = extract_window_bits(seq_lo, seq_hi, s);
            float rf = 0.0f, rr = 0.0f;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                uint32_t b = static_cast<uint32_t>(bits & 3ULL);
                bits >>= 2;
                rf += c_donor9[k][b];
                rr += c_donor9_rc[k][b];
            }
            int vp = WINDOW_HALF - s;
            float af = rf - c_donor9[vp][ref_b] + c_donor9[vp][alt_b];
            float ar = rr - c_donor9_rc[vp][ref_b] + c_donor9_rc[vp][alt_b];
            if (fmaxf(rf, af) > 3.0f && fabsf(af - rf) > d_best_ad) {
                d_best_ad = fabsf(af - rf); d_ref_best = rf; d_alt_best = af;
            }
            if (fmaxf(rr, ar) > 3.0f && fabsf(ar - rr) > d_best_ad) {
                d_best_ad = fabsf(ar - rr); d_ref_best = rr; d_alt_best = ar;
            }
        }
        // 3' Acceptor (23-mer, overlapping index 31 -> s = 9..31)
        const uint64_t m23 = (1ULL << 23) - 1ULL;
        for (int s = WINDOW_HALF - 22; s <= WINDOW_HALF; ++s) {
            if (((n_mask >> s) & m23) != 0ULL) continue;
            uint64_t bits = extract_window_bits(seq_lo, seq_hi, s);
            float rf = 0.0f, rr = 0.0f;
            #pragma unroll 4
            for (int k = 0; k < 23; ++k) {
                uint32_t b = static_cast<uint32_t>(bits & 3ULL);
                bits >>= 2;
                rf += c_acc23[k][b];
                rr += c_acc23_rc[k][b];
            }
            int vp = WINDOW_HALF - s;
            float af = rf - c_acc23[vp][ref_b] + c_acc23[vp][alt_b];
            float ar = rr - c_acc23_rc[vp][ref_b] + c_acc23_rc[vp][alt_b];
            if (fmaxf(rf, af) > 4.0f && fabsf(af - rf) > a_best_ad) {
                a_best_ad = fabsf(af - rf); a_ref_best = rf; a_alt_best = af;
            }
            if (fmaxf(rr, ar) > 4.0f && fabsf(ar - rr) > a_best_ad) {
                a_best_ad = fabsf(ar - rr); a_ref_best = rr; a_alt_best = ar;
            }
        }
    }

    VariantMotifResult out{};
    out.best_motif_idx = best_m;
    out.best_offset = best_off;
    out.best_strand = best_strand;
    out.n_disrupted = static_cast<uint8_t>(n_disrupt);
    out.ref_score = best_ref_s;
    out.alt_score = best_alt_s;
    out.delta_pct = best_delta_pct;
    if (best_m >= 0) {
        GpuMotifMeta gm = d_meta[best_m];
        out.log10_p_ref = lookup_log10_pval(d_cdf, best_m, best_ref_s, gm.min_score, gm.inv_range);
        out.log10_p_alt = lookup_log10_pval(d_cdf, best_m, best_alt_s, gm.min_score, gm.inv_range);
    }
    out.splice_donor_ref = d_ref_best;
    out.splice_donor_alt = d_alt_best;
    out.splice_acc_ref   = a_ref_best;
    out.splice_acc_alt   = a_alt_best;
    d_res[v] = out;
}

} // namespace

ScanStats gpu_scan_motifs(const MotifLibrary& lib,
                          const uint8_t* windows_64b,
                          size_t n_vars,
                          std::vector<VariantMotifResult>& results_out,
                          float min_abs_delta_pct) {
    Timer t_all;
    ensure_splice_const();

    const size_t n_motifs = lib.motifs.size();
    ScanStats st;
    st.n_variants = n_vars;
    st.n_motifs = n_motifs;
    st.total_var_motif_evals = static_cast<uint64_t>(n_vars) * static_cast<uint64_t>(n_motifs);
    results_out.resize(n_vars);
    if (n_vars == 0 || n_motifs == 0) {
        st.ms_total = t_all.ms();
        return st;
    }

    // Pack motif tables on host (~1.5 MB total for 879 JASPAR motifs!)
    std::vector<float> h_fwd(n_motifs * 128), h_rc(n_motifs * 128), h_cdf(n_motifs * PVAL_BINS);
    std::vector<GpuMotifMeta> h_meta(n_motifs);
    for (size_t m = 0; m < n_motifs; ++m) {
        const auto& M = lib.motifs[m];
        std::memcpy(h_fwd.data() + m * 128, M.pwm, 128 * sizeof(float));
        std::memcpy(h_rc.data() + m * 128, M.pwm_rc, 128 * sizeof(float));
        std::memcpy(h_cdf.data() + m * PVAL_BINS, M.log10_pval_cdf, PVAL_BINS * sizeof(float));
        h_meta[m] = {M.length, M.min_score, M.inv_range, M.p_thresh_score};
    }

    float *d_fwd = nullptr, *d_rc = nullptr, *d_cdf = nullptr;
    GpuMotifMeta* d_meta = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fwd, h_fwd.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rc, h_rc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cdf, h_cdf.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_meta, h_meta.size() * sizeof(GpuMotifMeta)));

    Timer t_h0;
    CUDA_CHECK(cudaMemcpy(d_fwd, h_fwd.data(), h_fwd.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rc, h_rc.data(), h_rc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cdf, h_cdf.data(), h_cdf.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_meta, h_meta.data(), h_meta.size() * sizeof(GpuMotifMeta), cudaMemcpyHostToDevice));
    st.ms_h2d += t_h0.ms();

    // Stream in VRAM-safe batches of 1,048,576 variants (~116 MB VRAM total!)
    const size_t BATCH = 1048576;
    size_t max_b = std::min(BATCH, n_vars);
    uint8_t* d_wins = nullptr;
    VariantMotifResult* d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wins, max_b * 64ULL));
    CUDA_CHECK(cudaMalloc(&d_res, max_b * sizeof(VariantMotifResult)));

    for (size_t v0 = 0; v0 < n_vars; v0 += BATCH) {
        size_t nb = std::min(BATCH, n_vars - v0);

        Timer t_h;
        CUDA_CHECK(cudaMemcpy(d_wins, windows_64b + v0 * 64ULL, nb * 64ULL, cudaMemcpyHostToDevice));
        st.ms_h2d += t_h.ms();

        Timer t_k;
        int grid = static_cast<int>((nb + THREADS - 1) / THREADS);
        gpu_scan_motifs_kernel<<<grid, THREADS>>>(
            d_wins, d_fwd, d_rc, d_meta, d_cdf, d_res,
            static_cast<int>(nb), static_cast<int>(n_motifs), min_abs_delta_pct);
        CUDA_CHECK(cudaDeviceSynchronize());
        st.ms_gpu_kernel += t_k.ms();

        Timer t_d;
        CUDA_CHECK(cudaMemcpy(results_out.data() + v0, d_res, nb * sizeof(VariantMotifResult), cudaMemcpyDeviceToHost));
        st.ms_d2h += t_d.ms();
    }

    cudaFree(d_wins); cudaFree(d_res);
    cudaFree(d_fwd); cudaFree(d_rc); cudaFree(d_cdf); cudaFree(d_meta);

    uint64_t hits = 0;
    for (const auto& r : results_out) {
        if (r.best_motif_idx >= 0) ++hits;
    }
    st.total_hits = hits;
    st.ms_total = t_all.ms();
    return st;
}

// ============================================================================
// EXACT MULTI-THREADED CPU REFERENCE (for bit-exact verification & benchmarking!)
// ============================================================================
ScanStats cpu_scan_motifs(const MotifLibrary& lib,
                          const uint8_t* windows_64b,
                          size_t n_vars,
                          std::vector<VariantMotifResult>& results_out,
                          int n_threads,
                          float min_abs_delta_pct) {
    Timer t_all;
    const size_t n_motifs = lib.motifs.size();
    ScanStats st;
    st.n_variants = n_vars;
    st.n_motifs = n_motifs;
    st.total_var_motif_evals = static_cast<uint64_t>(n_vars) * static_cast<uint64_t>(n_motifs);
    results_out.resize(n_vars);
    if (n_vars == 0 || n_motifs == 0) { st.ms_total = t_all.ms(); return st; }

    float d_rc[9][4], a_rc[23][4];
    for (int j = 0; j < 9; ++j) for (int b = 0; b < 4; ++b) d_rc[8 - j][3 - b] = h_donor9_pwm[j][b];
    for (int j = 0; j < 23; ++j) for (int b = 0; b < 4; ++b) a_rc[22 - j][3 - b] = h_acc23_pwm[j][b];

    int nt = std::max(1, n_threads);
    auto worker = [&](int tid) {
        size_t beg = (n_vars * static_cast<size_t>(tid)) / static_cast<size_t>(nt);
        size_t end = (n_vars * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nt);

        for (size_t v = beg; v < end; ++v) {
            const uint8_t* w = windows_64b + v * 64ULL;
            uint32_t ref_b = w[WINDOW_HALF];
            uint32_t alt_b = w[63];

            int32_t best_m = -1;
            int16_t best_off = 0;
            uint8_t best_strand = 0;
            uint32_t n_disrupt = 0u;
            float best_abs_delta = -1.0f;
            float best_delta_pct = 0.0f;
            float best_ref_s = 0.0f, best_alt_s = 0.0f;

            if (ref_b < 4u && alt_b < 4u) {
                for (size_t m = 0; m < n_motifs; ++m) {
                    const auto& M = lib.motifs[m];
                    int L = M.length;
                    bool motif_hit = false;
                    for (int s = WINDOW_HALF - L + 1; s <= WINDOW_HALF; ++s) {
                        bool has_n = false;
                        float rf = 0.0f, rr = 0.0f;
                        for (int k = 0; k < L; ++k) {
                            uint8_t b = w[s + k];
                            if (b >= 4u) { has_n = true; break; }
                            rf += M.pwm[k * 4 + b];
                            rr += M.pwm_rc[k * 4 + b];
                        }
                        if (has_n) continue;
                        int vp = WINDOW_HALF - s;
                        float af = rf - M.pwm[vp * 4 + ref_b] + M.pwm[vp * 4 + alt_b];
                        float ar = rr - M.pwm_rc[vp * 4 + ref_b] + M.pwm_rc[vp * 4 + alt_b];

                        if (std::max(rf, af) >= M.p_thresh_score) {
                            float dp = (af - rf) * M.inv_range;
                            float adp = std::fabs(dp);
                            if (adp >= min_abs_delta_pct) {
                                motif_hit = true;
                                if (adp > best_abs_delta) {
                                    best_abs_delta = adp; best_delta_pct = dp;
                                    best_m = static_cast<int32_t>(m);
                                    best_off = static_cast<int16_t>(s - WINDOW_HALF);
                                    best_strand = 0u; best_ref_s = rf; best_alt_s = af;
                                }
                            }
                        }
                        if (std::max(rr, ar) >= M.p_thresh_score) {
                            float dp = (ar - rr) * M.inv_range;
                            float adp = std::fabs(dp);
                            if (adp >= min_abs_delta_pct) {
                                motif_hit = true;
                                if (adp > best_abs_delta) {
                                    best_abs_delta = adp; best_delta_pct = dp;
                                    best_m = static_cast<int32_t>(m);
                                    best_off = static_cast<int16_t>(s - WINDOW_HALF);
                                    best_strand = 1u; best_ref_s = rr; best_alt_s = ar;
                                }
                            }
                        }
                    }
                    if (motif_hit && n_disrupt < 255u) ++n_disrupt;
                }
            }

            float d_ref_best = -99.0f, d_alt_best = -99.0f, d_best_ad = -1.0f;
            float a_ref_best = -99.0f, a_alt_best = -99.0f, a_best_ad = -1.0f;
            if (ref_b < 4u && alt_b < 4u) {
                for (int s = WINDOW_HALF - 8; s <= WINDOW_HALF; ++s) {
                    bool has_n = false; float rf = 0.0f, rr = 0.0f;
                    for (int k = 0; k < 9; ++k) {
                        uint8_t b = w[s + k]; if (b >= 4u) { has_n = true; break; }
                        rf += h_donor9_pwm[k][b]; rr += d_rc[k][b];
                    }
                    if (has_n) continue;
                    int vp = WINDOW_HALF - s;
                    float af = rf - h_donor9_pwm[vp][ref_b] + h_donor9_pwm[vp][alt_b];
                    float ar = rr - d_rc[vp][ref_b] + d_rc[vp][alt_b];
                    if (std::max(rf, af) > 3.0f && std::fabs(af - rf) > d_best_ad) { d_best_ad = std::fabs(af - rf); d_ref_best = rf; d_alt_best = af; }
                    if (std::max(rr, ar) > 3.0f && std::fabs(ar - rr) > d_best_ad) { d_best_ad = std::fabs(ar - rr); d_ref_best = rr; d_alt_best = ar; }
                }
                for (int s = WINDOW_HALF - 22; s <= WINDOW_HALF; ++s) {
                    bool has_n = false; float rf = 0.0f, rr = 0.0f;
                    for (int k = 0; k < 23; ++k) {
                        uint8_t b = w[s + k]; if (b >= 4u) { has_n = true; break; }
                        rf += h_acc23_pwm[k][b]; rr += a_rc[k][b];
                    }
                    if (has_n) continue;
                    int vp = WINDOW_HALF - s;
                    float af = rf - h_acc23_pwm[vp][ref_b] + h_acc23_pwm[vp][alt_b];
                    float ar = rr - a_rc[vp][ref_b] + a_rc[vp][alt_b];
                    if (std::max(rf, af) > 4.0f && std::fabs(af - rf) > a_best_ad) { a_best_ad = std::fabs(af - rf); a_ref_best = rf; a_alt_best = af; }
                    if (std::max(rr, ar) > 4.0f && std::fabs(ar - rr) > a_best_ad) { a_best_ad = std::fabs(ar - rr); a_ref_best = rr; a_alt_best = ar; }
                }
            }

            VariantMotifResult out{};
            out.best_motif_idx = best_m;
            out.best_offset = best_off;
            out.best_strand = best_strand;
            out.n_disrupted = static_cast<uint8_t>(n_disrupt);
            out.ref_score = best_ref_s;
            out.alt_score = best_alt_s;
            out.delta_pct = best_delta_pct;
            if (best_m >= 0) {
                const auto& M = lib.motifs[static_cast<size_t>(best_m)];
                auto lkp = [&](float sc) {
                    float pct = std::max(0.0f, std::min(1.0f, (sc - M.min_score) * M.inv_range));
                    int bin = std::max(0, std::min(PVAL_BINS - 1, static_cast<int>(pct * static_cast<float>(PVAL_BINS - 1) + 0.5f)));
                    return M.log10_pval_cdf[bin];
                };
                out.log10_p_ref = lkp(best_ref_s);
                out.log10_p_alt = lkp(best_alt_s);
            }
            out.splice_donor_ref = d_ref_best;
            out.splice_donor_alt = d_alt_best;
            out.splice_acc_ref   = a_ref_best;
            out.splice_acc_alt   = a_alt_best;
            results_out[v] = out;
        }
    };

    if (nt == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
    }

    uint64_t hits = 0;
    for (const auto& r : results_out) if (r.best_motif_idx >= 0) ++hits;
    st.total_hits = hits;
    st.ms_gpu_kernel = t_all.ms();
    st.ms_total = st.ms_gpu_kernel;
    return st;
}

} // namespace motif
