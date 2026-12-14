#include "common.hpp"
#include "motif_gpu_engine.cuh"
#include "motif_io.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage() {
    std::printf(
        "motif-gpu — Zero-Dependency CUDA Non-Coding ClinVar VUS TF-Motif & Splice Disruption Engine\n"
        "Usage:\n"
        "  motif-gpu selftest --motifs <jaspar.txt>\n"
        "  motif-gpu scan     --ref <hg38.fa.gz> --vcf <clinvar.vcf.gz> --motifs <jaspar.txt>\n"
        "                     --out <hits.tsv> [--p-cutoff 1e-4] [--min-delta 0.08] [--max-vars 0]\n"
        "                     [--noncoding-only 0] [--bench-cpu 1]\n");
}

void print_gpu_info() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        std::printf("[motif-gpu] Device: %s (SM %d.%d, %d SMs, %.2f GB VRAM)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    }
}

int run_selftest(const motif::CliArgs& args) {
    print_gpu_info();
    std::string mpath = args.get("motifs", "data/jaspar2024_core_vert.jaspar");
    motif::MotifLibrary lib;
    lib.load_jaspar(mpath, 1e-4, false);

    // Generate 8,192 synthetic variants (including planted motif consensus disruptions + splice donor disruptions!)
    const size_t N = 8192;
    std::vector<uint8_t> wins(N * 64);
    std::mt19937 rng(20261213u);
    for (size_t i = 0; i < N; ++i) {
        uint8_t* w = wins.data() + i * 64;
        for (int k = 0; k < 63; ++k) w[k] = static_cast<uint8_t>(rng() & 3u);
        if (i % 50 == 0) w[10] = 4u; // test 'N' masking!
        // Plant canonical 5' splice donor CAG|GTAAGT on every 10th variant and mutate invariant G->A!
        if (i % 10 == 0) {
            const uint8_t donor[9] = {1, 0, 2, 2, 3, 0, 0, 2, 3}; // CAGGTAAGT
            for (int k = 0; k < 9; ++k) w[28 + k] = donor[k]; // index 31 = +1 G!
            w[63] = 0u; // G -> A destroys donor!
        } else {
            w[63] = static_cast<uint8_t>((w[31] + 1u + (rng() % 3u)) & 3u);
        }
    }

    std::vector<motif::VariantMotifResult> gpu_r, cpu_r;
    // Warmup + timed GPU
    motif::gpu_scan_motifs(lib, wins.data(), N, gpu_r, 0.05f);
    auto gst = motif::gpu_scan_motifs(lib, wins.data(), N, gpu_r, 0.05f);
    auto cst = motif::cpu_scan_motifs(lib, wins.data(), N, cpu_r, 8, 0.05f);

    double max_err = 0.0;
    size_t idx_mismatch = 0, splice_mismatch = 0;
    for (size_t i = 0; i < N; ++i) {
        if (gpu_r[i].best_motif_idx != cpu_r[i].best_motif_idx ||
            gpu_r[i].n_disrupted != cpu_r[i].n_disrupted) {
            // Allow tie within 1e-5 FP32 rounding
            if (std::fabs(std::fabs(gpu_r[i].delta_pct) - std::fabs(cpu_r[i].delta_pct)) > 1e-4f) {
                ++idx_mismatch;
            }
        }
        max_err = std::max<double>(max_err, std::fabs(gpu_r[i].delta_pct - cpu_r[i].delta_pct));
        max_err = std::max<double>(max_err, std::fabs(gpu_r[i].ref_score - cpu_r[i].ref_score));
        if (std::fabs(gpu_r[i].splice_donor_ref - cpu_r[i].splice_donor_ref) > 1e-4f ||
            std::fabs(gpu_r[i].splice_acc_ref - cpu_r[i].splice_acc_ref) > 1e-4f) {
            ++splice_mismatch;
        }
    }

    std::printf("[selftest] N=%zu x M=%zu motifs (%.2fM evals):\n",
                N, lib.motifs.size(), static_cast<double>(gst.total_var_motif_evals) / 1e6);
    std::printf("  GPU kernel : %.2f ms (%.2fB evals/s) | hits=%llu\n",
                gst.ms_gpu_kernel,
                (static_cast<double>(gst.total_var_motif_evals) / 1e9) / (gst.ms_gpu_kernel * 1e-3),
                static_cast<unsigned long long>(gst.total_hits));
    std::printf("  CPU 8T     : %.2f ms (%.2fB evals/s) | hits=%llu | Speedup=%.1fx\n",
                cst.ms_total,
                (static_cast<double>(cst.total_var_motif_evals) / 1e9) / (cst.ms_total * 1e-3),
                static_cast<unsigned long long>(cst.total_hits),
                cst.ms_total / std::max(0.001, gst.ms_gpu_kernel));
    std::printf("  Parity     : max |GPU - CPU| = %.2e | motif_mismatch=%zu | splice_mismatch=%zu -> %s\n",
                max_err, idx_mismatch, splice_mismatch,
                (idx_mismatch == 0 && splice_mismatch == 0 && max_err < 1e-4) ? "PASS" : "FAIL");
    return (idx_mismatch == 0 && splice_mismatch == 0 && max_err < 1e-4) ? 0 : 1;
}

int run_scan(const motif::CliArgs& args) {
    print_gpu_info();
    std::string ref_path = args.get("ref");
    std::string vcf_path = args.get("vcf");
    std::string m_path   = args.get("motifs", "data/jaspar2024_core_vert.jaspar");
    std::string out_path = args.get("out", "");
    double p_cut         = args.get_d("p-cutoff", 1e-4);
    float min_delta      = static_cast<float>(args.get_d("min-delta", 0.08));
    size_t max_vars      = static_cast<size_t>(std::max(0, args.get_i("max-vars", 0)));
    bool nc_only         = (args.get_i("noncoding-only", 0) != 0);
    bool bench_cpu       = (args.get_i("bench-cpu", 1) != 0);

    if (ref_path.empty() || vcf_path.empty()) {
        throw std::runtime_error("Missing --ref <hg38.fa.gz> or --vcf <clinvar.vcf.gz>");
    }

    motif::MotifLibrary lib;
    lib.load_jaspar(m_path, p_cut, false);

    motif::ReferenceGenome ref;
    ref.load_fasta(ref_path);

    motif::VariantDataset ds;
    ds.load_vcf(vcf_path, ref, max_vars, nc_only);
    if (ds.vars.empty()) throw std::runtime_error("No valid SNVs loaded from VCF!");

    // Warmup GPU on first 4096 variants
    std::vector<motif::VariantMotifResult> warm;
    motif::gpu_scan_motifs(lib, ds.windows.data(), std::min<size_t>(4096, ds.vars.size()), warm, min_delta);

    // Full GPU scan!
    std::vector<motif::VariantMotifResult> res;
    auto gst = motif::gpu_scan_motifs(lib, ds.windows.data(), ds.vars.size(), res, min_delta);

    double evals_b = static_cast<double>(gst.total_var_motif_evals) / 1e9;
    std::printf("\n=== motif-gpu FULL SCAN SUMMARY ===\n");
    std::printf("  Variants x Motifs : %zu x %zu = %.3f BILLION variant-motif evaluations\n",
                ds.vars.size(), lib.motifs.size(), evals_b);
    std::printf("  GPU Kernel Time   : %.2f ms (%.3f s) -> %.2fB evals/s (%.0f vars/s)\n",
                gst.ms_gpu_kernel, gst.ms_gpu_kernel * 1e-3,
                evals_b / (gst.ms_gpu_kernel * 1e-3),
                static_cast<double>(ds.vars.size()) / (gst.ms_gpu_kernel * 1e-3));
    std::printf("  GPU + PCIe Total  : %.2f ms (H2D=%.1f, Kern=%.1f, D2H=%.1f ms) -> %.2fB evals/s\n",
                gst.ms_total, gst.ms_h2d, gst.ms_gpu_kernel, gst.ms_d2h,
                evals_b / (gst.ms_total * 1e-3));
    std::printf("  Disruptive Hits   : %llu / %zu variants (%.2f%%) at p<=%.1e, |delta_pct|>=%.2f\n",
                static_cast<unsigned long long>(gst.total_hits), ds.vars.size(),
                100.0 * static_cast<double>(gst.total_hits) / static_cast<double>(ds.vars.size()),
                p_cut, min_delta);

    // Breakdown by ClinVar clinical significance (Pathogenic vs VUS vs Benign!)
    uint64_t cat_tot[5] = {0}, cat_hit[5] = {0}, cat_strong[5] = {0}, cat_splice[5] = {0};
    for (size_t i = 0; i < ds.vars.size(); ++i) {
        int c = ds.vars[i].clnsig_cat;
        cat_tot[c]++;
        if (res[i].best_motif_idx >= 0) {
            cat_hit[c]++;
            if (std::fabs(res[i].delta_pct) >= 0.15f) cat_strong[c]++;
        }
        if ((res[i].splice_donor_ref > 3.0f && (res[i].splice_donor_alt - res[i].splice_donor_ref) <= -3.0f) ||
            (res[i].splice_acc_ref   > 4.0f && (res[i].splice_acc_alt   - res[i].splice_acc_ref)   <= -3.0f)) {
            cat_splice[c]++;
        }
    }
    const char* cnames[5] = {"Other", "Pathogenic/LP", "VUS", "Benign/LB", "Conflicting"};
    std::printf("\n--- ClinVar Stratification (TF Motif Disruption + Clinical Splice Loss) ---\n");
    for (int c = 1; c <= 4; ++c) {
        if (cat_tot[c] == 0) continue;
        std::printf("  %-14s: %9llu vars | TF-hit=%7llu (%.2f%%) | Strong(|d|>=0.15)=%6llu (%.2f%%) | SpliceLoss=%6llu (%.2f%%)\n",
                    cnames[c],
                    static_cast<unsigned long long>(cat_tot[c]),
                    static_cast<unsigned long long>(cat_hit[c]),
                    100.0 * cat_hit[c] / cat_tot[c],
                    static_cast<unsigned long long>(cat_strong[c]),
                    100.0 * cat_strong[c] / cat_tot[c],
                    static_cast<unsigned long long>(cat_splice[c]),
                    100.0 * cat_splice[c] / cat_tot[c]);
    }

    // Optional CPU 1T & 8T benchmark on first 16,384 variants (extrapolated transparently + exact parity check!)
    if (bench_cpu) {
        size_t nb = std::min<size_t>(16384, ds.vars.size());
        std::vector<motif::VariantMotifResult> c1, c8;
        auto st1 = motif::cpu_scan_motifs(lib, ds.windows.data(), nb, c1, 1, min_delta);
        auto st8 = motif::cpu_scan_motifs(lib, ds.windows.data(), nb, c8, 8, min_delta);

        double max_diff = 0.0;
        size_t mism = 0;
        for (size_t i = 0; i < nb; ++i) {
            max_diff = std::max<double>(max_diff, std::fabs(res[i].delta_pct - c8[i].delta_pct));
            if (res[i].best_motif_idx != c8[i].best_motif_idx &&
                std::fabs(std::fabs(res[i].delta_pct) - std::fabs(c8[i].delta_pct)) > 1e-4f) ++mism;
        }
        double scale = static_cast<double>(ds.vars.size()) / static_cast<double>(nb);
        double est_1t_s = (st1.ms_total * 1e-3) * scale;
        double est_8t_s = (st8.ms_total * 1e-3) * scale;
        double gpu_k_s  = gst.ms_gpu_kernel * 1e-3;
        double gpu_t_s  = gst.ms_total * 1e-3;
        std::printf("\n--- Head-to-Head CPU Reference (%zu real ClinVar vars, scaled to %zu) ---\n", nb, ds.vars.size());
        std::printf("  CPU 1T (C++ -O3) : %.2f ms for %zu -> est %.1f s (%.1f min) full | GPU Speedup = %.1fx (kern) / %.1fx (tot)\n",
                    st1.ms_total, nb, est_1t_s, est_1t_s / 60.0, est_1t_s / gpu_k_s, est_1t_s / gpu_t_s);
        std::printf("  CPU 8T (C++ -O3) : %.2f ms for %zu -> est %.1f s (%.1f min) full | GPU Speedup = %.1fx (kern) / %.1fx (tot)\n",
                    st8.ms_total, nb, est_8t_s, est_8t_s / 60.0, est_8t_s / gpu_k_s, est_8t_s / gpu_t_s);
        std::printf("  GPU vs CPU Parity: max |delta| = %.2e, mismatches = %zu / %zu\n", max_diff, mism, nb);
    }

    // Write top hits TSV if requested
    if (!out_path.empty()) {
        FILE* fp = std::fopen(out_path.c_str(), "w");
        if (!fp) throw std::runtime_error("Cannot open output TSV: " + out_path);
        std::fprintf(fp, "chrom\tpos\tid\tref\talt\tgene\tclnsig\tnoncoding\tmotif_id\tmotif_name\tstrand\toffset\tref_score\talt_score\tdelta_pct\tlog10_p_ref\tlog10_p_alt\tn_disrupted\tsplice_donor_ref\tsplice_donor_alt\tsplice_acc_ref\tsplice_acc_alt\n");
        static const char B[5] = {'A', 'C', 'G', 'T', 'N'};
        size_t written = 0;
        for (size_t i = 0; i < ds.vars.size(); ++i) {
            const auto& r = res[i];
            bool sp_hit = (r.splice_donor_ref > 3.0f && (r.splice_donor_alt - r.splice_donor_ref) <= -3.0f) ||
                          (r.splice_acc_ref   > 4.0f && (r.splice_acc_alt   - r.splice_acc_ref)   <= -3.0f);
            if (r.best_motif_idx < 0 && !sp_hit) continue;
            const auto& v = ds.vars[i];
            const char* mid = (r.best_motif_idx >= 0) ? lib.motifs[static_cast<size_t>(r.best_motif_idx)].id.c_str() : ".";
            const char* mnm = (r.best_motif_idx >= 0) ? lib.motifs[static_cast<size_t>(r.best_motif_idx)].name.c_str() : ".";
            std::fprintf(fp, "%s\t%u\t%s\t%c\t%c\t%s\t%s\t%u\t%s\t%s\t%c\t%d\t%.3f\t%.3f\t%.4f\t%.2f\t%.2f\t%u\t%.2f\t%.2f\t%.2f\t%.2f\n",
                         ref.chroms[static_cast<size_t>(v.chrom_id)].name.c_str(),
                         v.pos1, v.id.c_str(), B[v.ref_base], B[v.alt_base],
                         v.gene.empty() ? "." : v.gene.c_str(),
                         v.clnsig.empty() ? "." : v.clnsig.c_str(),
                         v.is_noncoding, mid, mnm,
                         r.best_strand ? '-' : '+', r.best_offset,
                         r.ref_score, r.alt_score, r.delta_pct,
                         r.log10_p_ref, r.log10_p_alt, r.n_disrupted,
                         r.splice_donor_ref, r.splice_donor_alt,
                         r.splice_acc_ref, r.splice_acc_alt);
            ++written;
        }
        std::fclose(fp);
        std::printf("[motif-gpu] Wrote %zu disruptive variant annotations to %s\n", written, out_path.c_str());
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        auto args = motif::CliArgs::parse(argc, argv);
        if (args.cmd.empty() || args.cmd == "--help" || args.cmd == "-h") {
            print_usage();
            return 0;
        }
        if (args.cmd == "selftest") return run_selftest(args);
        if (args.cmd == "scan") return run_scan(args);
        std::fprintf(stderr, "Unknown command: %s\n", args.cmd.c_str());
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
