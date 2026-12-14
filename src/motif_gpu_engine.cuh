#pragma once

#include "motif_io.hpp"
#include <cstdint>
#include <vector>

namespace motif {

// Per-variant summary of the strongest TF-motif disruption AND clinical splice-site disruption!
struct VariantMotifResult {
    int32_t best_motif_idx = -1; // index into MotifLibrary::motifs (-1 if no hit at p<=cutoff)
    int16_t best_offset = 0;     // motif start offset relative to variant (negative..0)
    uint8_t best_strand = 0;     // 0='+', 1='-'
    uint8_t n_disrupted = 0;     // capped count (0..255) of TF motifs disrupted at p<=cutoff & |delta|>=cut
    float ref_score = 0.0f;      // raw log-odds score on REF allele
    float alt_score = 0.0f;      // raw log-odds score on ALT allele
    float delta_pct = 0.0f;      // (pct_alt - pct_ref): negative=loss-of-binding, positive=gain-of-binding
    float log10_p_ref = 0.0f;    // exact TFMPvalue log10(P(Score >= ref_score))
    float log10_p_alt = 0.0f;    // exact TFMPvalue log10(P(Score >= alt_score))
    float splice_donor_ref = -99.0f;  // MaxEntScan-style 5' donor 9-mer score (REF)
    float splice_donor_alt = -99.0f;  // MaxEntScan-style 5' donor 9-mer score (ALT)
    float splice_acc_ref   = -99.0f;  // MaxEntScan-style 3' acceptor 23-mer score (REF)
    float splice_acc_alt   = -99.0f;  // MaxEntScan-style 3' acceptor 23-mer score (ALT)
};

struct ScanStats {
    size_t n_variants = 0;
    size_t n_motifs = 0;
    uint64_t total_var_motif_evals = 0; // n_variants * n_motifs
    uint64_t total_hits = 0;
    double ms_h2d = 0.0;
    double ms_gpu_kernel = 0.0;
    double ms_d2h = 0.0;
    double ms_total = 0.0;
};

// GPU engine: scans all N variants x all M JASPAR motifs (both strands, all overlapping offsets)
// + exact TFMPvalue CDF + 5'/3' clinical splice-site disruption!
ScanStats gpu_scan_motifs(const MotifLibrary& lib,
                          const uint8_t* windows_64b, // [n_vars * 64]
                          size_t n_vars,
                          std::vector<VariantMotifResult>& results_out,
                          float min_abs_delta_pct = 0.05f);

// Exact CPU reference (for bit-exact verification & multi-core CPU baseline benchmarking!)
ScanStats cpu_scan_motifs(const MotifLibrary& lib,
                          const uint8_t* windows_64b,
                          size_t n_vars,
                          std::vector<VariantMotifResult>& results_out,
                          int n_threads = 1,
                          float min_abs_delta_pct = 0.05f);

} // namespace motif
