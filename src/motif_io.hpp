#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace motif {

static constexpr int MAX_MOTIF_LEN = 32;   // Supports motifs up to 32 bp (covers 99.9% of JASPAR 2024!)
static constexpr int WINDOW_HALF   = 31;   // +/- 31 bp around SNV -> 63 bp context window
static constexpr int WINDOW_LEN    = 63;   // 2 * WINDOW_HALF + 1 (fits in 64 bytes -> 16 uint32s / 4 uint4s!)
static constexpr int PVAL_BINS     = 256;  // Exact TFMPvalue quantized CDF lookup bins per motif

struct MotifMatrix {
    std::string id;          // e.g. "MA0004.1"
    std::string name;        // e.g. "ARNT"
    int length = 0;          // 4..32 bp
    float min_score = 0.0f;  // minimum possible log-odds score
    float max_score = 0.0f;  // maximum possible log-odds score
    float inv_range = 1.0f;  // 1.0 / (max_score - min_score)
    float total_ic  = 0.0f;  // total information content (bits)
    float p_thresh_score = 0.0f; // raw log-odds score threshold for target p-value (e.g. 1e-4)
    // Flat [MAX_MOTIF_LEN * 4] log-odds PWM (A,C,G,T) padded with 0 beyond length
    float pwm[MAX_MOTIF_LEN * 4];
    // Reverse-complement PWM precomputed so GPU never reverses indices!
    float pwm_rc[MAX_MOTIF_LEN * 4];
    // Exact TFMPvalue log10(P(Score >= s)) lookup table over [min_score .. max_score] (256 bins!)
    float log10_pval_cdf[PVAL_BINS];
};

struct MotifLibrary {
    std::vector<MotifMatrix> motifs;
    double p_cutoff = 1e-4;
    void load_jaspar(const std::string& path, double p_cutoff = 1e-4, bool human_bg = false);
};

// Compact 2-bit-per-base + N-mask genome store (~800 MB RAM for full GRCh38!)
struct ReferenceGenome {
    struct Chrom {
        std::string name;     // normalized without "chr" (e.g. "1".."22","X","Y","MT")
        uint32_t length = 0;
        std::vector<uint8_t> seq; // 1 byte/base (0=A,1=C,2=G,3=T,4=N) -> fast O(1) slice!
    };
    std::vector<Chrom> chroms;
    std::unordered_map<std::string, int> name_to_id;

    static std::string norm_chrom(const std::string& s);
    void load_fasta(const std::string& path);
    // Extract 63-bp reference window centered at 1-based pos (window[31] == ref base).
    // Returns false if chrom missing or pos out of bounds.
    bool extract_window(int cid, uint32_t pos1, uint8_t out_win[64]) const;
};

struct VariantRecord {
    int32_t chrom_id = -1;
    uint32_t pos1 = 0;        // 1-based genomic coordinate
    uint8_t ref_base = 4;     // 0=A,1=C,2=G,3=T
    uint8_t alt_base = 4;     // 0=A,1=C,2=G,3=T
    uint8_t clnsig_cat = 0;   // 0=Other, 1=Pathogenic/LP, 2=VUS, 3=Benign/LB, 4=Conflicting
    uint8_t is_noncoding = 0; // 1 if UTR/intron/upstream/downstream/noncoding/intergenic
    std::string id;           // rsID or ClinVar ID
    std::string gene;         // GENEINFO symbol
    std::string clnsig;       // raw CLNSIG string
    std::string mc;           // molecular consequence
};

struct VariantDataset {
    std::vector<VariantRecord> vars;
    // Flat [n_vars * 64] reference 63-bp windows (byte 63 = alt_base!) ready for direct GPU H2D!
    std::vector<uint8_t> windows;
    size_t skipped_non_snv = 0;
    size_t skipped_ref_mismatch = 0;

    void load_vcf(const std::string& vcf_path,
                  const ReferenceGenome& ref,
                  size_t max_variants = 0,
                  bool noncoding_only = false);
};

} // namespace motif
