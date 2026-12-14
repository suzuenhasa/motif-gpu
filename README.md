> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# motif-gpu

**Zero-dependency CUDA C++17 Non-Coding ClinVar VUS Transcription-Factor Motif & Clinical Splice-Site Disruption Engine.**

`motif-gpu` evaluates **every SNV** in a whole-genome or clinical VCF (all **4.29M real NCBI ClinVar GRCh38 SNVs**!) against **all 878 JASPAR 2024 CORE Vertebrate Transcription Factor PWMs** (both strands, every overlapping offset, exact `TFMPvalue` DP p-value CDFs) **plus** human 5' donor (9-mer) and 3' acceptor (23-mer) splice-site disruption — in **1.20 seconds** on an RTX 2070 (**3.14 billion variant×motif evaluations/s**, **95.9× faster** than 8-core C++ `-O3`, **484.3× faster** than 1-core C++ `-O3`, and **bit-for-bit `0.00e+00` identical** to CPU!).

![motif-gpu Benchmark on All 4.29M Real NCBI ClinVar GRCh38 SNVs](results/motif_gpu_benchmark.png)

---

## Verified Benchmark (All 4,289,934 Real NCBI ClinVar GRCh38 SNVs × 878 JASPAR 2024 Motifs)

| Implementation (RTX 2070, SM 7.5 vs. 8-Core CPU) | Total Evaluations | Wall Time | Throughput | Speedup | Max \|GPU − CPU\| |
|---|---:|---:|---:|---:|---:|
| **`motif-gpu` (GPU Kernel)** | **3.767 Billion** | **1.20 s** | **3.14B evals/s** (`3.58M vars/s`) | **95.9× vs 8T / 484.3× vs 1T** | **`0.00e+00`** |
| **`motif-gpu` (GPU + PCIe)** | **3.767 Billion** | **1.42 s** | **2.65B evals/s** (`3.01M vars/s`) | **80.7× vs 8T / 407.7× vs 1T** | **`0.00e+00`** |
| C++ `-O3` Reference (8 CPU threads) | 3.767 Billion | 115.0 s (`1.9 min`) | 0.033B evals/s | 1.0× (8T) | Reference |
| C++ `-O3` Reference (1 CPU thread) | 3.767 Billion | 580.5 s (`9.7 min`) | 0.006B evals/s | 1.0× (1T) | Reference |

### Real NCBI ClinVar Clinical Stratification (4,289,934 SNVs, 0 ref-mismatches)

| ClinVar Category | SNVs | TF Motif Hit (`p≤1e-4, \|Δ\|≥0.10`) | Strong TF Disruption (`\|Δ\|≥0.15`) | Clinical Splice Loss (`Δ≤-3 bits`) |
|---|---:|---:|---:|---:|
| **Pathogenic / Likely Pathogenic** | 199,115 | 90,615 (45.51%) | 33,610 (16.88%) | **62,804 (31.54% — 2.36× vs Benign)** |
| **VUS (Uncertain Significance)** | 2,325,264 | 1,081,374 (46.51%) | 410,415 (17.65%) | 324,999 (13.98%) |
| **Conflicting Interpretations** | 176,700 | 80,750 (45.70%) | 32,022 (18.12%) | 23,381 (13.23%) |
| **Benign / Likely Benign** | 1,345,441 | 643,225 (47.81%) | 244,076 (18.14%) | 179,726 (13.36%) |

---

## Architecture

1. **Register-Packed 63-bp Variant Context (`3 × uint64_t`)**: Every variant's ±31 bp genomic window is packed once into `seq_lo`, `seq_hi`, and `n_mask` (zero global sequence reads during the entire 878-motif sweep, single-cycle `'N'` masking, and 1-instruction funnel shifts to extract any ≤32-bp motif window!).
2. **O(1) Exact Alt-Allele Delta Scoring**: Instead of rescoring the full motif on both alleles, `alt_score = ref_score - pwm[vpos, ref] + pwm[vpos, alt]` evaluates both alleles simultaneously across both strands.
3. **SMEM Motif Tiling (`MTILE = 16`, 16.6 KB SMEM)**: Cooperatively loads 16 forward + reverse-complement PWMs into shared memory for zero-conflict broadcast across 256 threads/CTA.
4. **Exact `TFMPvalue` DP Score-Distribution CDFs**: Precomputes exact discrete dynamic-programming score-tail probabilities (`Touzet & Varré, 2007`) for every motif in ~75 ms at startup, giving O(1) exact `log10(p_ref)` and `log10(p_alt)` lookups on GPU.
5. **Simultaneous 5' Donor (9-mer) & 3' Acceptor (23-mer) Splice Scoring**: Evaluates canonical splice-site log-odds disruption in constant memory during the same kernel pass.

---

## Build & Usage

```bash
make -j4

# GPU-vs-CPU bit-exact parity self-test
./motif-gpu selftest --motifs data/jaspar2024_core_vert.jaspar

# Full ClinVar or 30x WGS regulatory motif + splice disruption scan
./motif-gpu scan \
  --ref hg38.fa.gz \
  --vcf clinvar_grch38.vcf.gz \
  --motifs data/jaspar2024_core_vert.jaspar \
  --out results/clinvar_motif_hits.tsv \
  --p-cutoff 1e-4 --min-delta 0.10
```

## License

MIT License — see [LICENSE](LICENSE).
