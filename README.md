# Don't Scramble the Clocks: Lineage-Specific Timescale Routing and Critical-Head Quantization in State-Space and Hybrid LLMs

**Author:** Qingyuan Wu (Independent Researcher, `hkhvk70@gmail.com`)

**Full Preprint PDF (v3.0 — 17 checkpoints, 6 lineages, 10 figures, Campaign 13 closure):** [`Qingyuan_Wu_2026_Dont_Scramble_the_Clocks_v3.pdf`](Qingyuan_Wu_2026_Dont_Scramble_the_Clocks_v3.pdf)  
**Complete arXiv / Overleaf Source Bundle (with `.bbl`):** [`arxiv_submission_v3_with_bbl.zip`](arxiv_submission_v3_with_bbl.zip)  
**ICML 2027 Two-Column Draft (double-blind):** [`icml2027/main_icml.pdf`](icml2027/main_icml.pdf)  
**ICML 2027 Source Bundle:** [`icml2027/icml2027_submission_bundle.zip`](icml2027/icml2027_submission_bundle.zip)

---

## Abstract

Across **17 open-weight checkpoints** spanning **six architectural lineages** (`1.2B–35B` parameters)—selective state-space models (Mamba-1/2), delta-rule linear RNNs (RWKV-7), SSM–Attention hybrids (Falcon-H1, Zamba2, Bamba/Granite), and frontier Gated DeltaNet hybrids with 4-stream Hyper-Connections (`Qwen4-35B-A3B`)—we test pure multiplicative log-ratio timescale interventions validated by exact `m=1.0` identity (`|ΔNLL| < 1e-4`), `N=50` state-carry gates, and `N=50` real-`Δt` FP32 ODE/DeltaNet parity (`min cos >= 0.99995` across 17/17 models).

### Key Findings (v3.0 / Campaigns 11–13)
1. **Confound-Controlled Quantization & Zero-Calibration `Fastest-12.5%`:** On `Qwen4-35B-A3B` INT4 (12.5% = 120/960 heads kept in BF16), standard heuristics fail badly (`Weight-Norm = 23.4%`, `AWQ = 42.2%`, `ΔNLL = +5.17`). Zero-task-calibration **`Fastest-hl`** achieves **`95.3%`** on 4K RULER and cuts neutral LM `ΔNLL` by **10.9×** (`+6.56 → +0.60`, vs `Slowest-hl = 26.6%`). Parameter-locus ablations prove **100% of INT4 collapse originates in `out_proj` columns** (not `in_proj_a` or activations, both `100.0%`). Actual nibble-packed INT4+BF16 compresses 30 `out_proj` matrices from `503.3 → 173.0 MB` (`2.91×`, lossless roundtrip verified). Cross-lineage tests across five additional models confirm `AWQ` fails consistently (`6.2%–42.2%`), while optimal loci vary by lineage and `RWKV7-7.2B` collapses uniformly under 12.5% budgets.
2. **Superadditive `2×2` Interactions & Double Dissociation (`Qwen4`):** `L0-only = 96.6%` and `L1+-only = 81.4%` imply `78.0%` additively, yet `Full Wall = 42.2%` (`-35.8 pp` excess collapse); forbidding `L1+ <2t` slowing rescues `84.5%` (`+42.3 pp`). Defending `Wall` favors `Early L0–L3` (`89.7%`), whereas defending `INT4` favors `Fastest-hl` (`95.3%`).
3. **Spacing Cliff, 16K/QA/CWE, & Honest `P2b` Falsification:** `Qwen4` tolerates `σ ≤ 1.00 oct` jitter (`100.0%` R4K) and monotone power warps `γ ∈ [0.50, 1.50]` (`98.4%–100.0%`) before plunging at `γ = 2.00` (`51.6%` R4K); `16K Base = 100.0%`. On `Falcon-H1-7B`, `RankPres` holds on `16K MK-NIAH` (`87.5%` vs `17.7%` `Wall`), `4K QA` (`76.0%` vs `4.2%`), and `4K CWE` (`0.952` vs `0.731` AUC). Naive uniform horizon stretching (`P2b`) is **falsified on pure `RWKV7-13.3B`** (`m: 1.0 → 4.0×` monotonically degrades `4K 96.9→35.9%`, `8K 83.3→29.2%`, `16K 37.5→21.9%`).
4. **Full FP32 & Pure RWKV-7 Verification:** Pure step-by-step FP32 RWKV-7 recurrence matches FLA `chunk_rwkv7` across `Base/Wall/RankPres` (`min cos >= 0.999913`; fused vs ref `= 1.000000`). Full FP32 readmission verifies `Bamba-9B-v2` (`1.0× KL = 0.0494`), `Granite-tiny` (`1.0× KL = 0.0002`, residual `Wall KL = 0.0893`), and fills all four missing `L1+ ≥ 2t` values.
5. **30/30 Converged Hierarchical Bayesian Fits:** All **30/30** four-chain Folded-NCP nested-seed HMC fits converge with `Split-Rhat <= 1.0084` and `Bulk-ESS >= 486.2`.

## Reproducibility Checksums (`SHA-256`)
- `c10_frozen_stimuli.json`: `0086c7027fcca7a58b9562adb924bf5aebed12753288d3829c28c5331a5a6602`
- `c11_preregistered_protocol.json`: `d3a547d8b7cc0e7f24f8c617d0309e496a124e3c979546da91505923a94e7cf8`
- `c12_preregistered_protocol.json`: `27f14e3d4ec7093e5b3a368d3effee3e555bd24e385b9b60e9d7df9d9e8d7826`
- `c12_ruler_stimuli.json`: `f2fcb2b98a77683df5924883b582904aa5d238fa7a0092cdd750f9a297845b89`
- `c13_preregistered_protocol.json`: `e667a011deea855b53186aea79faa5cccc56cf2c10c7e850931bd3a7bd0035fb`
- `c13_long_ruler_stimuli.json`: `99f387eaf7cbfecd347e778b3ed42d45bc208e8026bdc4e8aa98bb6a8ecaa90b`

## Citation

```bibtex
@misc{wu2026dontscrambleclocks,
  title={Don't Scramble the Clocks: Lineage-Specific Timescale Routing and Critical-Head Quantization in State-Space and Hybrid LLMs},
  author={Wu, Qingyuan},
  year={2026},
  note={Independent Researcher Preprint (v3.0)}
}
```
