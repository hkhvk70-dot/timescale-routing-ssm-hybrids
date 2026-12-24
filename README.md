# Don't Scramble the Clocks: Lineage-Specific Timescale Routing and Critical-Head Quantization in State-Space and Hybrid LLMs

**Author:** Qingyuan Wu (Independent Researcher, `hkhvk70@gmail.com`)

**Full Preprint PDF (v4.0 — 17 checkpoints, 6 lineages, 13 figures, Campaigns 11–14D):** [`Qingyuan_Wu_2026_Dont_Scramble_the_Clocks_v4.pdf`](Qingyuan_Wu_2026_Dont_Scramble_the_Clocks_v4.pdf)  
**Complete arXiv / Overleaf Source Bundle (with `.bbl`):** [`arxiv_submission_v4_with_bbl.zip`](arxiv_submission_v4_with_bbl.zip)  
**ICML 2027 Two-Column Draft (double-blind):** [`icml2027/main_icml.pdf`](icml2027/main_icml.pdf)  
**ICML 2027 Source Bundle:** [`icml2027/icml2027_submission_bundle.zip`](icml2027/icml2027_submission_bundle.zip)

---

## Abstract

Across **17 open-weight checkpoints** spanning **six architectural lineages** (`1.2B–35B` parameters)—selective state-space models (Mamba-1/2), delta-rule linear RNNs (RWKV-7), SSM–Attention hybrids (Falcon-H1, Zamba2, Bamba/Granite), and frontier Gated DeltaNet hybrids with 4-stream Hyper-Connections (`Qwen4-35B-A3B`)—we test pure multiplicative log-ratio timescale interventions validated by exact `m=1.0` identity (`|ΔNLL| < 1e-4`), `N=50` state-carry gates, and `N=50` real-`Δt` FP32 ODE/DeltaNet parity (`min cos >= 0.99995` across 17/17 models).

### Key Findings (v4.0 / Campaigns 11–14D — Honest Self-Audit Edition)
1. **Granularity Reality Check (Retracting Coarse `per_head_sym` Overgeneralization):** All 4/4 tested architectures (`Qwen4-35B-A3B` 4-bit, `RWKV7-7.2B` 4-bit, `Mamba-Codestral-7B` 4-bit, `Falcon-H1-7B` 3-bit) show catastrophic `out_proj` collapse under coarse `per_head_sym` (1 scale per `[d_out, dv]` slice) **but are completely lossless under industry-standard `g128_asym`** (`ΔNLL = -0.001` to `+0.040`; `GPTQ g128 = -0.011` to `+0.001`). Real `Qwen4` public benchmarks (`MMLU=120 / ARC-C=80 / GSM8K=32`) confirm 4-bit `g128` integrity. On `RWKV7-7.2B`, `H128` Hadamard rotation harms 4-bit (`+0.171` vs `+0.036`) due to cross-head mixing (`dv=64`); at 3/2-bit even intra-head `H64` degrades `RWKV-7`.
2. **`Qwen4` 8-Octile Anatomy & `19.3×` Superadditive Cascade:** Under coarse `per_head_sym` INT4, the eight single-octile `ΔNLL` penalties sum to `+0.348` versus `+6.717` jointly (`19.3×` gap), triggered by U-shaped heavy-tail extremes in `O1` (`0.03–0.78t`, kurtosis `26.2`, max `346.4`, crest `32.1`). Protecting `O1` alone rescues R4K to `95.3%`.
3. **Complete 4-Lineage `g128` INT2 Atlas (`12.5%` BF16 protection):**
   - **Static heavy-tail rules win 3/4 lineages:** Zero-calibration `Kurt12`/`Crest12` dominate `Falcon-H1-7B` (`+0.026/+0.053` vs `+0.398`, matching `GPTQ +0.023`), `Mamba-Codestral-7B` (`Kurt12 +0.229`, `100%/73.4%`), and `RWKV7-7.2B` (`Crest12 +0.139`, `94.5%/50.0%`; `Kurt12 +0.161`, `95.3%/43.8%` — `39.5×` below `All +5.491`, beating `Slow12 +0.356` and `Hess12 +5.254`).
   - **Unique dynamical exception (`Qwen4-35B-A3B`):** On `g128` INT2, `Kurt12 (+0.216)` and `Crest12 (+0.214)` fail to beat `Slow12 (+0.210)`, whereas decay clock **`Fast12` slashes `ΔNLL` by `51.4%`** (`+0.244 → +0.119`), matching calibrated `Hess12 (+0.109)`.
   - **Short-Calibration `AWQ`/`GPTQ` 4K RULER Trap:** Calibrated on 12 short (`≤256t`) neutral passages, 2-bit `AWQ`/`GPTQ` on `Mamba-Codestral-7B` improve neutral `ΔNLL` (`+0.178/+0.013` vs `+0.397`) **yet collapse 4K RULER (`65.6% → 18.8%/37.5%`)**, rescued by `Slow12` (`50.0%/45.3%`).
4. **Honest Negative Boundary — A5 Frequency-Split YaRN (`RWKV7-13.3B`):** Across 24 arms (sign parity `0.00e+00`), no arm clears the `+6 pp` R16K gate (best: `yarn_ramp_8_256_2x`, `R4K=96.9%`, `R8K=87.5%`, `R16K=40.6%` vs `37.5%` base; negative control `<2t` also hits `40.6%`). Stretching slow heads `4×–8×` leaves `ΔNLL ≤ +0.0037` yet breaks `R8K/R16K` (`12.5%–27.1%`).
5. **Core Mechanisms Retained from v1–v3:** Relative clocks over absolute scale across 6 lineages, deep `<2t` smearing falsified on 15/16 models, 10/10 parallel-vs-sequential hybrid dichotomy (incl. 4-stream HC `Qwen4`), 4K–16K RULER invariants, and **30/30 converged 4-chain Folded-NCP Bayesian HMC fits** (`Split-Rhat <= 1.0084`, `Bulk-ESS >= 486.2`).

## Reproducibility Checksums (`SHA-256`)
- `c10_frozen_stimuli.json`: `0086c7027fcca7a58b9562adb924bf5aebed12753288d3829c28c5331a5a6602`
- `c11_preregistered_protocol.json`: `d3a547d8b7cc0e7f24f8c617d0309e496a124e3c979546da91505923a94e7cf8`
- `c12_preregistered_protocol.json`: `27f14e3d4ec7093e5b3a368d3effee3e555bd24e385b9b60e9d7df9d9e8d7826`
- `c12_ruler_stimuli.json`: `f2fcb2b98a77683df5924883b582904aa5d238fa7a0092cdd750f9a297845b89`
- `c13_preregistered_protocol.json`: `e667a011deea855b53186aea79faa5cccc56cf2c10c7e850931bd3a7bd0035fb`
- `c13_long_ruler_stimuli.json`: `99f387eaf7cbfecd347e778b3ed42d45bc208e8026bdc4e8aa98bb6a8ecaa90b`
- `c14_preregistered_protocol.json`: `20ed2f854d947210a5982ce7ff1ba6b1ef8216d4dd6e5558480a7dc14e25ed21`
- `c14_general_benchmarks.json`: `4d90744aebec0e968f2bdca3e874e2b17f723633bcb028dd8222db2fb35b6091`

## Citation

```bibtex
@misc{wu2026dontscrambleclocks,
  title={Don't Scramble the Clocks: Lineage-Specific Timescale Routing and Critical-Head Quantization in State-Space and Hybrid LLMs},
  author={Wu, Qingyuan},
  year={2026},
  note={Independent Researcher Preprint (v4.0)}
}
```
