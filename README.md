# Don't Scramble the Clocks: Lineage-Specific Timescale Routing and Critical-Head Quantization in State-Space and Hybrid LLMs

**Author:** Qingyuan Wu (Independent Researcher, `hkhvk70@gmail.com`)

**Full Preprint PDF (v2 — 17 checkpoints, 6 lineages, 6 figures, 11 tables):** [`Qingyuan_Wu_2026_Dont_Scramble_the_Clocks_v2.pdf`](Qingyuan_Wu_2026_Dont_Scramble_the_Clocks_v2.pdf)  
**Complete arXiv / Overleaf Source Bundle (with `.bbl`):** [`arxiv_submission_v2_with_bbl.zip`](arxiv_submission_v2_with_bbl.zip)  
**ICML 2027 8-Page Two-Column Draft:** [`icml2027/main_icml.pdf`](icml2027/main_icml.pdf)

---

## Abstract

Modern sub-quadratic language models—including selective state-space models (Mamba-1/2), delta-rule linear recurrent networks (RWKV-7), SSM–Attention hybrids (Falcon-H1, Zamba2, Bamba/Granite), and frontier Gated DeltaNet hybrids with 4-stream Hyper-Connections (`Qwen4-35B-A3B`)—equip each recurrent layer with a multi-timescale bank of per-head decay rates. Across **17 open-weight checkpoints** spanning **six architectural lineages** (`1.2B–35B` parameters), including a **5-checkpoint untouched held-out validation cohort**, a **3-checkpoint full IEEE-754 `float32` readmission cohort**, and **Campaign 12** (`Qwen/Qwen4-35B-A3B`, real 4K/8K RULER benchmarks, and constructive low-bit quantization), we perform pure multiplicative log-ratio timescale interventions validated by exact `m=1.0` active identity (`|ΔNLL| < 1e-4`), `N=50` chunked-vs-step state-carry gates, and `N=50` real-$\Delta t$ `float32` ODE/DeltaNet parity (`min cos >= 0.99995` across all 17/17 models).

### Key Findings (v2 / Campaign 12)
1. **Relative Clocks Over Absolute Scale — With a Lineage-Specific Invariance Hierarchy:** Uniformly scaling all decay rates by `0.25x–8.0x` preserves `99.2%–100.0%` recall on `Qwen4-35B-A3B`, whereas scrambling relative timescales (`Wall`) collapses retrieval by `-50.8 pp` (`K=16`) to `-87.9 pp` (real 4K/8K RULER). At 4K–8K real prose, parallel `Falcon-H1-7B` requires only intra-layer **ordinal rank order** (`RankPres = 92.5% / 89.6%` vs `Wall = 12.8% / 10.0%`), whereas `Qwen4-35B-A3B` requires **exact inter-head log-spacing** (`Uniform 4x = 100.0%` at 8K vs `RankPres = 11.7%`).
2. **Deep-Layer (`L >= 1`) Local Fast-Head (`<2-token`) Smearing Is Decisively Falsified:** Directly slowing `<2-token` heads in `L >= 1` by matched octave displacement leaves **15/16** competent checkpoints intact (`86.1%–100.0%`, including `100.0%` on `Qwen4-35B-A3B`, `99.4%` on `Falcon-H1-34B`, and `99.7%` on `RWKV7-7.2B`).
3. **10/10 Hybrid Architectural Dichotomy (Causal Activation Patching):** Patching clean Attention `K, V` into `Wall`-corrupted models rescues **5/5 parallel hybrids** (`Falcon-H1`: `34.1%–99.7%`, including `+79.1 pp` on pure pretrained `Falcon-H1-7B-Base`), whereas **5/5 sequential interleaved hybrids**—including 4-stream Hyper-Connection `Qwen4-35B-A3B`—suffer downstream readout corruption during filler/query processing (`SSMFilQ` rescue: `100.0%` on `Qwen4` `K=16` and `97.9%` on real 4K RULER; `98.4%` on `Zamba2-7B-FP32`, `92.2%` on `Zamba2-2.7B`).
4. **Constructive Payoff — Zero-Shot 4-Bit Quantization Protection Across 10x Longer Context:** Exact bidirectional `|Δ|`-matched lesions separate Top-12.5% from Bottom-12.5% heads by up to **80.5 pp** on `Qwen4-35B-A3B` (`19.5%` vs `100.0%`). Protecting only those Top-12.5% heads (discovered on disjoint `N=32` short ~400-token episodes) in BF16 while quantizing the remaining 87.5% to 4-bit transfers **zero-shot to real 4,216-token RULER**, rescuing accuracy from **`15.6% -> 89.1%` (`+73.5 pp` over All-Quant, `+51.9 pp` over matched 5-seed Random-12.5% protection at `37.2%`)** and slashing neutral LM `ΔNLL` by **85%** (`+6.56 -> +0.98 nats`), while transparently delineating 3-bit floor boundaries.
5. **Converged Hierarchical Bayesian Inference:** 26/26 converged 4-chain folded non-centered nested-seed HMC fits (`Split-Rhat <= 1.0084`, `Bulk-ESS >= 503.9`).

## Reproducibility Checksums (`SHA-256`)
- `c10_frozen_stimuli.json`: `0086c7027fcca7a58b9562adb924bf5aebed12753288d3829c28c5331a5a6602`
- `c11_preregistered_protocol.json`: `d3a547d8b7cc0e7f24f8c617d0309e496a124e3c979546da91505923a94e7cf8`
- `c12_preregistered_protocol.json`: `27f14e3d4ec7093e5b3a368d3effee3e555bd24e385b9b60e9d7df9d9e8d7826`
- `c12_ruler_stimuli.json`: `f2fcb2b98a77683df5924883b582904aa5d238fa7a0092cdd750f9a297845b89`

## Citation

```bibtex
@misc{wu2026dontscrambleclocks,
  title={Don't Scramble the Clocks: Lineage-Specific Timescale Routing and Critical-Head Quantization in State-Space and Hybrid LLMs},
  author={Wu, Qingyuan},
  year={2026},
  note={Independent Researcher Preprint (v2)}
}
```
