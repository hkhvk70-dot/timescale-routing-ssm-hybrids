# Don't Scramble the Clocks: Lineage-Specific Timescale Routing and Critical-Head Quantization in State-Space and Hybrid LLMs

**Author:** Qingyuan Wu (Independent Researcher, `hkhvk70@gmail.com`)

**Full Preprint PDF (v5.0 — 17 checkpoints, 6 lineages, 16 figures, Campaigns 11–15):** [`Qingyuan_Wu_2026_Dont_Scramble_the_Clocks_v5.pdf`](Qingyuan_Wu_2026_Dont_Scramble_the_Clocks_v5.pdf)  
**Complete arXiv / Overleaf Source Bundle (with `.bbl`):** [`arxiv_submission_v5_with_bbl.zip`](arxiv_submission_v5_with_bbl.zip)  
**ICML 2027 Two-Column Draft (double-blind):** [`icml2027/main_icml.pdf`](icml2027/main_icml.pdf)  
**ICML 2027 Source Bundle:** [`icml2027/icml2027_submission_bundle.zip`](icml2027/icml2027_submission_bundle.zip)

---

## Companion Empirical Report (v7.0 / Campaign 17 — Single-GPU Stitching, Bit-Packing & Dual-State Memory)
- **Standalone 16-Page Companion PDF (`Overfull \hbox = 0`):** [`Qingyuan_Wu_2026_Stitching_and_Dual_State_Architectures_v7.pdf`](Qingyuan_Wu_2026_Stitching_and_Dual_State_Architectures_v7.pdf)
- **Prior-Art Attribution, Negative Boundaries & Scope Guide:** [`README_C17.md`](README_C17.md) | **SHA-256 Manifest:** [`c17_sha256_manifest.json`](c17_sha256_manifest.json) | **Full Repro Bundles:** [Release `v7.0`](https://github.com/hkhvk70-dot/timescale-routing-ssm-hybrids/releases/tag/v7.0)
- **Honest Scope & Novelty Summary (`12 GB RTX 5070 Ti Laptop GPU`, `$0.00` cloud spend, `0.5B–1.5B` backbones):** Explicitly distinguishes consumer-GPU corroborations of prior/concurrent mechanisms (`MOHAWK`, `Mamba-in-Llama`, `Infini-attention`, `Hymba`, `Titans`, `LatentPort`, `HST`, `Attention Spoils Recurrence`, `Hu et al. 2026`) from two new empirical findings: **(1)** cross-tokenizer, cross-family transfer of a **`0.899 MB` genuine `torch.uint8` 2-bit (`Crest12`)** Gated-Delta hippocampus from pure Transformer `Qwen2.5-0.5B` into frozen 36-layer Mamba2-Attention `Falcon-H1-0.5B` via `A=1,024` Loewdin anchors (`96.15%` zero-shot cross-family anchor oracle, `66.67%` candidate / `40.28%` open-vocab 2-bit recall, `p = 3.73e-9`); and **(2)** a **2-bit QAT double-trap** where kurtosis flattening hurts 2-bit STE-QAT retrieval (`-18.75 pp`, `p = 0.0075`) and `0%-BF16` STE-QAT erodes `1.5B` factual MMLU below PTQ (`46.67% -> 37.50%`), resolved `+10.83 pp` (`p = 0.0241`) by `Hybrid Crest12 + STE-QAT` (`4.01x` physical `uint8` byte compression).

---

## Key Highlights (v5.0 / Campaigns 11–15)
1. **In-Sample `GPTQ`/`AWQ` Trap Across 6/6 Lineages (`C15-1 / C15-3`):** `c10["neutral_calib_12"]` contained only `337–417` tokens; evaluating `GPTQ` (`damp=0.01`) out-of-sample causes severe collapse on 2-bit `Mamba-Codestral-7B` (`16K` calib: `ΔNLL=+1.255, K16=42.2%, R4K=18.8%`) and `RWKV7-7.2B` (`+0.312, 67.2%/26.6%`). Short-calibration `GPTQ` masks massive retrieval failures behind near-zero in-sample `ΔNLL` across all 6/6 lineages (worst: `granite-4.0-h-tiny`, `-0.0044` yet `K16=8.6%`).
2. **Zero-Calibration `Crest12`/`Kurt12` Sweeps 9/10 INT2 Models (`C15-3 / C15-4`):** Without any calibration data or Hessian, protecting `12.5%` heavy-tail `out_proj` heads lifts `RWKV7-13.3B` `K16` `7.8%→97.7%` / `R4K` `17.2%→92.2%` (`60×` lower `ΔNLL`), beats 10/10 random seeds on `RWKV7-7.2B`, `Falcon-H1-7B`, and `Codestral-7B`, and ties/beats BF16 `MMLU`/`ARC-C` on **4/4 lineages** (`Qwen4` `79.2/95.0%`, `Falcon-H1` `76.7/90.0%` + `GSM8K 81.3%`, `Codestral` `45.8/51.3%` + `GSM8K 31.3%` vs `AWQ 9.4% / GPTQ 6.3%`, `RWKV7-7.2B` `64.2/73.8%`, with **`Slow12` leading `RWKV7 GSM8K` at `43.8%`**). Only **`Qwen4-35B-A3B`** favors decay clock **`Fast12`** (`+0.119`, beating 10/10 random seeds `+0.214±0.035`).
3. **10-Seed Exact Tests, 32K MK-NIAH & Spontaneous Bipolar LoRA YaRN (`C15-5 / C15-6`):** `Falcon-H1-7B` (`86.9% vs 17.0%`) and `RWKV7-13.3B` (`31.9% vs 15.9%`) both reach exact `p=0.001953` on 10-seed R4K; at **32K tokens**, `Falcon-H1` retains `RankPres=57.5%` vs `Wall=9.2%` while `Qwen4` retains `U2x/U4x=87.5%` vs `RankPres=8.3%`. On `RWKV7-7.2B`, 9.6-min co-adapted LoRA + `w_lora` biases lifts `R4K/R8K/R16K` to **`100/100/100%`** and spontaneously discovers a zero-mean bipolar frequency-split YaRN (`Q1 0.956× → Q4 1.044×`).
4. **Full-Network Scope (`C15-2`) & Granularity Audit (`C14`):** Coarse `per_head_sym` 4-bit collapse disappears under industry `g128_asym` at 4-bit (and 3-bit `Falcon-H1`); `out_proj` explains `60%` (`b=3`) and `77%` (`b=2`) of full-network `Codestral` error, and `Fast12` (`1.77%` of dense params) eliminates `100%` of `out_proj` loss in `Qwen4` `b=4`.
5. **Retained Foundations:** 10/10 parallel-vs-sequential hybrid causal patching dichotomy, deep `<2t` smearing falsified on 15/16 models, `A5` training-free YaRN negative boundary, and **30/30 converged 4-chain Folded-NCP Bayesian HMC fits** (`Split-Rhat <= 1.0084`, `Bulk-ESS >= 486.2`).

## Reproducibility Checksums (`SHA-256`)
- `c10_frozen_stimuli.json`: `0086c7027fcca7a58b9562adb924bf5aebed12753288d3829c28c5331a5a6602`
- `c11_preregistered_protocol.json`: `d3a547d8b7cc0e7f24f8c617d0309e496a124e3c979546da91505923a94e7cf8`
- `c12_preregistered_protocol.json`: `27f14e3d4ec7093e5b3a368d3effee3e555bd24e385b9b60e9d7df9d9e8d7826`
- `c12_ruler_stimuli.json`: `f2fcb2b98a77683df5924883b582904aa5d238fa7a0092cdd750f9a297845b89`
- `c13_preregistered_protocol.json`: `e667a011deea855b53186aea79faa5cccc56cf2c10c7e850931bd3a7bd0035fb`
- `c13_long_ruler_stimuli.json`: `99f387eaf7cbfecd347e778b3ed42d45bc208e8026bdc4e8aa98bb6a8ecaa90b`
- `c14_preregistered_protocol.json`: `20ed2f854d947210a5982ce7ff1ba6b1ef8216d4dd6e5558480a7dc14e25ed21`
- `c14_general_benchmarks.json`: `4d90744aebec0e968f2bdca3e874e2b17f723633bcb028dd8222db2fb35b6091`
- `c15_preregistered_protocol.json`: `8fd0fe935977076d9cb52f05a25c78fe47d6d11fe7793f198533c7fa44f8b008`

## Citation

```bibtex
@misc{wu2026dontscrambleclocks,
  title={Don't Scramble the Clocks: Lineage-Specific Timescale Routing and Critical-Head Quantization in State-Space and Hybrid LLMs},
  author={Wu, Qingyuan},
  year={2026},
  note={Independent Researcher Preprint (v5.0)}
}
```
