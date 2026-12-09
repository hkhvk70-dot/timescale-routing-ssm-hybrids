# Lineage-Specific Timescale Routing in State-Space and Hybrid Language Models

**Author:** Qingyuan Wu (Independent Researcher, `hkhvk70@gmail.com`)

**Full Preprint PDF (13 pages, 3 figures, 9 tables):** [`Qingyuan_Wu_2026_Lineage_Specific_Timescale_Routing.pdf`](Qingyuan_Wu_2026_Lineage_Specific_Timescale_Routing.pdf)  
**Complete LaTeX + `.bbl` Source Bundle:** [`arxiv_submission_with_bbl.zip`](arxiv_submission_with_bbl.zip)

---

## Abstract

Modern sub-quadratic language models—including selective state-space models (Mamba-1/2), delta-rule linear recurrent networks (RWKV-7), and SSM–Attention hybrids (Falcon-H1, Zamba2, Bamba/Granite)—equip each recurrent layer with a multi-timescale bank of per-head decay rates. Across **16 open-weight checkpoints** spanning five architectural lineages (`1.2B–34B` parameters), including a **5-checkpoint held-out validation cohort** untouched during exploration and a **3-checkpoint full IEEE-754 `float32` readmission cohort**, we perform pure multiplicative log-ratio timescale interventions validated by exact `m=1.0` active identity, `N=50` chunked-vs-step state-carry gates, and `N=50` real-$\Delta t$ `float32` ODE parity (`min cos >= 0.99995` across all 16/16 models).

### Key Findings
1. **Within-Support Rank Order Is the Causal Invariant in Falcon-H1 and RWKV-7:** Across all 5 held-out checkpoints, strictly monotone rank-preserving shifts within `[min alpha, max alpha]` (`Spearman rho = +1.000`) preserve up to **95.8%** on pure pretrained `Falcon-H1-7B-Base` (`+73.1 pp` over incoherent within-support reassignment; held-out Bayesian log-odds `-3.33`, 95% CrI `[-4.89, -1.17]`). Pure Mamba-1/2 and weight-shared Zamba2 are additionally sensitive to absolute layer-wise decay calibration even in zero-drift `float32`.
2. **Deep-Layer (`L >= 1`) Local Fast-Head (`<2-token`) Smearing Is Falsified:** Directly slowing `<2-token` heads in `L >= 1` by matched octave displacement leaves **14/15** competent checkpoints intact (`86.1%–99.7%`, including `99.4%` on `Falcon-H1-34B` and `99.7%` on `RWKV7-7.2B`).
3. **9/9 Hybrid Architectural Dichotomy & Pretraining Origin (Causal Activation Patching):** Patching clean Attention `K, V` into `Wall`-corrupted models rescues **5/5 parallel hybrids** (`Falcon-H1`: `34.1%–99.7%`, including `16.2% -> 87.7%` on pure pretrained `Falcon-H1-7B-Base`), but **0/4 sequential interleaved hybrids** (`Zamba2-2.7B/7B`, `Bamba-9B-v2`, `Granite-4.0-h-tiny`: `5.6%–7.3%`), which instead recover up to **98.4%** when patching clean SSM states during filler and query tokens.
4. **Exact Bidirectional `|Δ|`-Matched Attribution & Converged Hierarchical Bayesian HMC:** Zero-error (`0.0000 oct`) bidirectional displacement matching across all 11 primary checkpoints and 26/26 converged 4-chain folded non-centered nested-seed HMC fits (`Split-Rhat <= 1.0084`, `Bulk-ESS >= 503.9`).

## Citation

```bibtex
@misc{wu2026timescalerouting,
  title={Lineage-Specific Timescale Routing in State-Space and Hybrid Language Models: Within-Support Rank Order, Deep Fast-Head Invariance, and Parallel-vs-Sequential Causal Activation Patching},
  author={Wu, Qingyuan},
  year={2026},
  note={Independent Researcher Preprint}
}
```
