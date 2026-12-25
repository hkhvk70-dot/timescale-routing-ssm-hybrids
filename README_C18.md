# Campaign 18 (`v8.0`): Surgical 2-Bit Fast-Weight Unlearning, Key-Value Decoupled Cross-Species Memory Relays, and Fused Blackwell `uint8` Triton Kernels

**Author:** Qingyuan Wu (Independent Researcher)  
**Hardware Scope:** Single consumer laptop GPU (`NVIDIA GeForce RTX 5070 Ti Laptop GPU`, 12 GB GDDR7, Blackwell `sm_120`, enforced `0.65` per-process VRAM cap, `$0.00` cloud spend).  
**Manuscript PDF:** `Qingyuan_Wu_2026_Surgical_FastWeight_Unlearning_and_Triton_INT2_v8.pdf`

---

## What `v8.0` Solves Beyond `v7.0`

1. **Stage 1 (`exp18_1_surgical_fastweight_unlearning.py`) — Zero-Collateral 2-Bit Coupon Unlearning (`cos = 0.9743` Correlated Siblings)**:
   - Coupled Delta erasure (`Hu et al., Dec 2026`) wipes out untouched sibling coupons (`0.0%` active recall); naive slot drop suffers `100.0%` sibling ghost false-firing (`0.0%` abstention); naive 2-bit `uint8` PTQ breaks the destructive-interference null (`0.0%` abstention).
   - **Biorthogonal Tombstone Projection + 120-Step (`379 ms`) Null-Space STE** inside a **`1.148 MB` `torch.uint8` 2-bit fast-weight matrix** achieves **`100.0%` (32/32) 152K active recall + `100.0%` (32/32) redeemed clean abstention ($p = 4.66 \times 10^{-10}$) + `96.88%` adversarial paraphrase abstention**, holding `100%/100%` across 100 sequential issue/redeem churn cycles with **`0.00` frozen `Qwen2.5-1.5B` perplexity/MMLU drift** and **`16.56x` faster TTFT** (`526.8 ms -> 31.8 ms`) vs. a 32-coupon text lorebook (`2,440` tokens).

2. **Stage 2 (`exp18_2_chinese_multitoken_15b_butler.py`) — Multi-Token Chinese (3–7 Tokens) & `1.5B` Continuous Session Rescue**:
   - **Zero-Data Chinese Vocabulary Covariance Whitening** cuts off-diagonal Chinese slot collision `0.8850 -> 0.1604` (`5.5x` more orthogonal).
   - Combined with RoPE subkey step indexing and turn-latched residual-norm-matched gating in a `1.15 MB` `uint8` 2-bit projection, achieves **`100.0%` (24/24) evicted multi-token Chinese exact match** (`0.0%` stale overwrite intrusion, beating Full-KV's `87.5%`), **`79.17% == 79.17%` ($p = 1.0$) local zero-interference parity**, and **`5/5` (`100%`) continuous `[Voice]+[Mobile]` `1.5B` session recall**.

3. **Stages 3 & 3B (`exp18_3_tri_model_bidirectional_relay.py`, `exp18_3b_key_aligned_cross_species_overwrite.py`) — Solving Protocol B1 (`0% -> 89.6%`) & The Squared-Cosine Cross-Species Erasure Law**:
   - Uncovers BPE whitespace key-lag mismatch (`' ='` vs `' '` + `'='`) and lifts `Falcon-H1-0.5B -> Frozen Qwen 2-Bit Hippocampus` (Protocol B1) from `0.0% -> 89.58%` open-vocab / **`100.0%` candidate accuracy** ($p = 2.27 \times 10^{-13}$, `0.0` Hippocampus weight drift).
   - Proves why cross-family static embeddings ($\cos \le 0.41 \implies \cos^2 \le 0.19$) cap Mamba2-on-Transformer overwrites at `2.1%–4.2%`, and shatters this barrier via **Zero-Parameter `blake2b` UTF-8 JL Surface Keys + 1024-Anchor Semantic Values** ($\cos = 0.965, \cos^2 = 0.931$), lifting 3-model (`Qwen-0.5B -> Falcon-H1-0.5B -> Qwen-1.5B`) cross-species overwrite recall from **`2.1% -> 79.17%` ($p = 1.46 \times 10^{-11}$)** while preserving **`100.0%` Hop-1** and **`89.6%` Hop-2** recall.

4. **Stage 4 (`triton_int2_kernel.py`, `exp18_4_triton_cuda_int2_speedup.py`) — Single-Launch Blackwell `@triton.jit` Fused `uint8` Kernel & 48-Block `Qwen2.5-14B` SwiGLU Wall**:
   - Eliminates **`100.0%` of transient forward VRAM spikes** (`449.6 MB -> 0.000 MB`), beats `v7.0` PyTorch unpack by **`21.4x–22.2x`**, outperforms native NVIDIA `cuBLAS` BF16 CUDA Graphs by **`1.29x–2.04x`** on `Qwen14B` shapes (`0.191 ms`, `742.6 GB/s` effective BF16-equiv bandwidth), accelerates coherent Chinese `Qwen2.5-1.5B` generation by **`1.70x`** (`21.1 -> 35.8 tok/s`, `0.999905` teacher-forced logit cosine), and stacks **`64` full 3-matrix `Qwen2.5-14B` SwiGLU blocks** (`3.56x` over BF16's OOM at 18 blocks), executing the full **48-block (`144`-matrix, `19.0 GB` BF16 equiv) 14B SwiGLU stack** in `5,630 MB` VRAM at **`28.29 ms` (`35.35 tok/s`)**.

5. **Stage 5 (`exp18_5_anti_sycophancy_persona_hippocampus.py`) & Live Console (`hifi_dual_brain_server.py`)**:
   - **Memory-Null Orthogonal Steering + Dynamic CAST** (`<v_perp, U_mem> = 1.59e-6`) avoids the `146.9%` window-tax crash of pinned persona prompts (`79.2% -> 0.0%` local working memory), preserving **`79.2%` local working memory + `100.0%` 2-bit Chinese recall + `100.0%` fluent non-sycophancy (`56.2%` grounded pushback)**.
   - Includes `hifi_dual_brain_server.py`, a zero-cloud local retro-futuristic dual-brain + `0.24 ms` live coupon tombstone console.
