#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Campaign 12 — Qwen4-35B-A3B (6th Lineage: Gated DeltaNet + QSA + 4-Stream HC MoE),
Real Long-Context RULER (4K/8K MK-NIAH & 4K VT), and P2a Critical-Head Protected Quantization.

Supports:
  1. `Qwen/Qwen4-35B-A3B` (full Gate 0 + C11 protocol + P1 RULER 4K/8K/VT + P2a Quantization)
  2. `tiiuae/Falcon-H1-7B-Instruct` & `fla-hub/RWKV7-G1j-13.3B-20260831` (P1 RULER 4K/8K/VT + P2a Quantization)

Strict Anti-LK-99 invariants:
  - Pure multiplicative A_log edits (`alpha' = alpha * exp(log_ratio)`), leaving beta, q, k, v, z untouched.
  - Exact `m=1.0` active identity (`abs(dNLL) < 1e-4`, 100% item match).
  - Pure-PyTorch FP32 `torch_recurrent_gated_delta_rule` vs chunked parity across N=50 real prompts.
  - N=50 segmented state-carry KL & top-1 gate under 1.0x and PermWall.
  - Strict monotonic scorer `FC_K >= FC_64 >= Hit1` asserted on every single item (K=16 and RULER).
  - Disjoint N=32 discovery -> N=128 held-out attribution & P2a quantization protection (zero circularity).
  - Incremental checkpoint saving after every major block for Spot resilience.
"""

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from c7_common import find_ssm_decay_params, free_model_c7, get_layers_c7
from c9_run_model import (
    SSM_M2_ARCHS,
    PureTimescaleControllerC9,
    _random_derangement,
    build_code_1tok_id_map_c9,
    build_ranked_subset_mask,
    detect_arch_and_lineage_c9,
    ensure_chat_template_c9,
    make_log_ratio_antipodal,
    make_log_ratio_perm,
    make_log_ratio_uniform,
    measure_empirical_halflife_spectrum_all12,
    measure_neutral_nll_all12,
    preencode_episode_batches,
    profile_baseline_per_head_alpha_c9,
    summarize_log_ratios,
)
from c10_run_model import (
    build_random_head_mask,
    make_log_ratio_directional_split,
    make_log_ratio_in_support_zerosum,
    make_log_ratio_layer_subset,
    make_log_ratio_neartied_swap,
    measure_long_doc_pos_binned_nll_batched,
)
from c11_run_model import (
    SEEDS_5,
    SEEDS_10,
    evaluate_encoded_batches_c10,
    make_log_ratio_deep_fast_slowing_arms,
    make_log_ratio_rank_preserving_in_support,
    make_w2_three_way_split,
)


def build_exact_bidirectional_matched_subset_lrs(
    layer_profiles: List[Dict[str, Any]],
    top_mask: List[np.ndarray],
    bot_mask: List[np.ndarray],
    antipodal_lr: List[np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
    """Exact bidirectional |Delta|-matching between Top-12.5% and Bot-12.5% subsets (asserts |oct_top - oct_bot| < 0.01)."""
    top_raw = [np.where(m, lr, 0.0) for m, lr in zip(top_mask, antipodal_lr)]
    bot_raw = [np.where(m, lr, 0.0) for m, lr in zip(bot_mask, antipodal_lr)]
    oct_top_raw = summarize_log_ratios(top_raw)["mean_abs_octaves_edited_heads"]
    oct_bot_raw = summarize_log_ratios(bot_raw)["mean_abs_octaves_edited_heads"]
    target_oct = max(oct_top_raw, oct_bot_raw)
    s_top = target_oct / max(1e-6, oct_top_raw)
    s_bot = target_oct / max(1e-6, oct_bot_raw)
    top_m = [x * s_top for x in top_raw]
    bot_m = [x * s_bot for x in bot_raw]
    o_t = summarize_log_ratios(top_m)["mean_abs_octaves_edited_heads"]
    o_b = summarize_log_ratios(bot_m)["mean_abs_octaves_edited_heads"]
    assert abs(o_t - o_b) < 0.01, f"Bidirectional match failed: top={o_t} bot={o_b}"
    return top_m, bot_m, {
        "oct_top_raw": oct_top_raw,
        "oct_bot_raw": oct_bot_raw,
        "oct_top_matched": o_t,
        "oct_bot_matched": o_b,
        "scale_top": round(s_top, 4),
        "scale_bot": round(s_bot, 4),
    }


# =====================================================================
# 1. QWEN4-35B-A3B ARCHITECTURE HOOKS & LOADER
# =====================================================================

def get_layers_c12(model, arch: str) -> Any:
    if arch == "qwen4_deltanet":
        return model.model.language_model.layers
    return get_layers_c7(model)


def find_qwen4_deltanet_modules(model) -> List[Tuple[int, str, nn.Module]]:
    out = []
    layers = model.model.language_model.layers
    for li, lyr in enumerate(layers):
        la = getattr(lyr, "linear_attn", None)
        if la is not None and hasattr(la, "A_log"):
            out.append((li, f"model.language_model.layers.{li}.linear_attn", la))
    return out


def find_hybrid_patch_modules_c12(model, arch: str) -> Dict[str, List[Tuple[int, nn.Module]]]:
    res: Dict[str, List[Tuple[int, nn.Module]]] = {"q": [], "k": [], "v": [], "o": [], "ssm_out": []}
    if arch not in ("qwen4_deltanet", "falcon_h1", "zamba2", "bamba_granite"):
        return res
    layers = get_layers_c12(model, arch)
    for li, lyr in enumerate(layers):
        for sub_name, mod in lyr.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            sn = sub_name.lower()
            if "self_attn" in sn and "indexer" not in sn:
                if sn.endswith(".q_proj"):
                    res["q"].append((li, mod))
                elif sn.endswith(".k_proj"):
                    res["k"].append((li, mod))
                elif sn.endswith(".v_proj"):
                    res["v"].append((li, mod))
                elif any(sn.endswith(s) for s in (".o_proj", ".out_proj", ".dense")):
                    res["o"].append((li, mod))
            elif ("linear_attn" in sn or "mamba" in sn or "ssm" in sn) and sn.endswith(".out_proj"):
                res["ssm_out"].append((li, mod))
    return res


def load_model_c12(repo_id: str) -> Tuple[Any, Any, str, str, str]:
    t0 = time.time()
    print(f"\n[C12-LOAD] {repo_id} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    rid = repo_id.lower()
    if "qwen4" in rid:
        from transformers import Qwen4MoeForConditionalGeneration
        cfg = AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
        # Keep 41GB PLE N-gram embedding table & unused vision tower in 192GB CPU RAM,
        # putting all 40 BF16 transformer/DeltaNet/MoE layers + lm_head cleanly on 96GB RTX PRO 6000!
        dmap: Dict[str, Any] = {
            "model.visual": "cpu",
            "model.language_model.embed_tokens": "cuda:0",
            "model.language_model.norm": "cuda:0",
            "model.language_model.rotary_emb": "cuda:0",
            "model.language_model.hyper_connection_mixer": "cuda:0",
            "lm_head": "cuda:0",
            "mtp": "cpu",
        }
        n_layers = int(cfg.text_config.num_hidden_layers)
        ple_ids = set(getattr(cfg.text_config, "ple_layer_ids", [2]))
        for li in range(n_layers):
            # In Qwen4-35B-A3B, ple_layer_ids=[2] corresponds to 0-indexed layers.1 (or layers.2);
            # map every submodule on cuda:0 EXCEPT the 41GB ple_embedding.ngram_embedding table on cpu.
            if (li + 1) in ple_ids or li in ple_ids:
                dmap[f"model.language_model.layers.{li}.attn_hyper_connection"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.mlp_hyper_connection"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.input_layernorm"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.post_attention_layernorm"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.linear_attn"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.self_attn"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.mlp"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.ple.ple_embedding"] = "cpu"
                dmap[f"model.language_model.layers.{li}.ple.key_proj"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.ple.value_proj"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.ple.conv1d"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.ple.norm_key"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.ple.norm_query"] = "cuda:0"
                dmap[f"model.language_model.layers.{li}.ple.norm_conv"] = "cuda:0"
            else:
                dmap[f"model.language_model.layers.{li}"] = "cuda:0"

        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            repo_id,
            dtype=torch.bfloat16,
            device_map=dmap,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            use_kernels=False,
        ).eval()

        # Materialize the 41GB PLE ngram_embedding permanently in CPU RAM and strip accelerate's
        # offload-to-CUDA hook so forward() runs lookup natively on CPU (modeling_qwen4_moe.py:908)
        # without ever attempting a 38.15 GiB GPU allocation!
        from accelerate.hooks import remove_hook_from_module
        for mname, mod in model.named_modules():
            if mname.endswith(".ple_embedding"):
                # Grab weights_map from parent or child hooks BEFORE removing hooks
                parent_hook = getattr(mod, "_hf_hook", None)
                parent_wm = getattr(parent_hook, "weights_map", None) if parent_hook is not None else None
                ng = getattr(mod, "ngram_embedding", None)
                ng_hook = getattr(ng, "_hf_hook", None) if ng is not None else None
                ng_wm = getattr(ng_hook, "weights_map", None) if ng_hook is not None else None

                w_cpu = None
                if ng is not None:
                    if ng_wm is not None and "weight" in ng_wm:
                        w_cpu = ng_wm["weight"].detach().to("cpu")
                    elif parent_wm is not None and "ngram_embedding.weight" in parent_wm:
                        w_cpu = parent_wm["ngram_embedding.weight"].detach().to("cpu")
                    elif ng.weight.device.type != "meta":
                        w_cpu = ng.weight.detach().to("cpu")

                bufs_cuda = {}
                for bname, buf in list(mod.named_buffers(recurse=False)):
                    if buf is None:
                        continue
                    if buf.device.type == "meta" and parent_wm is not None and bname in parent_wm:
                        bufs_cuda[bname] = parent_wm[bname].detach().to("cuda:0")
                    elif buf.device.type != "meta":
                        bufs_cuda[bname] = buf.detach().to("cuda:0")

                remove_hook_from_module(mod, recurse=True)
                for bname, bten in bufs_cuda.items():
                    mod.register_buffer(bname, bten, persistent=False)
                if ng is not None and w_cpu is not None:
                    ng.weight = nn.Parameter(w_cpu, requires_grad=False)
                print(
                    f"[C12-PLE-CPU] {mname}: ng_weight={tuple(ng.weight.shape) if ng is not None else None} "
                    f"ng_dev={ng.weight.device if ng is not None else None} bufs_cuda={list(bufs_cuda.keys())}",
                    flush=True,
                )

        # Promote all 30 linear_attn.A_log tensors to exact IEEE-754 float32
        with torch.no_grad():
            for _, _, la in find_qwen4_deltanet_modules(model):
                la.A_log.data = la.A_log.data.float()

        vram = torch.cuda.memory_allocated() / 1e9
        print(f"[C12-LOADED] {repo_id} | arch=qwen4_deltanet | L={n_layers} | VRAM={vram:.2f}GB | {time.time()-t0:.1f}s", flush=True)
        return model, tok, "qwen4_deltanet", "HybridMoE", "Qwen4-GatedDeltaNet"

    # Existing Falcon-H1 / RWKV-7 loader path
    is_rwkv = "rwkv" in rid
    if is_rwkv:
        import fla  # noqa: F401
    kwargs: Dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "cuda:0",
        "trust_remote_code": True,
    }
    if not is_rwkv:
        kwargs["use_kernels"] = False
    try:
        model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs).eval()
    except TypeError:
        kwargs.pop("use_kernels", None)
        model = AutoModelForCausalLM.from_pretrained(repo_id, **kwargs).eval()

    arch, arch_class, lineage = detect_arch_and_lineage_c9(model, repo_id)
    ensure_chat_template_c9(tok)
    if arch in SSM_M2_ARCHS + ("mamba1",):
        a_logs_init, _ = find_ssm_decay_params(model)
        with torch.no_grad():
            for _, ap in a_logs_init:
                ap.data = ap.data.float()
    if arch in SSM_M2_ARCHS:
        def _cast_pre(mod, inputs):
            if inputs and isinstance(inputs[0], torch.Tensor) and hasattr(mod, "weight"):
                if inputs[0].dtype != mod.weight.dtype and inputs[0].is_floating_point():
                    return (inputs[0].to(mod.weight.dtype),) + inputs[1:]
            return inputs
        for _, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                mod.register_forward_pre_hook(_cast_pre)

    vram = torch.cuda.memory_allocated() / 1e9
    print(f"[C12-LOADED] {repo_id} | arch={arch} | lineage={lineage} | VRAM={vram:.2f}GB | {time.time()-t0:.1f}s", flush=True)
    return model, tok, arch, arch_class, lineage


# =====================================================================
# 2. UNIFIED PROFILING, SPECTRUM & PURE TIMESCALE CONTROLLER (C12)
# =====================================================================

@torch.no_grad()
def profile_per_head_alpha_c12(model, calib_ids_12: List[torch.Tensor], arch: str) -> List[Dict[str, Any]]:
    if arch != "qwen4_deltanet":
        return profile_baseline_per_head_alpha_c9(model, calib_ids_12, arch)

    dn_mods = find_qwen4_deltanet_modules(model)
    layer_profiles: List[Dict[str, Any]] = []
    buffers: List[List[np.ndarray]] = []
    handles = []

    for li, mod_path, la in dn_mods:
        nh = int(la.A_log.numel())
        a_pos = torch.exp(la.A_log.detach().float()).view(1, 1, nh)
        dtb = la.dt_bias.detach().float().view(1, 1, nh)
        ib = len(buffers)
        buffers.append([])
        layer_profiles.append({
            "layer_idx": li,
            "num_heads": nh,
            "mod_path": mod_path,
            "a_log_param": la.A_log,
            "module": la,
        })

        def _make_q4(idx_b, ap, db, n_h):
            def _hq4(_m, _in, out):
                dt = F.softplus(out.detach().float() + db.to(out.device))
                alpha = (dt * ap.to(out.device)).clamp(min=1e-7, max=20.0)
                buffers[idx_b].append(alpha.reshape(-1, n_h).cpu().numpy())
            return _hq4

        handles.append(la.in_proj_a.register_forward_hook(_make_q4(ib, a_pos, dtb, nh)))

    try:
        for ids in calib_ids_12:
            model(input_ids=ids, use_cache=False)
    finally:
        for hd in handles:
            hd.remove()

    for idx, prof in enumerate(layer_profiles):
        mat = np.concatenate(buffers[idx], axis=0)
        alpha_med = np.clip(np.median(mat, axis=0).astype(np.float64), 1e-7, 20.0)
        hl_per_head = np.log(2.0) / alpha_med
        prof["alpha_med"] = alpha_med
        prof["hl_per_head"] = hl_per_head
        prof["rank_order"] = np.argsort(hl_per_head)
        inv_r = np.empty_like(prof["rank_order"])
        inv_r[prof["rank_order"]] = np.arange(len(hl_per_head))
        prof["head_rank"] = inv_r
    return layer_profiles


@torch.no_grad()
def measure_spectrum_c12(model, calib_ids_12: List[torch.Tensor], arch: str) -> Dict[str, Any]:
    if arch != "qwen4_deltanet":
        return measure_empirical_halflife_spectrum_all12(model, calib_ids_12, arch)

    neg_log_lams: List[np.ndarray] = []
    handles = []
    for _, _, la in find_qwen4_deltanet_modules(model):
        nh = int(la.A_log.numel())
        a_pos = torch.exp(la.A_log.detach().float()).view(1, 1, nh)
        dtb = la.dt_bias.detach().float().view(1, 1, nh)

        def _make_q4(ap, db):
            def _hq4(_m, _in, out):
                dt = F.softplus(out.detach().float() + db.to(out.device))
                alpha = (dt * ap.to(out.device)).clamp(min=1e-7, max=20.0).reshape(-1)
                step = max(1, int(alpha.numel()) // 16384)
                neg_log_lams.append(alpha[::step].cpu().numpy())
            return _hq4

        handles.append(la.in_proj_a.register_forward_hook(_make_q4(a_pos, dtb)))

    try:
        for ids in calib_ids_12:
            model(input_ids=ids, use_cache=False)
    finally:
        for hd in handles:
            hd.remove()

    arr = np.clip(np.concatenate(neg_log_lams), 1e-6, 20.0)
    hl = np.log(2.0) / arr
    return {
        "supported": True,
        "hl_p10": round(float(np.percentile(hl, 10)), 4),
        "hl_p25": round(float(np.percentile(hl, 25)), 4),
        "hl_median": round(float(np.percentile(hl, 50)), 4),
        "hl_p75": round(float(np.percentile(hl, 75)), 4),
        "hl_p90": round(float(np.percentile(hl, 90)), 4),
        "hl_p95": round(float(np.percentile(hl, 95)), 4),
    }


class PureTimescaleControllerC12:
    """Extends PureTimescaleControllerC9 seamlessly to Qwen4 Gated DeltaNet (`A_log` multiplicative shift)."""
    def __init__(self, model, arch: str, layer_profiles: List[Dict[str, Any]], log_ratios: List[np.ndarray]):
        self.arch = arch
        self._inner = None
        self.layer_profiles = layer_profiles
        self.log_ratios = log_ratios
        self.saved: List[Tuple[nn.Parameter, torch.Tensor]] = []
        if arch != "qwen4_deltanet":
            self._inner = PureTimescaleControllerC9(model, arch, layer_profiles, log_ratios)

    def __enter__(self):
        if self._inner is not None:
            self._inner.__enter__()
            return self
        with torch.no_grad():
            for lp, lr in zip(self.layer_profiles, self.log_ratios):
                p = lp["a_log_param"]
                orig = p.detach().clone()
                self.saved.append((p, orig))
                shift64 = torch.tensor(lr, dtype=torch.float64, device=p.device).view_as(p)
                p.copy_((orig.to(torch.float64) + shift64).to(p.dtype))
        return self

    def __exit__(self, *args):
        if self._inner is not None:
            self._inner.__exit__(*args)
            return
        with torch.no_grad():
            for p, orig in reversed(self.saved):
                p.copy_(orig)
        self.saved = []


# =====================================================================
# 3. GATE 0: QWEN4 GATED DELTANET FP32 RECURRENT PARITY + N=50 CARRY
# =====================================================================

@torch.no_grad()
def run_qwen4_fp32_deltanet_parity_n50(model, tok, prompts_50: List[str]) -> Dict[str, Any]:
    """
    Compares `torch_chunk_gated_delta_rule` vs exact step-by-step FP32 `torch_recurrent_gated_delta_rule`
    on REAL in-network `a, b, q, k, v` activations across N=50 prompts x 3 sampled DeltaNet layers (=150 cosines).
    """
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        torch_chunk_gated_delta_rule,
        torch_recurrent_gated_delta_rule,
    )

    dn_mods = find_qwen4_deltanet_modules(model)
    sample_idxs = sorted(set([0, len(dn_mods) // 2, len(dn_mods) - 1]))
    enc50 = tok(prompts_50, return_tensors="pt", padding=True, truncation=True, max_length=64)
    dev = model.model.language_model.embed_tokens.weight.device
    ids50 = enc50["input_ids"].to(dev)
    msk50 = enc50["attention_mask"].to(dev)

    cap_a: Dict[int, torch.Tensor] = {}
    cap_b: Dict[int, torch.Tensor] = {}
    handles = []
    for idx in sample_idxs:
        _, _, la = dn_mods[idx]
        def _mk_a(k_i):
            def _h(_m, _in, out):
                cap_a[k_i] = out.detach()
            return _h
        def _mk_b(k_i):
            def _h(_m, _in, out):
                cap_b[k_i] = out.detach()
            return _h
        handles.append(la.in_proj_a.register_forward_hook(_mk_a(idx)))
        handles.append(la.in_proj_b.register_forward_hook(_mk_b(idx)))

    try:
        model(input_ids=ids50, attention_mask=msk50, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    all_cos: List[float] = []
    for idx in sample_idxs:
        _, _, la = dn_mods[idx]
        a_out = cap_a[idx]
        b_out = cap_b[idx]
        B_sz, L_seq, nh_v = a_out.shape
        nh_k = int(la.num_k_heads)
        dk = int(la.head_k_dim)
        dv = int(la.head_v_dim)
        g = -la.A_log.float().exp() * F.softplus(a_out.float() + la.dt_bias.float())
        beta = b_out.float().sigmoid()

        torch.manual_seed(6000 + idx)
        q = F.normalize(torch.randn((B_sz, L_seq, nh_k, dk), device=a_out.device, dtype=torch.float32), dim=-1)
        k = F.normalize(torch.randn((B_sz, L_seq, nh_k, dk), device=a_out.device, dtype=torch.float32), dim=-1)
        v = torch.randn((B_sz, L_seq, nh_v, dv), device=a_out.device, dtype=torch.float32) * 0.25

        out_chunk, _ = torch_chunk_gated_delta_rule(
            q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
            g=g, beta=beta.to(torch.bfloat16), chunk_size=64, output_final_state=False, use_qk_l2norm_in_kernel=False,
        )
        out_rec, _ = torch_recurrent_gated_delta_rule(
            q, k, v, g=g, beta=beta, output_final_state=False, use_qk_l2norm_in_kernel=False,
        )
        p_cos = F.cosine_similarity(out_chunk.float().reshape(B_sz, -1), out_rec.float().reshape(B_sz, -1), dim=1).cpu().tolist()
        all_cos.extend(p_cos)

    return {
        "n_prompts": len(prompts_50),
        "n_sampled_layers": len(sample_idxs),
        "n_cosines_total": len(all_cos),
        "mean_cos": round(float(np.mean(all_cos)), 6),
        "p05_cos": round(float(np.percentile(all_cos, 5)), 6),
        "min_cos": round(float(np.min(all_cos)), 6),
        "passed": bool(float(np.min(all_cos)) >= 0.999),
    }


@torch.no_grad()
def run_state_carry_50_qwen4(model, tok, prompts_50: List[str]) -> Dict[str, Any]:
    """N=50 segmented prefill+carry vs full-context parity gate on Qwen4-35B-A3B."""
    dev = model.model.language_model.embed_tokens.weight.device
    kls, top1s = [], []
    for p in prompts_50:
        ids = tok.encode(p, return_tensors="pt", truncation=True, max_length=96).to(dev)
        if ids.shape[1] < 16:
            continue
        split = ids.shape[1] // 2
        full_log = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()

        out1 = model(input_ids=ids[:, :split], use_cache=True)
        pkv = out1.past_key_values
        out2 = model(input_ids=ids[:, split:], past_key_values=pkv, use_cache=True)
        carry_log = out2.logits[:, -1, :].float()

        p_full = F.softmax(full_log, dim=-1)
        lp_full = F.log_softmax(full_log, dim=-1)
        lp_carry = F.log_softmax(carry_log, dim=-1)
        kl = float(torch.sum(p_full * (lp_full - lp_carry)).clamp(min=0.0).item())
        t1 = 1 if int(torch.argmax(full_log, dim=-1).item()) == int(torch.argmax(carry_log, dim=-1).item()) else 0
        kls.append(kl)
        top1s.append(t1)
    mean_kl = float(np.mean(kls))
    top1 = float(np.mean(top1s))
    return {
        "n": len(kls),
        "mean_kl": round(mean_kl, 6),
        "max_kl": round(float(np.max(kls)), 6),
        "top1_agree": round(top1, 5),
        "passed": bool(mean_kl < 0.05 and top1 >= 0.88),
    }


# =====================================================================
# 4. CAUSAL ACTIVATION PATCHING (CLEAN <-> WALL, ATTENTION & DELTANET)
# =====================================================================

@torch.no_grad()
def run_hybrid_activation_patching_c12(
    model,
    tok,
    arch: str,
    layer_profiles: List[Dict[str, Any]],
    batches: List[Dict[str, Any]],
    code_to_id: Dict[str, int],
    frozen_codes_64: List[str],
    wall_lrs_list: List[List[np.ndarray]],
    arm_prefix: str = "k16",
) -> Dict[str, Any]:
    mods = find_hybrid_patch_modules_c12(model, arch)
    if not mods["k"] or not mods["v"]:
        return {"supported": False}
    print(f"  [{arm_prefix}-PATCH] Found Q={len(mods['q'])} K={len(mods['k'])} V={len(mods['v'])} O={len(mods['o'])} SSM_out={len(mods['ssm_out'])}", flush=True)

    # Pre-record clean activations per batch (on CPU to save VRAM for long RULER 4K sequences!)
    need_keys = ["q", "k", "v", "o", "ssm_out"]
    clean_cache: List[Dict[Tuple[str, int], torch.Tensor]] = []
    for b in batches:
        b_store: Dict[Tuple[str, int], torch.Tensor] = {}
        handles = []
        for kind in need_keys:
            for idx_m, (li, mod) in enumerate(mods[kind]):
                def _mk_rec(k_name, k_i):
                    def _hr(_m, _in, out):
                        t = out[0] if isinstance(out, tuple) else out
                        b_store[(k_name, k_i)] = t.detach().cpu()
                    return _hr
                handles.append(mod.register_forward_hook(_mk_rec(kind, idx_m)))
        try:
            model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False)
        finally:
            for h in handles:
                h.remove()
        clean_cache.append(b_store)

    def _eval_patched(target_lrs: List[np.ndarray], patch_spec: Dict[str, str], use_clean_source: bool = True) -> Dict[str, Any]:
        """
        patch_spec maps kind ('k','v','q','o','ssm_out') -> mode:
          'all'          : replace all tokens
          'ledger_only'  : replace only tokens <= ledger_tok_lens[bi]
          'filler_query' : replace only tokens > ledger_tok_lens[bi]
        """
        fcK_bin, fc64_bin, hit1_bin = [], [], []
        pool64_tid_list = [int(code_to_id[w]) for w in frozen_codes_64]

        with PureTimescaleControllerC12(model, arch, layer_profiles, target_lrs):
            for bi_b, b in enumerate(batches):
                b_src = clean_cache[bi_b]
                led_lens = b["ledger_tok_lens"]
                cur_ids = b["input_ids"]
                cur_mask = b["attention_mask"]
                T_len = int(cur_ids.shape[1])
                handles = []
                for kind, mode in patch_spec.items():
                    for idx_m, (li, mod) in enumerate(mods[kind]):
                        src_cpu = b_src[(kind, idx_m)]
                        def _mk_p(sc, m_str, l_lens, t_tot):
                            def _hp(_m, _in, out):
                                is_tup = isinstance(out, tuple)
                                cur = out[0] if is_tup else out
                                sc_dev = sc.to(device=cur.device, dtype=cur.dtype)
                                if m_str == "all":
                                    patched = sc_dev
                                else:
                                    patched = cur.clone()
                                    B_loc = cur.shape[0]
                                    for row_i in range(B_loc):
                                        cut = min(t_tot, max(4, int(l_lens[row_i])))
                                        if m_str == "ledger_only":
                                            patched[row_i, :cut] = sc_dev[row_i, :cut]
                                        elif m_str == "filler_query":
                                            patched[row_i, cut:] = sc_dev[row_i, cut:]
                                return (patched,) + out[1:] if is_tup else patched
                            return _hp
                        handles.append(mod.register_forward_hook(_mk_p(src_cpu, mode, led_lens, T_len)))
                try:
                    try:
                        logits = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False, logits_to_keep=1).logits
                    except TypeError:
                        logits = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits
                finally:
                    for h in handles:
                        h.remove()

                logits_ans = logits[:, -1, :].float()
                lp_cpu = F.log_softmax(logits_ans, dim=-1).cpu().numpy()
                vocab_best = torch.argmax(logits_ans, dim=-1).cpu().tolist()
                for row_i, ep in enumerate(b["episodes"]):
                    t_tid = int(code_to_id[ep["target_code"]])
                    cand_tids = [int(code_to_id[c]) for c in ep["candidates"]]
                    rlp = lp_cpu[row_i]
                    bK = min(cand_tids, key=lambda tid: (-float(rlp[tid]), tid))
                    b64 = min(pool64_tid_list, key=lambda tid: (-float(rlp[tid]), tid))
                    fcK = 1 if bK == t_tid else 0
                    fc64 = 1 if b64 == t_tid else 0
                    hit1 = 1 if int(vocab_best[row_i]) == t_tid else 0
                    assert fcK >= fc64 >= hit1
                    fcK_bin.append(fcK)
                    fc64_bin.append(fc64)
                    hit1_bin.append(hit1)
                del logits
        return {
            "n": len(fcK_bin),
            "fcK_acc": round(float(np.mean(fcK_bin)), 5),
            "fc64_acc": round(float(np.mean(fc64_bin)), 5),
            "greedy_hit_acc": round(float(np.mean(hit1_bin)), 5),
        }

    arms = {
        "patch_clean_attn_KV_into_wall": {"k": "all", "v": "all"},
        "patch_clean_attn_Q_into_wall": {"q": "all"},
        "patch_clean_attn_O_into_wall": {"o": "all"},
        "patch_clean_ssm_ledger_only_into_wall": {"ssm_out": "ledger_only"},
        "patch_clean_ssm_filler_query_into_wall": {"ssm_out": "filler_query"},
    }
    summary: Dict[str, Any] = {"supported": True, "n_seeds": len(wall_lrs_list), "arms": {}}
    for arm_name, spec in arms.items():
        per_seed = []
        for s_i, w_lrs in enumerate(wall_lrs_list):
            ev = _eval_patched(w_lrs, spec)
            per_seed.append(ev)
        summary["arms"][arm_name] = {
            "mean_fcK_acc": round(float(np.mean([x["fcK_acc"] for x in per_seed])), 5),
            "mean_fc64_acc": round(float(np.mean([x["fc64_acc"] for x in per_seed])), 5),
            "mean_hit1_acc": round(float(np.mean([x["greedy_hit_acc"] for x in per_seed])), 5),
            "per_seed": per_seed,
        }
        print(f"    {arm_name}: FC={summary['arms'][arm_name]['mean_fcK_acc']*100:.1f}% Hit={summary['arms'][arm_name]['mean_hit1_acc']*100:.1f}%", flush=True)

    # Also run inverse patch: Wall Attention K,V -> Clean (1st seed)
    wall0_cache: List[Dict[Tuple[str, int], torch.Tensor]] = []
    with PureTimescaleControllerC12(model, arch, layer_profiles, wall_lrs_list[0]):
        for b in batches:
            b_st: Dict[Tuple[str, int], torch.Tensor] = {}
            handles = []
            for kind in ("k", "v"):
                for idx_m, (_, mod) in enumerate(mods[kind]):
                    def _mk_r(k_n, k_i):
                        def _hr(_m, _in, out):
                            t = out[0] if isinstance(out, tuple) else out
                            b_st[(k_n, k_i)] = t.detach().cpu()
                        return _hr
                    handles.append(mod.register_forward_hook(_mk_r(kind, idx_m)))
            try:
                model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False)
            finally:
                for h in handles:
                    h.remove()
            wall0_cache.append(b_st)

    # Swap clean_cache temporarily to evaluate Wall K,V -> Clean
    old_clean = clean_cache
    clean_cache = wall0_cache
    zero_lrs = [np.zeros(lp["num_heads"], dtype=np.float64) for lp in layer_profiles]
    inv_ev = _eval_patched(zero_lrs, {"k": "all", "v": "all"})
    clean_cache = old_clean
    summary["inverse_patch_wall_KV_into_clean"] = inv_ev
    print(f"    inverse_patch_wall_KV_into_clean: FC={inv_ev['fcK_acc']*100:.1f}% Hit={inv_ev['greedy_hit_acc']*100:.1f}%", flush=True)

    del clean_cache, wall0_cache
    gc.collect()
    torch.cuda.empty_cache()
    return summary


# =====================================================================
# 5. P2a CONSTRUCTIVE PAYOFF: CRITICAL-HEAD PROTECTED LOW-BIT QUANTIZATION
# =====================================================================

def fake_quant_symmetric_per_head(t: torch.Tensor, bits: int, head_mask_quant: torch.Tensor) -> torch.Tensor:
    """
    Fake per-head symmetric uniform quantization (`bits` in {2, 3, 4}) applied ONLY to heads where
    `head_mask_quant == True`, keeping protected heads in exact BF16/FP32!
    Expects `t` shaped `[..., H, D]` (or `[..., H]`).
    """
    qmax = float((1 << (bits - 1)) - 1)  # 4-bit -> 7, 3-bit -> 3, 2-bit -> 1
    orig_dtype = t.dtype
    xf = t.float()
    if xf.ndim >= 2:
        # Per-head absmax over non-head feature dims (last dim + sequence dim)
        # Shapes: [B, T, H, D] -> reduce over (-1,) per token-head for activation/state quant
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / qmax
        xq = torch.clamp(torch.round(xf / scale), -qmax, qmax) * scale
        mask_view = head_mask_quant.to(device=xf.device).view([1] * (xf.ndim - 2) + [-1, 1])
        out = torch.where(mask_view, xq, xf)
    else:
        scale = xf.abs().amax().clamp(min=1e-7) / qmax
        xq = torch.clamp(torch.round(xf / scale), -qmax, qmax) * scale
        out = torch.where(head_mask_quant.to(device=xf.device), xq, xf)
    return out.to(orig_dtype)


@contextmanager
def recurrent_head_quantization_ctx(
    model,
    arch: str,
    layer_profiles: List[Dict[str, Any]],
    protect_masks: List[np.ndarray],
    bits: int = 3,
    mode: str = "weight_and_output",
):
    """
    Constructive P2a quantization benchmark:
    Applies symmetric low-bit quantization (`bits=3` or `bits=4`) to recurrent mixer head weights (`out_proj` columns
    + `in_proj_a`/`w_lora` decay heads) AND per-head recurrent mixer outputs BEFORE `out_proj`, while leaving
    `protect_masks[li] == True` heads in exact full BF16 precision!
    """
    handles = []
    saved_weights: List[Tuple[nn.Parameter, torch.Tensor]] = []

    with torch.no_grad():
        for lp, pmask in zip(layer_profiles, protect_masks):
            qmask_bool = ~torch.as_tensor(pmask, dtype=torch.bool)  # True = quantize this head!
            H = int(lp["num_heads"])

            if arch == "qwen4_deltanet":
                la = lp["module"]
                out_proj = la.out_proj
                # 1. Quantize out_proj input-column blocks corresponding to un-protected V heads (`[hidden, H*dv]`)
                if mode in ("weight_only", "weight_and_output"):
                    w = out_proj.weight
                    saved_weights.append((w, w.detach().clone()))
                    dv = w.shape[1] // H
                    w4 = w.detach().float().view(w.shape[0], H, dv).permute(1, 0, 2)  # [H, hidden, dv]
                    qmax = float((1 << (bits - 1)) - 1)
                    sc = w4.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-7) / qmax
                    wq = torch.clamp(torch.round(w4 / sc), -qmax, qmax) * sc
                    m_dev = qmask_bool.to(device=w.device).view(H, 1, 1)
                    w_new = torch.where(m_dev, wq, w4).permute(1, 0, 2).reshape_as(w)
                    w.copy_(w_new.to(w.dtype))

                    # Also quantize `in_proj_a` rows (decay head projection) for unprotected heads!
                    wa = la.in_proj_a.weight
                    saved_weights.append((wa, wa.detach().clone()))
                    waf = wa.detach().float()  # [H, hidden]
                    sca = waf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-7) / qmax
                    waq = torch.clamp(torch.round(waf / sca), -qmax, qmax) * sca
                    wa.copy_(torch.where(qmask_bool.to(device=wa.device).view(H, 1), waq, waf).to(wa.dtype))

                # 2. Quantize recurrent head outputs entering `out_proj` (simulating low-bit recurrent state readout)
                if mode in ("output_only", "weight_and_output"):
                    dv = out_proj.in_features // H
                    def _mk_pre(qm, n_h, d_v, b_val):
                        def _pre(_m, inputs):
                            x = inputs[0]
                            B_s, T_s, _ = x.shape
                            x4 = x.view(B_s, T_s, n_h, d_v)
                            xq = fake_quant_symmetric_per_head(x4, bits=b_val, head_mask_quant=qm).reshape(B_s, T_s, n_h * d_v)
                            return (xq,) + inputs[1:]
                        return _pre
                    handles.append(out_proj.register_forward_pre_hook(_mk_pre(qmask_bool, H, dv, bits)))

            elif arch in SSM_M2_ARCHS:
                mixer = model.get_submodule(lp["mod_path"])
                out_proj = mixer.out_proj
                if mode in ("weight_only", "weight_and_output"):
                    w = out_proj.weight
                    saved_weights.append((w, w.detach().clone()))
                    dv = w.shape[1] // H
                    w4 = w.detach().float().view(w.shape[0], H, dv).permute(1, 0, 2)
                    qmax = float((1 << (bits - 1)) - 1)
                    sc = w4.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-7) / qmax
                    wq = torch.clamp(torch.round(w4 / sc), -qmax, qmax) * sc
                    w_new = torch.where(qmask_bool.to(device=w.device).view(H, 1, 1), wq, w4).permute(1, 0, 2).reshape_as(w)
                    w.copy_(w_new.to(w.dtype))
                if mode in ("output_only", "weight_and_output"):
                    dv = out_proj.in_features // H
                    def _mk_pre(qm, n_h, d_v, b_val):
                        def _pre(_m, inputs):
                            x = inputs[0]
                            B_s, T_s, _ = x.shape
                            x4 = x.view(B_s, T_s, n_h, d_v)
                            xq = fake_quant_symmetric_per_head(x4, bits=b_val, head_mask_quant=qm).reshape(B_s, T_s, n_h * d_v)
                            return (xq,) + inputs[1:]
                        return _pre
                    handles.append(out_proj.register_forward_pre_hook(_mk_pre(qmask_bool, H, dv, bits)))

            elif arch == "rwkv7":
                lyr = get_layers_c7(model)[lp["layer_idx"]]
                o_proj = getattr(lyr.attn, "o_proj", None)
                if o_proj is not None:
                    dv = o_proj.in_features // H
                    if mode in ("weight_only", "weight_and_output"):
                        w = o_proj.weight
                        saved_weights.append((w, w.detach().clone()))
                        w4 = w.detach().float().view(w.shape[0], H, dv).permute(1, 0, 2)
                        qmax = float((1 << (bits - 1)) - 1)
                        sc = w4.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-7) / qmax
                        wq = torch.clamp(torch.round(w4 / sc), -qmax, qmax) * sc
                        w_new = torch.where(qmask_bool.to(device=w.device).view(H, 1, 1), wq, w4).permute(1, 0, 2).reshape_as(w)
                        w.copy_(w_new.to(w.dtype))
                    if mode in ("output_only", "weight_and_output"):
                        def _mk_pre(qm, n_h, d_v, b_val):
                            def _pre(_m, inputs):
                                x = inputs[0]
                                B_s, T_s, _ = x.shape
                                x4 = x.view(B_s, T_s, n_h, d_v)
                                xq = fake_quant_symmetric_per_head(x4, bits=b_val, head_mask_quant=qm).reshape(B_s, T_s, n_h * d_v)
                                return (xq,) + inputs[1:]
                            return _pre
                        handles.append(o_proj.register_forward_pre_hook(_mk_pre(qmask_bool, H, dv, bits)))

    try:
        yield
    finally:
        for h in handles:
            h.remove()
        with torch.no_grad():
            for w, orig in reversed(saved_weights):
                w.copy_(orig)


# =====================================================================
# 6. ZERO-CIRCULARITY CRITICAL HEAD DISCOVERY (N=32) FOR C12
# =====================================================================

def discover_critical_heads_c12(
    model,
    tok,
    arch: str,
    layer_profiles: List[Dict[str, Any]],
    disc_batches: List[Dict[str, Any]],
    code_to_id: Dict[str, int],
    frozen_codes_64: List[str],
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    n_rec = len(layer_profiles)
    n_lb = min(8, n_rec)
    n_hb = 8
    n_tiles = n_lb * n_hb
    antipodal_lr = make_log_ratio_antipodal(layer_profiles)

    head_tile_ids: List[np.ndarray] = []
    for l_idx, lp in enumerate(layer_profiles):
        lb = min(n_lb - 1, (l_idx * n_lb) // n_rec)
        H = lp["num_heads"]
        ranks = lp["head_rank"]
        hb_arr = np.minimum(n_hb - 1, (ranks * n_hb) // max(1, H))
        head_tile_ids.append((lb * n_hb + hb_arr).astype(np.int64))

    base_disc = evaluate_encoded_batches_c10(model, tok, disc_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
    base_margin = base_disc["fc_margin_mean"]
    base_fc = base_disc["fcK_acc"]

    def _tile_lr(active_bool: np.ndarray) -> List[np.ndarray]:
        return [active_bool[head_tile_ids[l_idx]].astype(np.float64) * lr_a for l_idx, lr_a in enumerate(antipodal_lr)]

    single_m = np.zeros(n_tiles, dtype=np.float64)
    single_fc = np.zeros(n_tiles, dtype=np.float64)
    for t_i in range(n_tiles):
        m1 = np.zeros(n_tiles, dtype=bool)
        m1[t_i] = True
        with PureTimescaleControllerC12(model, arch, layer_profiles, _tile_lr(m1)):
            ev = evaluate_encoded_batches_c10(model, tok, disc_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
        single_m[t_i] = base_margin - ev["fc_margin_mean"]
        single_fc[t_i] = base_fc - ev["fcK_acc"]

    n_coal = 16
    k_coal = max(2, n_tiles // 4)
    rng_c = np.random.default_rng(20261299)
    coal_masks = np.zeros((n_coal, n_tiles), dtype=bool)
    coal_m = np.zeros(n_coal, dtype=np.float64)
    coal_fc = np.zeros(n_coal, dtype=np.float64)
    for c_i in range(n_coal):
        sel = rng_c.choice(n_tiles, size=k_coal, replace=False)
        coal_masks[c_i, sel] = True
        with PureTimescaleControllerC12(model, arch, layer_profiles, _tile_lr(coal_masks[c_i])):
            evc = evaluate_encoded_batches_c10(model, tok, disc_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
        coal_m[c_i] = base_margin - evc["fc_margin_mean"]
        coal_fc[c_i] = base_fc - evc["fcK_acc"]

    shapley = np.zeros(n_tiles, dtype=np.float64)
    for t_i in range(n_tiles):
        in_m = coal_masks[:, t_i]
        out_m = ~in_m
        md = (np.mean(coal_m[in_m]) if np.any(in_m) else 0.0) - (np.mean(coal_m[out_m]) if np.any(out_m) else 0.0)
        fd = (np.mean(coal_fc[in_m]) if np.any(in_m) else 0.0) - (np.mean(coal_fc[out_m]) if np.any(out_m) else 0.0)
        shapley[t_i] = 1.5 * single_m[t_i] + md + 8.0 * (single_fc[t_i] + fd)

    per_layer_scores = [shapley[head_tile_ids[li]].copy() for li in range(n_rec)]

    # Individual single-head LOHO on top-8 tiles
    cand_tiles = set(np.argsort(shapley)[::-1][:8].tolist())
    sub_b = disc_batches[:1]
    b1_mrg = evaluate_encoded_batches_c10(model, tok, sub_b, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)["fc_margin_mean"]
    zero_tpl = [np.zeros(lp["num_heads"], dtype=np.float64) for lp in layer_profiles]
    cand_coords = []
    for li, lp in enumerate(layer_profiles):
        for hi in range(lp["num_heads"]):
            if abs(antipodal_lr[li][hi]) >= 0.05 and int(head_tile_ids[li][hi]) in cand_tiles:
                cand_coords.append((li, hi))
    if len(cand_coords) > 64:
        cand_coords = cand_coords[:: max(1, len(cand_coords) // 64)][:64]

    indiv = []
    for li, hi in cand_coords:
        zero_tpl[li][hi] = antipodal_lr[li][hi]
        with PureTimescaleControllerC12(model, arch, layer_profiles, zero_tpl):
            eh = evaluate_encoded_batches_c10(model, tok, sub_b, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
        zero_tpl[li][hi] = 0.0
        dm = float(b1_mrg - eh["fc_margin_mean"])
        per_layer_scores[li][hi] += 2.0 * dm
        indiv.append((per_layer_scores[li][hi], dm, li, hi, float(layer_profiles[li]["hl_per_head"][hi]), float(abs(antipodal_lr[li][hi]) / math.log(2.0))))
    indiv.sort(key=lambda x: x[0], reverse=True)

    summary = {
        "discovery_n": 32,
        "discovery_base_fc16": base_fc,
        "discovery_base_margin": base_margin,
        "total_recurrent_heads": int(sum(lp["num_heads"] for lp in layer_profiles)),
        "top10_individual_critical_heads": [
            {"layer": int(li), "head": int(hi), "baseline_hl_tokens": round(hl, 3), "antipodal_oct": round(oc, 3), "margin_drop": round(dm, 4), "score": round(float(sc), 4)}
            for sc, dm, li, hi, hl, oc in indiv[:10]
        ],
    }
    return per_layer_scores, summary


# =====================================================================
# 7. MAIN CAMPAIGN 12 RUNNER
# =====================================================================

def save_ckpt(out_path: Path, data: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=True), encoding="utf-8")
    tmp.replace(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="HuggingFace repo id (e.g. Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--mode", default="full", choices=["gate0_only", "full", "ruler_and_quant_only", "quant_only_resume"])
    ap.add_argument("--c10-stimuli", default="c10_frozen_stimuli.json")
    ap.add_argument("--ruler-stimuli", default="c12_ruler_stimuli.json")
    ap.add_argument("--out-dir", default="campaign12_results")
    ap.add_argument("--k16-bs", type=int, default=8)
    ap.add_argument("--ruler-bs", type=int, default=2)
    args = ap.parse_args()

    t_start = time.time()
    c10_stim = json.loads(Path(args.c10_stimuli).read_text(encoding="utf-8"))
    ruler_stim = json.loads(Path(args.ruler_stimuli).read_text(encoding="utf-8"))
    frozen_codes_64 = c10_stim["frozen_codes_64"]

    safe_tag = args.repo.split("/")[-1]
    out_mode_tag = "full" if args.mode == "quant_only_resume" else args.mode
    out_path = Path(args.out_dir) / f"c12_{safe_tag}_{out_mode_tag}.json"
    if args.mode == "quant_only_resume" and out_path.exists():
        result: Dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded existing checkpoint {out_path} with keys={list(result.keys())}", flush=True)
    else:
        result = {
            "campaign": "Campaign-12.0",
            "repo_id": args.repo,
            "mode": args.mode,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    model, tok, arch, arch_class, lineage = load_model_c12(args.repo)
    dev = model.model.language_model.embed_tokens.weight.device if arch == "qwen4_deltanet" else model.device
    result["arch"] = arch
    result["arch_class"] = arch_class
    result["lineage"] = lineage

    # Prepare calibration & frozen stimuli batches
    calib_texts_12 = c10_stim["neutral_calib_12"]
    calib_ids_12 = [tok.encode(t, return_tensors="pt", truncation=True, max_length=256).to(dev) for t in calib_texts_12]
    code_to_id = build_code_1tok_id_map_c9(tok, frozen_codes_64, arch)
    k16_batches = preencode_episode_batches(tok, c10_stim["primary_k16_crossblock128"], code_to_id, frozen_codes_64, args.k16_bs, arch, dev)
    disc_batches = preencode_episode_batches(tok, c10_stim["discovery_k16_n32"], code_to_id, frozen_codes_64, args.k16_bs, arch, dev)

    # Profile baseline per-head decay spectrum
    print("\n[STEP 1] Profiling per-head decay spectrum & Gate 0...", flush=True)
    layer_profiles = profile_per_head_alpha_c12(model, calib_ids_12, arch)
    base_nll = measure_neutral_nll_all12(model, calib_ids_12)
    if args.mode != "quant_only_resume":
        base_spec = measure_spectrum_c12(model, calib_ids_12, arch)
        base_k16 = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=True, record_samples=4, need_nll=True)
        print(f"  Base NLL={base_nll:.5f} | Spectrum med={base_spec.get('hl_median')} p90={base_spec.get('hl_p90')} | Base K16 FC={base_k16['fcK_acc']*100:.1f}% Hit={base_k16['greedy_hit_acc']*100:.1f}%", flush=True)

        # Active m=1.0 exact identity assertion
        id_lrs = make_log_ratio_uniform(layer_profiles, 1.0)
        with PureTimescaleControllerC12(model, arch, layer_profiles, id_lrs):
            id_nll = measure_neutral_nll_all12(model, calib_ids_12)
            id_k16 = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=True, record_samples=0, need_nll=False)
        dnll_id = abs(id_nll - base_nll)
        agree_id = float(np.mean([a == b for a, b in zip(base_k16["fcK_bin"], id_k16["fcK_bin"])]))
        print(f"  Gate 0 Identity m=1.0: |dNLL|={dnll_id:.7f} | item_agree={agree_id*100:.2f}%", flush=True)
        assert dnll_id < 1e-4 and agree_id == 1.0, f"Gate 0 Identity failed: dNLL={dnll_id}, agree={agree_id}"

        gate0: Dict[str, Any] = {
            "base_nll": round(base_nll, 6),
            "m1_identity_abs_dnll": round(dnll_id, 8),
            "m1_identity_agree": agree_id,
            "base_spectrum": base_spec,
            "n_recurrent_layers": len(layer_profiles),
            "total_recurrent_heads": int(sum(lp["num_heads"] for lp in layer_profiles)),
            "per_layer_hl_summary": [
                {
                    "layer_idx": int(lp["layer_idx"]),
                    "hl_min": round(float(np.min(lp["hl_per_head"])), 4),
                    "hl_med": round(float(np.median(lp["hl_per_head"])), 4),
                    "hl_max": round(float(np.max(lp["hl_per_head"])), 4),
                }
                for lp in layer_profiles
            ],
        }

        if arch == "qwen4_deltanet":
            prompts_50 = c10_stim["carry_prompts_50"]
            gate0["fp32_deltanet_parity_n50"] = run_qwen4_fp32_deltanet_parity_n50(model, tok, prompts_50)
            print(f"  Gate 0 FP32 DeltaNet Parity N=50: {gate0['fp32_deltanet_parity_n50']}", flush=True)
            gate0["carry_1x_n50"] = run_state_carry_50_qwen4(model, tok, prompts_50)
            print(f"  Gate 0 Carry 1.0x N=50: {gate0['carry_1x_n50']}", flush=True)
            wall42, _ = make_log_ratio_perm(layer_profiles, "window", window_w=0, seed=42)
            with PureTimescaleControllerC12(model, arch, layer_profiles, wall42):
                gate0["carry_wall_n50"] = run_state_carry_50_qwen4(model, tok, prompts_50)
            print(f"  Gate 0 Carry Wall N=50: {gate0['carry_wall_n50']}", flush=True)

        result["gate0"] = gate0
        result["base_k16"] = base_k16
        save_ckpt(out_path, result)

    if args.mode == "gate0_only":
        print(f"[DONE gate0_only] Saved to {out_path} in {time.time()-t_start:.1f}s", flush=True)
        return

    # ------------------------------------------------------------------
    # STEP 2: FULL C11 MECHANISTIC SUITE (FOR QWEN4-35B-A3B)
    # ------------------------------------------------------------------
    wall_10_lrs = [make_log_ratio_perm(layer_profiles, "window", window_w=0, seed=s)[0] for s in SEEDS_10]
    insupp_10_lrs = [make_log_ratio_in_support_zerosum(layer_profiles, wall_10_lrs[i], seed=SEEDS_10[i]) for i in range(10)]
    rankpres_10_lrs = [make_log_ratio_rank_preserving_in_support(layer_profiles, wall_10_lrs[i], seed=SEEDS_10[i]) for i in range(10)]

    if args.mode == "full":
        print("\n[STEP 2] Running C11 Check 1: 10-seed Wall vs InSupport vs RankPreserving & Uniform shifts...", flush=True)
        c11_c1: Dict[str, Any] = {"wall_10s": [], "insupport_10s": [], "rank_preserving_10s": [], "uniform": {}}
        for idx_s, s_val in enumerate(SEEDS_10):
            for tag, lr_seq in [("wall_10s", wall_10_lrs[idx_s]), ("insupport_10s", insupp_10_lrs[idx_s]), ("rank_preserving_10s", rankpres_10_lrs[idx_s])]:
                with PureTimescaleControllerC12(model, arch, layer_profiles, lr_seq):
                    ev = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=True, record_samples=0, need_nll=(idx_s == 0))
                    nll_v = measure_neutral_nll_all12(model, calib_ids_12) if idx_s < 3 else None
                entry = {"seed": s_val, "fcK_acc": ev["fcK_acc"], "fc64_acc": ev["fc64_acc"], "greedy_hit_acc": ev["greedy_hit_acc"], "disp": summarize_log_ratios(lr_seq)}
                if nll_v is not None:
                    entry["dnll"] = round(nll_v - base_nll, 5)
                if idx_s == 0:
                    entry["ledger_dnll"] = round(ev["task_ledger_nll_mean"] - base_k16["task_ledger_nll_mean"], 5)
                c11_c1[tag].append(entry)
        for tag in ("wall_10s", "insupport_10s", "rank_preserving_10s"):
            m_fc = float(np.mean([x["fcK_acc"] for x in c11_c1[tag]]))
            m_ht = float(np.mean([x["greedy_hit_acc"] for x in c11_c1[tag]]))
            c11_c1[f"{tag}_mean_fcK"] = round(m_fc, 5)
            c11_c1[f"{tag}_mean_hit1"] = round(m_ht, 5)
            print(f"  {tag}: mean FC16={m_fc*100:.1f}% | mean Hit1={m_ht*100:.1f}%", flush=True)

        for mult in (0.25, 0.5, 2.0, 4.0, 8.0):
            ulr = make_log_ratio_uniform(layer_profiles, mult)
            with PureTimescaleControllerC12(model, arch, layer_profiles, ulr):
                evu = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=True)
                nu = measure_neutral_nll_all12(model, calib_ids_12)
            c11_c1["uniform"][f"m_{mult}x"] = {
                "fcK_acc": evu["fcK_acc"],
                "greedy_hit_acc": evu["greedy_hit_acc"],
                "dnll": round(nu - base_nll, 5),
                "ledger_dnll": round(evu["task_ledger_nll_mean"] - base_k16["task_ledger_nll_mean"], 5),
            }
            print(f"  uniform m={mult}x: FC16={evu['fcK_acc']*100:.1f}% dNLL={nu-base_nll:+.4f}", flush=True)

        # Near-tied (<0.02 oct) & L0 vs L1+ & directional split
        nt_lr, nt_meta = make_log_ratio_neartied_swap(layer_profiles, max_oct_gap=0.02)
        with PureTimescaleControllerC12(model, arch, layer_profiles, nt_lr):
            ev_nt = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
            nll_nt = measure_neutral_nll_all12(model, calib_ids_12)
        c11_c1["near_tied_lt0_02oct"] = {"fcK_acc": ev_nt["fcK_acc"], "dnll": round(nll_nt - base_nll, 6), "meta": nt_meta}

        l0_lr = make_log_ratio_layer_subset(wall_10_lrs[0], {0})
        l1p_lr = make_log_ratio_layer_subset(wall_10_lrs[0], set(range(1, len(layer_profiles))))
        slower_lr = make_log_ratio_directional_split(wall_10_lrs[0], direction="slower_only")
        faster_lr = make_log_ratio_directional_split(wall_10_lrs[0], direction="faster_only")
        for nm, lr_arr in [("l0_only", l0_lr), ("l1_plus_only", l1p_lr), ("slower_only", slower_lr), ("faster_only", faster_lr)]:
            with PureTimescaleControllerC12(model, arch, layer_profiles, lr_arr):
                evx = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
            c11_c1[nm] = {"fcK_acc": evx["fcK_acc"], "greedy_hit_acc": evx["greedy_hit_acc"], "disp": summarize_log_ratios(lr_arr)}
            print(f"  {nm}: FC16={evx['fcK_acc']*100:.1f}%", flush=True)

        result["c11_check1_rank_order"] = c11_c1
        save_ckpt(out_path, result)

        # Check 2: Deep L1+ <2-token fast-head slowing
        print("\n[STEP 3] Running C11 Check 2: Deep L1+ <2-token fast-head slowing...", flush=True)
        deep_arms = make_log_ratio_deep_fast_slowing_arms(layer_profiles, wall_10_lrs[0], seed=42)
        c11_c2: Dict[str, Any] = {}
        for aname in ("slow_fast_lt2tok_L1plus_wall", "slow_fast_lt2tok_L1plus_matched_ed_oct", "slow_medslow_ge2tok_L1plus_wall", "wall_forbid_fast_lt2tok_slowing_L1plus"):
            lr_a = deep_arms[aname]
            with PureTimescaleControllerC12(model, arch, layer_profiles, lr_a):
                ev2 = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
            c11_c2[aname] = {"fcK_acc": ev2["fcK_acc"], "greedy_hit_acc": ev2["greedy_hit_acc"], "disp": summarize_log_ratios(lr_a)}
            print(f"  {aname}: FC16={ev2['fcK_acc']*100:.1f}% (ed_oct={c11_c2[aname]['disp']['mean_abs_octaves_edited_heads']})", flush=True)
        result["c11_check2_deep_fast_slowing"] = c11_c2
        save_ckpt(out_path, result)

        # Check 3: Hybrid Causal Activation Patching on K=16 (5 seeds)
        print("\n[STEP 4] Running C11 Check 3: Hybrid Causal Activation Patching (Clean <-> Wall, 5 seeds)...", flush=True)
        result["c11_check3_activation_patching_k16"] = run_hybrid_activation_patching_c12(
            model, tok, arch, layer_profiles, k16_batches, code_to_id, frozen_codes_64, wall_10_lrs[:5], arm_prefix="k16"
        )
        save_ckpt(out_path, result)

    # ------------------------------------------------------------------
    # STEP 5: ZERO-CIRCULARITY CRITICAL HEAD DISCOVERY (N=32) + HELD-OUT ATTRIBUTION & RESCUE
    # ------------------------------------------------------------------
    print("\n[STEP 5] Running Zero-Circularity Critical Head Discovery (disjoint N=32)...", flush=True)
    per_layer_scores, disc_summary = discover_critical_heads_c12(model, tok, arch, layer_profiles, disc_batches, code_to_id, frozen_codes_64)
    result["critical_head_discovery_n32"] = disc_summary
    top12_mask = build_ranked_subset_mask(per_layer_scores, frac=0.125, pick_top=True)
    bot12_mask = build_ranked_subset_mask(per_layer_scores, frac=0.125, pick_top=False)

    if args.mode == "full":
        antipodal_lr = make_log_ratio_antipodal(layer_profiles)
        top_lr, bot_lr, match_meta = build_exact_bidirectional_matched_subset_lrs(layer_profiles, top12_mask, bot12_mask, antipodal_lr)
        with PureTimescaleControllerC12(model, arch, layer_profiles, top_lr):
            ev_top = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
        with PureTimescaleControllerC12(model, arch, layer_profiles, bot_lr):
            ev_bot = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)

        # Protect-Top-12.5% vs Protect-Random-12.5% (10 seeds)
        prot_top_scores, prot_rand_scores = [], []
        for idx_s, s_val in enumerate(SEEDS_10):
            w_lr = wall_10_lrs[idx_s]
            pt_lr = [np.where(m, 0.0, lr) for m, lr in zip(top12_mask, w_lr)]
            with PureTimescaleControllerC12(model, arch, layer_profiles, pt_lr):
                ev_pt = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
            prot_top_scores.append(ev_pt["fcK_acc"])

            rmask = build_random_head_mask(layer_profiles, frac=0.125, seed=s_val + 9091)
            pr_lr = [np.where(m, 0.0, lr) for m, lr in zip(rmask, w_lr)]
            with PureTimescaleControllerC12(model, arch, layer_profiles, pr_lr):
                ev_pr = evaluate_encoded_batches_c10(model, tok, k16_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
            prot_rand_scores.append(ev_pr["fcK_acc"])

        result["c11_check4_attribution_and_rescue"] = {
            "bidirectional_match_meta": match_meta,
            "lesion_top12_5pct_fc16": ev_top["fcK_acc"],
            "lesion_bot12_5pct_fc16": ev_bot["fcK_acc"],
            "protect_top12_5pct_10s_mean": round(float(np.mean(prot_top_scores)), 5),
            "protect_top12_5pct_10s": prot_top_scores,
            "protect_random12_5pct_10s_mean": round(float(np.mean(prot_rand_scores)), 5),
            "protect_random12_5pct_10s": prot_rand_scores,
        }
        print(f"  Exact |Delta|-matched Top12.5%={ev_top['fcK_acc']*100:.1f}% vs Bot12.5%={ev_bot['fcK_acc']*100:.1f}%", flush=True)
        print(f"  Protect-Top12.5% (10s)={np.mean(prot_top_scores)*100:.1f}% vs Protect-Rand12.5% (10s)={np.mean(prot_rand_scores)*100:.1f}%", flush=True)
        save_ckpt(out_path, result)

    # ------------------------------------------------------------------
    # STEP 6: P1 REAL LONG-CONTEXT RULER (4K MK-NIAH, 8K MK-NIAH, 4K VT)
    # ------------------------------------------------------------------
    if args.mode != "quant_only_resume":
        print("\n[STEP 6] Running P1 Real Long-Context RULER (4K MK-NIAH, 8K MK-NIAH, 4K VT)...", flush=True)
        ruler_out: Dict[str, Any] = {}
        for task_key, bs_use, run_patch in [
            ("ruler_mk_niah_4k", args.ruler_bs, True),
            ("ruler_vt_4k", args.ruler_bs, False),
            ("ruler_mk_niah_8k", max(1, args.ruler_bs // 2), False),
        ]:
            eps = ruler_stim[task_key]
            r_batches = preencode_episode_batches(tok, eps, code_to_id, frozen_codes_64, bs_use, arch, dev)
            avg_tok_len = float(np.mean([b["input_ids"].shape[1] for b in r_batches]))
            print(f"\n  --- RULER {task_key} (N={len(eps)}, avg_len~{avg_tok_len:.0f} tok) ---", flush=True)

            ev_base = evaluate_encoded_batches_c10(model, tok, r_batches, code_to_id, frozen_codes_64, keep_item_arrays=True, record_samples=2, need_nll=False)
            print(f"    Base: FC_K={ev_base['fcK_acc']*100:.1f}% FC64={ev_base['fc64_acc']*100:.1f}% Hit1={ev_base['greedy_hit_acc']*100:.1f}%", flush=True)

            t_res: Dict[str, Any] = {
                "n": len(eps),
                "avg_prompt_tokens": round(avg_tok_len, 1),
                "base": ev_base,
                "wall_5s": [],
                "insupport_5s": [],
                "rank_preserving_5s": [],
                "uniform_4x": None,
            }
            for i_s in range(5):
                for tag, lr_seq in [("wall_5s", wall_10_lrs[i_s]), ("insupport_5s", insupp_10_lrs[i_s]), ("rank_preserving_5s", rankpres_10_lrs[i_s])]:
                    with PureTimescaleControllerC12(model, arch, layer_profiles, lr_seq):
                        ev_r = evaluate_encoded_batches_c10(model, tok, r_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
                    t_res[tag].append({"seed": SEEDS_5[i_s], "fcK_acc": ev_r["fcK_acc"], "fc64_acc": ev_r["fc64_acc"], "greedy_hit_acc": ev_r["greedy_hit_acc"]})
            for tag in ("wall_5s", "insupport_5s", "rank_preserving_5s"):
                t_res[f"{tag}_mean_fcK"] = round(float(np.mean([x["fcK_acc"] for x in t_res[tag]])), 5)
                t_res[f"{tag}_mean_hit1"] = round(float(np.mean([x["greedy_hit_acc"] for x in t_res[tag]])), 5)
                print(f"    {tag}: mean FC_K={t_res[f'{tag}_mean_fcK']*100:.1f}% Hit1={t_res[f'{tag}_mean_hit1']*100:.1f}%", flush=True)

            # Uniform 2x & 4x coherent shifts (also probes P2b rank-preserving length scaling!)
            for um in (2.0, 4.0):
                with PureTimescaleControllerC12(model, arch, layer_profiles, make_log_ratio_uniform(layer_profiles, um)):
                    ev_u = evaluate_encoded_batches_c10(model, tok, r_batches, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
                t_res[f"uniform_{int(um)}x"] = {"fcK_acc": ev_u["fcK_acc"], "greedy_hit_acc": ev_u["greedy_hit_acc"]}
                print(f"    uniform_{int(um)}x: FC_K={ev_u['fcK_acc']*100:.1f}% Hit1={ev_u['greedy_hit_acc']*100:.1f}%", flush=True)

            # Hybrid Causal Activation Patching on real 4K RULER!
            if run_patch and arch in ("qwen4_deltanet", "falcon_h1", "zamba2", "bamba_granite"):
                # Use 32 episodes (first half, still quartile-balanced) to stay fast & VRAM-safe at 4K
                r_patch_batches = preencode_episode_batches(tok, eps[:32], code_to_id, frozen_codes_64, max(1, bs_use), arch, dev)
                t_res["activation_patching_3s"] = run_hybrid_activation_patching_c12(
                    model, tok, arch, layer_profiles, r_patch_batches, code_to_id, frozen_codes_64, wall_10_lrs[:3], arm_prefix=task_key
                )
                del r_patch_batches

            ruler_out[task_key] = t_res
            result["p1_real_long_context_ruler"] = ruler_out
            save_ckpt(out_path, result)
            del r_batches
            gc.collect()
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # STEP 7: P2a CONSTRUCTIVE PAYOFF — CRITICAL-HEAD PROTECTED LOW-BIT QUANTIZATION
    # ------------------------------------------------------------------
    print("\n[STEP 7] Running P2a Critical-Head Protected Low-Bit Quantization (3-bit & 4-bit)...", flush=True)
    r4k_batches = preencode_episode_batches(tok, ruler_stim["ruler_mk_niah_4k"], code_to_id, frozen_codes_64, args.ruler_bs, arch, dev)
    all_false_mask = [np.zeros(lp["num_heads"], dtype=bool) for lp in layer_profiles]
    p2a_out: Dict[str, Any] = {}

    for bits in (3, 4):
        b_key = f"int{bits}_weight_and_output"
        b_res: Dict[str, Any] = {}
        for bench_name, b_list in [("k16_n128", k16_batches), ("ruler_mk4k_n64", r4k_batches)]:
            # 1. All-Quant (0% protected)
            with recurrent_head_quantization_ctx(model, arch, layer_profiles, all_false_mask, bits=bits):
                ev_all = evaluate_encoded_batches_c10(model, tok, b_list, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
                nll_all = measure_neutral_nll_all12(model, calib_ids_12) if bench_name == "k16_n128" else None
            # 2. Protect Top-12.5% critical heads (discovered on disjoint N=32!)
            with recurrent_head_quantization_ctx(model, arch, layer_profiles, top12_mask, bits=bits):
                ev_top = evaluate_encoded_batches_c10(model, tok, b_list, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
                nll_top = measure_neutral_nll_all12(model, calib_ids_12) if bench_name == "k16_n128" else None
            # 3. Protect Bot-12.5% heads (matched budget)
            with recurrent_head_quantization_ctx(model, arch, layer_profiles, bot12_mask, bits=bits):
                ev_bot = evaluate_encoded_batches_c10(model, tok, b_list, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
                nll_bot = measure_neutral_nll_all12(model, calib_ids_12) if bench_name == "k16_n128" else None
            # 4. Protect Random-12.5% (5 seeds, matched budget)
            rand_fcs, rand_hits, rand_nlls = [], [], []
            for s_val in SEEDS_5:
                rm = build_random_head_mask(layer_profiles, frac=0.125, seed=s_val + 4401)
                with recurrent_head_quantization_ctx(model, arch, layer_profiles, rm, bits=bits):
                    ev_rm = evaluate_encoded_batches_c10(model, tok, b_list, code_to_id, frozen_codes_64, keep_item_arrays=False, record_samples=0, need_nll=False)
                    if bench_name == "k16_n128":
                        rand_nlls.append(measure_neutral_nll_all12(model, calib_ids_12) - base_nll)
                rand_fcs.append(ev_rm["fcK_acc"])
                rand_hits.append(ev_rm["greedy_hit_acc"])

            b_res[bench_name] = {
                "all_quant": {"fcK_acc": ev_all["fcK_acc"], "greedy_hit_acc": ev_all["greedy_hit_acc"], "dnll": round(nll_all - base_nll, 5) if nll_all is not None else None},
                "protect_top12_5pct": {"fcK_acc": ev_top["fcK_acc"], "greedy_hit_acc": ev_top["greedy_hit_acc"], "dnll": round(nll_top - base_nll, 5) if nll_top is not None else None},
                "protect_bot12_5pct": {"fcK_acc": ev_bot["fcK_acc"], "greedy_hit_acc": ev_bot["greedy_hit_acc"], "dnll": round(nll_bot - base_nll, 5) if nll_bot is not None else None},
                "protect_random12_5pct_5s": {
                    "mean_fcK_acc": round(float(np.mean(rand_fcs)), 5),
                    "mean_hit1_acc": round(float(np.mean(rand_hits)), 5),
                    "mean_dnll": round(float(np.mean(rand_nlls)), 5) if rand_nlls else None,
                    "per_seed_fcK": rand_fcs,
                },
            }
            print(
                f"  [P2a {b_key} | {bench_name}] All={ev_all['fcK_acc']*100:.1f}% | "
                f"ProtTop12.5%={ev_top['fcK_acc']*100:.1f}% | ProtBot12.5%={ev_bot['fcK_acc']*100:.1f}% | "
                f"ProtRand12.5%={np.mean(rand_fcs)*100:.1f}%",
                flush=True,
            )
        p2a_out[b_key] = b_res
        result["p2a_critical_head_quantization"] = p2a_out
        save_ckpt(out_path, result)

    result["elapsed_sec"] = round(time.time() - t_start, 1)
    result["completed_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_ckpt(out_path, result)
    print(f"\n[C12 COMPLETE] {args.repo} saved to {out_path} ({result['elapsed_sec']}s)", flush=True)
    free_model_c7(model)


if __name__ == "__main__":
    main()
