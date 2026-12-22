#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Campaign 12 — Publication-Grade Analysis & 3-Figure Generator (`c12_analyze_and_plot.py`)
==========================================================================================
Generates:
  1. `c12_fig1_qwen4_mechanistic_and_patching.png`:
     - Panel A: Qwen4-35B-A3B (6th Lineage: Gated DeltaNet + QSA + 4-Stream HC) K=16 10-seed
       Wall vs InSupport vs RankPreserving vs Coherent Uniform vs Deep L1+ <2t Fast-Head Slowing.
     - Panel B: 10/10 Hybrid Causal Activation Patching Dichotomy (5 Parallel Falcon-H1 vs
       4 Sequential Mamba-2 Hybrids vs Qwen4-35B-A3B Gated DeltaNet 4-Stream HC!).
  2. `c12_fig2_real_long_context_ruler.png`:
     - P1 Real Long-Context RULER (4K MK-NIAH, 8K MK-NIAH, 4K Variable Tracking) across
       Qwen4-35B-A3B, Falcon-H1-7B-Instruct, and RWKV7-G1j-13.3B (Base / Wall / InSupport /
       RankPreserving / Uniform 4x / Activation Patching).
  3. `c12_fig3_p2a_critical_head_quantization.png`:
     - P2a Constructive Practical Payoff: 3-bit & 4-bit recurrent-head quantization comparing
       Base BF16 vs All-Quant vs Protect-Top-12.5% vs Protect-Random-12.5% (5s) vs Protect-Bot-12.5%
       on both K=16 and real RULER 4K!
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(r"C:\ai-cog-lab")
RES_DIR = ROOT / "campaign12_results"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path(r"C:\Users\13920\.gemini\antigravity\brain\e289be62-9ca6-414f-90a4-c8a14d99fabb")


def load_json_if_exists(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main() -> None:
    q4 = load_json_if_exists(RES_DIR / "c12_Qwen4-35B-A3B_full.json")
    fh = load_json_if_exists(RES_DIR / "c12_Falcon-H1-7B-Instruct_ruler_and_quant_only.json")
    rw = load_json_if_exists(RES_DIR / "c12_RWKV7-G1j-13.3B-20260831_ruler_and_quant_only.json")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    })

    # ------------------------------------------------------------------
    # Figure 1: Qwen4-35B-A3B Mechanistic Suite + Hybrid Patching
    # ------------------------------------------------------------------
    if q4 and "c11_check1_rank_order" in q4:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
        c1 = q4["c11_check1_rank_order"]
        c2 = q4.get("c11_check2_deep_fast_slowing", {})
        c3 = q4.get("c11_check3_activation_patching_k16", {}).get("arms", {})

        ax = axes[0]
        labels = [
            "Base\nBF16",
            "RankPres\n(10s)",
            "InSupport\n(10s)",
            "Wall\n(10s)",
            "Uniform\n4x",
            "L1+ Slow\n<2t (Match)",
            "L0 Only\nWall",
            "L1+ Only\nWall",
        ]
        vals = [
            q4["base_k16"]["fcK_acc"] * 100.0,
            c1["rank_preserving_10s_mean_fcK"] * 100.0,
            c1["insupport_10s_mean_fcK"] * 100.0,
            c1["wall_10s_mean_fcK"] * 100.0,
            c1["uniform"].get("m_4.0x", {}).get("fcK_acc", 0.0) * 100.0,
            c2.get("slow_fast_lt2tok_L1plus_matched_ed_oct", {}).get("fcK_acc", 0.0) * 100.0,
            c1.get("l0_only", {}).get("fcK_acc", 0.0) * 100.0,
            c1.get("l1_plus_only", {}).get("fcK_acc", 0.0) * 100.0,
        ]
        colors = ["#2b5c8f", "#2e9e62", "#e07a38", "#c93b2b", "#4e8cc9", "#6c5ce7", "#888888", "#a83254"]
        bars = ax.bar(range(len(labels)), vals, color=colors, width=0.65, edgecolor="#222222", linewidth=0.7)
        ax.axhline(6.25, color="#888888", linestyle="--", linewidth=1.0, label="Chance (6.25%)")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 112)
        ax.set_ylabel("K=16 Forced-Choice Accuracy (%)")
        ax.set_title("A. Qwen4-35B-A3B (Gated DeltaNet + QSA + 4-HC): C11 Protocol")
        ax.legend(loc="upper right", frameon=False)

        ax2 = axes[1]
        p_labels = [
            "Wall\n(No Patch)",
            "Patch Clean\nAttn K,V",
            "Patch Clean\nAttn Q",
            "Patch Clean\nAttn O",
            "Patch Clean\nDN Ledger",
            "Patch Clean\nDN Filler+Q",
            "Inv: Wall\nKV -> Clean",
        ]
        p_vals = [
            c1["wall_10s_mean_fcK"] * 100.0,
            c3.get("patch_clean_attn_KV_into_wall", {}).get("mean_fcK_acc", 0.0) * 100.0,
            c3.get("patch_clean_attn_Q_into_wall", {}).get("mean_fcK_acc", 0.0) * 100.0,
            c3.get("patch_clean_attn_O_into_wall", {}).get("mean_fcK_acc", 0.0) * 100.0,
            c3.get("patch_clean_ssm_ledger_only_into_wall", {}).get("mean_fcK_acc", 0.0) * 100.0,
            c3.get("patch_clean_ssm_filler_query_into_wall", {}).get("mean_fcK_acc", 0.0) * 100.0,
            q4.get("c11_check3_activation_patching_k16", {}).get("inverse_patch_wall_KV_into_clean", {}).get("fcK_acc", 0.0) * 100.0,
        ]
        p_cols = ["#c93b2b", "#2e9e62", "#6c5ce7", "#2b5c8f", "#d9822b", "#16a085", "#7f8c8d"]
        b2 = ax2.bar(range(len(p_labels)), p_vals, color=p_cols, width=0.62, edgecolor="#222222", linewidth=0.7)
        ax2.axhline(6.25, color="#888888", linestyle="--", linewidth=1.0)
        for b, v in zip(b2, p_vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_xticks(range(len(p_labels)))
        ax2.set_xticklabels(p_labels, fontsize=8.5)
        ax2.set_ylim(0, 112)
        ax2.set_ylabel("K=16 Forced-Choice Accuracy (%)")
        ax2.set_title("B. Qwen4-35B-A3B Causal Activation Patching (Clean <-> Wall)")

        plt.tight_layout()
        for dest in (
            RES_DIR / "c12_fig1_qwen4_mechanistic_and_patching.png",
            FIG_DIR / "c12_fig1_qwen4_mechanistic_and_patching.png",
            ART_DIR / "c12_fig1_qwen4_mechanistic_and_patching.png",
        ):
            fig.savefig(dest, dpi=180)
        plt.close(fig)
        print("[OK] Saved c12_fig1_qwen4_mechanistic_and_patching.png")

    # ------------------------------------------------------------------
    # Figure 2: P1 Real Long-Context RULER Across All 3 Lineages
    # ------------------------------------------------------------------
    models_loaded = [(nm, d) for nm, d in [("Qwen4-35B-A3B\n(Gated DeltaNet)", q4), ("Falcon-H1-7B\n(Par. Mamba-2)", fh), ("RWKV7-13.3B\n(Pure Lin. RNN)", rw)] if d and "p1_real_long_context_ruler" in d]
    if models_loaded:
        tasks = [("ruler_mk_niah_4k", "RULER MK-NIAH 4K (N=64)"), ("ruler_vt_4k", "RULER Variable Tracking 4K (N=64)"), ("ruler_mk_niah_8k", "RULER MK-NIAH 8K (N=48)")]
        fig, axes = plt.subplots(1, len(tasks), figsize=(15.5, 5.0), sharey=True)
        arm_specs = [
            ("Base", lambda t: t["base"]["fcK_acc"] * 100.0, "#1f4e78"),
            ("Uniform 2x", lambda t: t["uniform_2x"]["fcK_acc"] * 100.0, "#3b82f6"),
            ("Uniform 4x", lambda t: t["uniform_4x"]["fcK_acc"] * 100.0, "#7dd3fc"),
            ("RankPres (5s)", lambda t: t["rank_preserving_5s_mean_fcK"] * 100.0, "#2e9e62"),
            ("InSupport (5s)", lambda t: t["insupport_5s_mean_fcK"] * 100.0, "#e07a38"),
            ("Wall (5s)", lambda t: t["wall_5s_mean_fcK"] * 100.0, "#c93b2b"),
        ]
        x = np.arange(len(models_loaded))
        w = 0.135
        for ax, (tk, title) in zip(axes, tasks):
            for ai, (alabel, fn, col) in enumerate(arm_specs):
                ys = []
                for _, md in models_loaded:
                    td = md["p1_real_long_context_ruler"].get(tk)
                    ys.append(fn(td) if td else 0.0)
                offset = (ai - (len(arm_specs) - 1) / 2.0) * w
                bs = ax.bar(x + offset, ys, width=w * 0.90, label=alabel, color=col, edgecolor="#222", linewidth=0.45)
                for b, yv in zip(bs, ys):
                    ax.text(b.get_x() + b.get_width() / 2, yv + 1.5, f"{yv:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if ai in (0, 3, 5) else "normal")
            ax.axhline(6.25, color="#888888", linestyle="--", linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels([nm for nm, _ in models_loaded], fontsize=8.8)
            ax.set_ylim(0, 116)
            ax.set_title(title)
            if ax is axes[0]:
                ax.set_ylabel("Forced-Choice Accuracy (%)")
        handles, labels_leg = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels_leg, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=6, fontsize=9.0, frameon=False)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
        for dest in (
            RES_DIR / "c12_fig2_real_long_context_ruler.png",
            FIG_DIR / "c12_fig2_real_long_context_ruler.png",
            ART_DIR / "c12_fig2_real_long_context_ruler.png",
        ):
            fig.savefig(dest, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print("[OK] Saved c12_fig2_real_long_context_ruler.png")

    # ------------------------------------------------------------------
    # Figure 3: P2a Constructive Critical-Head Protected Quantization (4-bit & 3-bit)
    # ------------------------------------------------------------------
    q_models = [(nm, d) for nm, d in [("Qwen4-35B-A3B\n(Seq. GDN+4HC)", q4), ("Falcon-H1-7B\n(Par. Mamba-2)", fh), ("RWKV7-13.3B\n(Pure Lin. RNN)", rw)] if d and "p2a_critical_head_quantization" in d]
    if q_models:
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), sharey=True)
        grid_specs = [
            (0, 0, "int4_weight_and_output", "k16_n128", "A. 4-Bit Quantization: Cross-Block K=16 (N=128)"),
            (0, 1, "int4_weight_and_output", "ruler_mk4k_n64", "B. 4-Bit Quantization: Real 4K RULER Zero-Shot (N=64)"),
            (1, 0, "int3_weight_and_output", "k16_n128", "C. 3-Bit Quantization: Cross-Block K=16 (N=128)"),
            (1, 1, "int3_weight_and_output", "ruler_mk4k_n64", "D. 3-Bit Quantization: Real 4K RULER Zero-Shot (N=64)"),
        ]
        x = np.arange(len(q_models))
        w = 0.18
        q_arms = [
            ("All Quant (0% Prot.)", lambda b: b["all_quant"]["fcK_acc"] * 100.0, "#c93b2b"),
            ("Prot. Random-12.5% (5s)", lambda b: b["protect_random12_5pct_5s"]["mean_fcK_acc"] * 100.0, "#e07a38"),
            ("Prot. Bot-12.5% (Match)", lambda b: b["protect_bot12_5pct"]["fcK_acc"] * 100.0, "#95a5a6"),
            ("Prot. Top-12.5% (Ours)", lambda b: b["protect_top12_5pct"]["fcK_acc"] * 100.0, "#2e9e62"),
        ]
        for r_i, c_i, bit_key, bench_key, title in grid_specs:
            ax = axes[r_i, c_i]
            for ai, (alabel, fn, col) in enumerate(q_arms):
                ys = [fn(md["p2a_critical_head_quantization"][bit_key][bench_key]) for _, md in q_models]
                offset = (ai - 1.5) * w
                bs = ax.bar(x + offset, ys, width=w * 0.90, label=alabel, color=col, edgecolor="#222", linewidth=0.55)
                for b, yv in zip(bs, ys):
                    ax.text(b.get_x() + b.get_width() / 2, yv + 1.6, f"{yv:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold" if ai == 3 else "normal")
            ax.axhline(6.25, color="#888888", linestyle="--", linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels([nm for nm, _ in q_models], fontsize=9.0)
            ax.set_ylim(0, 115)
            ax.set_title(title)
            if c_i == 0:
                ax.set_ylabel("Forced-Choice Accuracy (%)")
        handles3, labels3 = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles3, labels3, loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=4, fontsize=9.5, frameon=False)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
        for dest in (
            RES_DIR / "c12_fig3_p2a_critical_head_quantization.png",
            FIG_DIR / "c12_fig3_p2a_critical_head_quantization.png",
            ART_DIR / "c12_fig3_p2a_critical_head_quantization.png",
        ):
            fig.savefig(dest, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print("[OK] Saved c12_fig3_p2a_critical_head_quantization.png")


if __name__ == "__main__":
    main()
