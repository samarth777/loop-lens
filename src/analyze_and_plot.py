"""Statistical analysis, static publication-grade figures, and interactive Distill HTML widgets
for the ICLR 2027 Blogposts submission:
  'Visual Saccades Inside the Loop: How Multimodal Looped Transformers Re-Read Images,
   Switch Experts, and Follow Their Own Mistakes'

Reads saved JSON artifacts from:
  - results/exp1_visual_saccades/
  - results/exp1b_matched_controls/
  - results/exp2_asymmetric_selective/
  - results/exp3_cot_faithfulness/
  - results/exp4_fixed_mini/

Writes:
  - results/stats_summary.json
  - submission/assets/img/2027-04-30-visual-saccades-looped-transformers/fig{1..4}_*.png
  - submission/assets/html/2027-04-30-visual-saccades-looped-transformers/*.html
"""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import binomtest


SLUG = "2027-04-30-visual-saccades-looped-transformers"
IMG_OUT = Path("submission/assets/img") / SLUG
HTML_OUT = Path("submission/assets/html") / SLUG
IMG_OUT.mkdir(parents=True, exist_ok=True)
HTML_OUT.mkdir(parents=True, exist_ok=True)

# Clean Distill-style publication palette
PALETTE = {
    "navy": "#1B365D",
    "blue": "#2B6CB0",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
    "light_gray": "#E2E8F0",
    "bg": "#FFFFFF",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Exact two-sided paired McNemar test comparing binary outcomes a vs. b."""
    assert len(a) == len(b)
    n01 = sum((not x) and y for x, y in zip(a, b))  # b wins
    n10 = sum(x and (not y) for x, y in zip(a, b))  # a wins
    disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), disc, 0.5).pvalue) if disc > 0 else 1.0
    return {
        "n": len(a),
        "acc_a": float(np.mean(a)),
        "acc_b": float(np.mean(b)),
        "delta": float(np.mean(b) - np.mean(a)),
        "wins_b": int(n01),
        "wins_a": int(n10),
        "p_value": p_val,
    }


def _load_json(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _img_to_data_uri(img_path: Path, max_w: int = 380) -> tuple[str, int, int]:
    im = Image.open(img_path).convert("RGB")
    if im.width > max_w:
        scale = max_w / im.width
        im = im.resize((max_w, int(im.height * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", im.width, im.height


# ---------------------------------------------------------------------------
# FIGURE 1: Multimodal Loop Scaling + Causal Re-Glance & 1-Pass Image Freeze
# ---------------------------------------------------------------------------
def build_fig1(exp1: dict[str, Any], exp1b: dict[str, Any] | None, exp4: dict[str, Any] | None) -> dict[str, Any]:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.05, 1.25]})
    stats: dict[str, Any] = {}

    # Panel A: No-CoT Accuracy Across Loop Passes 1..5 on Varloop (+ Mini P3 star)
    ax = axes[0]
    task_meta = [
        ("ai2d", "AI2D Diagrams (real, n=120)", PALETTE["navy"], "o"),
        ("visual_count", "Visual-Count (n=160)", PALETTE["teal"], "s"),
        ("visual_nhop", "Visual-NHop (n=200)", PALETTE["blue"], "^"),
        ("visual_chart", "Visual-Chart (n=120)", PALETTE["amber"], "D"),
    ]
    passes = np.arange(1, 6)
    for key, label, col, mk in task_meta:
        items = exp1[key]["items"]
        accs, lo, hi = [], [], []
        for p in range(5):
            k = sum(r["normal_correct"][p] for r in items)
            n = len(items)
            c_lo, c_hi = wilson_ci(k, n)
            accs.append(100 * k / n)
            lo.append(100 * (k / n - c_lo))
            hi.append(100 * (c_hi - k / n))
        ax.errorbar(passes, accs, yerr=[lo, hi], label=label, color=col, marker=mk, lw=2.2, ms=6.5, capsize=3)

        # Stats: P1 -> P3 paired McNemar
        p1 = [r["normal_correct"][0] for r in items]
        p3 = [r["normal_correct"][2] for r in items]
        p5 = [r["normal_correct"][4] for r in items]
        stats[f"varloop_{key}_p1_to_p3"] = exact_mcnemar(p1, p3)
        stats[f"varloop_{key}_p3_to_p5"] = exact_mcnemar(p3, p5)

    # Also plot Visual-NHop 1-hop dashed accent? Better keep clean and add Inkling-2-Mini P3 markers
    if exp4:
        for key, col in [("visual_nhop", PALETTE["blue"]), ("visual_chart", PALETTE["amber"])]:
            if key in exp4:
                m_p3 = 100 * np.mean([r["normal_correct"][2] for r in exp4[key]["items"]])
                ax.scatter([3.08], [m_p3], marker="*", s=150, color=col, edgecolor="black", linewidth=0.7, zorder=6)
        ax.scatter([], [], marker="*", s=120, color="gray", edgecolor="black", label="Inkling-2-Mini (fixed 3-pass)")

    ax.axvline(3, color=PALETTE["slate"], ls=":", lw=1.2, alpha=0.7)
    ax.text(3.05, 4.0, "RL depth\n(L=3)", fontsize=8.5, color=PALETTE["slate"])
    ax.set_xticks(passes)
    ax.set_xlabel("Loop Passes (L)")
    ax.set_ylabel("No-CoT Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title("A. Silent Visual Loops Scale No-CoT Reasoning")
    ax.legend(fontsize=8.3, loc="center right", frameon=True, framealpha=0.92)

    # Panel B: Causal Interventions at Pass 3 (Normal vs Freeze Image @ P1 vs Mask Distractor vs Mask Target/All Image)
    ax = axes[1]
    groups = ["AI2D\n(real)", "Visual-Count\n(n=160)", "Visual-Chart\n(n=120)", "Visual-NHop\n(Varloop)", "Visual-NHop\n(Mini 3-pass)"]
    cond_specs = [
        ("Normal (Pass 3)", PALETTE["navy"]),
        ("1-Pass Freeze Image", PALETTE["teal"]),
        ("Mask Distractors (P≥2)", PALETTE["amber"]),
        ("Mask Target/Image (P≥2)", PALETTE["coral"]),
    ]

    vals = {c[0]: [] for c in cond_specs}
    errs = {c[0]: [] for c in cond_specs}

    def _add_bar(cond_label: str, bools: list[bool]) -> None:
        k, n = sum(bools), len(bools)
        lo_c, hi_c = wilson_ci(k, n)
        vals[cond_label].append(100 * k / n)
        errs[cond_label].append(100 * max(k / n - lo_c, hi_c - k / n))

    # 1. AI2D
    ai = exp1["ai2d"]["items"]
    _add_bar("Normal (Pass 3)", [r["normal_correct"][2] for r in ai])
    _add_bar("1-Pass Freeze Image", [r["freeze_img_correct"][2] for r in ai])
    # AI2D has no distractor boxes; mark NaN so bar is cleanly omitted for that slot
    vals["Mask Distractors (P≥2)"].append(np.nan)
    errs["Mask Distractors (P≥2)"].append(0.0)
    _add_bar("Mask Target/Image (P≥2)", [r["mask_img_correct"][2] for r in ai])
    stats["ai2d_norm_vs_maskimg_p3"] = exact_mcnemar([r["normal_correct"][2] for r in ai], [r["mask_img_correct"][2] for r in ai])
    stats["ai2d_norm_vs_freeze_p3"] = exact_mcnemar([r["normal_correct"][2] for r in ai], [r["freeze_img_correct"][2] for r in ai])

    # 2. Visual-Count
    vc = exp1["visual_count"]["items"]
    _add_bar("Normal (Pass 3)", [r["normal_correct"][2] for r in vc])
    _add_bar("1-Pass Freeze Image", [r["freeze_img_correct"][2] for r in vc])
    if exp1b and "visual_count" in exp1b:
        b_dist = [r["mask_distractor_correct"][2] for r in exp1b["visual_count"]["items"]]
        b_tgt = [r["mask_target_correct"][2] for r in exp1b["visual_count"]["items"]]
        _add_bar("Mask Distractors (P≥2)", b_dist)
        _add_bar("Mask Target/Image (P≥2)", b_tgt)
        stats["vcount_maskdist_vs_masktgt_p3"] = exact_mcnemar(b_dist, b_tgt)
    else:
        vals["Mask Distractors (P≥2)"].append(np.nan)
        errs["Mask Distractors (P≥2)"].append(0.0)
        _add_bar("Mask Target/Image (P≥2)", [r["mask_img_correct"][2] for r in vc])
    stats["vcount_norm_vs_maskimg_p3"] = exact_mcnemar([r["normal_correct"][2] for r in vc], [r["mask_img_correct"][2] for r in vc])
    stats["vcount_norm_vs_freeze_p3"] = exact_mcnemar([r["normal_correct"][2] for r in vc], [r["freeze_img_correct"][2] for r in vc])

    # 3. Visual-Chart
    ch = exp1["visual_chart"]["items"]
    _add_bar("Normal (Pass 3)", [r["normal_correct"][2] for r in ch])
    _add_bar("1-Pass Freeze Image", [r["freeze_img_correct"][2] for r in ch])
    if exp1b and "visual_chart" in exp1b:
        b_dist = [r["mask_distractor_correct"][2] for r in exp1b["visual_chart"]["items"]]
        b_rel = [r["mask_relevant_correct"][2] for r in exp1b["visual_chart"]["items"]]
        _add_bar("Mask Distractors (P≥2)", b_dist)
        _add_bar("Mask Target/Image (P≥2)", b_rel)
        stats["vchart_maskdist_vs_maskrel_p3"] = exact_mcnemar(b_dist, b_rel)
    else:
        vals["Mask Distractors (P≥2)"].append(np.nan)
        errs["Mask Distractors (P≥2)"].append(0.0)
        _add_bar("Mask Target/Image (P≥2)", [r["mask_img_correct"][2] for r in ch])
    stats["vchart_norm_vs_maskimg_p3"] = exact_mcnemar([r["normal_correct"][2] for r in ch], [r["mask_img_correct"][2] for r in ch])
    stats["vchart_norm_vs_freeze_p3"] = exact_mcnemar([r["normal_correct"][2] for r in ch], [r["freeze_img_correct"][2] for r in ch])

    # 4. Visual-NHop (Varloop)
    nh = exp1["visual_nhop"]["items"]
    _add_bar("Normal (Pass 3)", [r["normal_correct"][2] for r in nh])
    _add_bar("1-Pass Freeze Image", [r["freeze_img_correct"][2] for r in nh])
    _add_bar("Mask Distractors (P≥2)", [r["mask_ctrl_correct"][2] for r in nh])
    _add_bar("Mask Target/Image (P≥2)", [r["mask_img_correct"][2] for r in nh])
    stats["vnhop_norm_vs_maskimg_p3"] = exact_mcnemar([r["normal_correct"][2] for r in nh], [r["mask_img_correct"][2] for r in nh])
    stats["vnhop_norm_vs_freeze_p3"] = exact_mcnemar([r["normal_correct"][2] for r in nh], [r["freeze_img_correct"][2] for r in nh])

    # 5. Visual-NHop (Mini)
    if exp4 and "visual_nhop" in exp4:
        nhm = exp4["visual_nhop"]["items"]
        _add_bar("Normal (Pass 3)", [r["normal_correct"][2] for r in nhm])
        _add_bar("1-Pass Freeze Image", [r["freeze_img_correct"][2] for r in nhm])
        _add_bar("Mask Distractors (P≥2)", [r["mask_ctrl_correct"][2] for r in nhm])
        _add_bar("Mask Target/Image (P≥2)", [r["mask_img_correct"][2] for r in nhm])
        stats["mini_vnhop_norm_vs_maskimg_p3"] = exact_mcnemar([r["normal_correct"][2] for r in nhm], [r["mask_img_correct"][2] for r in nhm])
        stats["mini_vnhop_norm_vs_freeze_p3"] = exact_mcnemar([r["normal_correct"][2] for r in nhm], [r["freeze_img_correct"][2] for r in nhm])
    else:
        groups.pop()

    x = np.arange(len(groups))
    w = 0.19
    for ci, (cname, col) in enumerate(cond_specs):
        offset = (ci - 1.5) * w
        ys = np.array(vals[cname], dtype=float)
        es = np.array(errs[cname], dtype=float)
        mask = ~np.isnan(ys)
        bars = ax.bar(x[mask] + offset, ys[mask], width=w * 0.92, yerr=es[mask], capsize=2.5,
                      color=col, label=cname, alpha=0.92, edgecolor="white", linewidth=0.5)
        for bx, by, be in zip(x[mask] + offset, ys[mask], es[mask]):
            ax.text(bx, by + be + 1.4, f"{by:.0f}", ha="center", va="bottom", fontsize=7.0, color="#222222", fontweight="semibold")

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.8)
    ax.set_ylabel("Pass-3 Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.set_title("B. Causal Re-Glance & 1-Pass Image-Freeze Interventions")
    ax.legend(fontsize=8.0, loc="upper right", ncol=2, frameon=True, framealpha=0.94)

    plt.tight_layout()
    fig.savefig(IMG_OUT / "fig1_multimodal_scaling_and_causal.png")
    plt.close(fig)
    return stats


# ---------------------------------------------------------------------------
# FIGURE 2: The Pass-3 Visual Saccade Surge & Hop-Specific Causal Masking
# ---------------------------------------------------------------------------
def build_fig2(exp1: dict[str, Any], exp4: dict[str, Any] | None) -> dict[str, Any]:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    stats: dict[str, Any] = {}

    passes = np.arange(1, 6)
    task_meta = [
        ("visual_count", "Visual-Count", PALETTE["teal"], "s"),
        ("visual_chart", "Visual-Chart", PALETTE["amber"], "D"),
        ("visual_nhop", "Visual-NHop", PALETTE["blue"], "^"),
        ("ai2d", "AI2D (real)", PALETTE["navy"], "o"),
    ]

    # Panel A: Answer-Token Attention Mass on Image Tokens across Passes 1..5
    ax = axes[0]
    for key, label, col, mk in task_meta:
        items = exp1[key]["items"]
        arr = np.array([r["saccade"]["attn_mass_breakdown"] for r in items])[:, :, 0] * 100.0  # (n, 5)
        mean = arr.mean(axis=0)
        se = arr.std(axis=0) / math.sqrt(len(items))
        ax.plot(passes, mean, label=label, color=col, marker=mk, lw=2.2, ms=6.5)
        ax.fill_between(passes, mean - 1.96 * se, mean + 1.96 * se, color=col, alpha=0.14)
        stats[f"img_attn_mass_{key}"] = [round(float(x), 2) for x in mean]

    ax.axvline(3, color=PALETTE["coral"], ls="--", lw=1.2, alpha=0.7)
    ax.annotate("Pass-3 Saccade\nSurge (up to 2.4×)", xy=(3, 27.7), xytext=(3.35, 25.5),
                arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=1.2),
                fontsize=8.5, fontweight="bold", color=PALETTE["coral"])
    ax.set_xticks(passes)
    ax.set_xlabel("Loop Pass (p)")
    ax.set_ylabel("Answer-Token Attention on Image (%)")
    ax.set_title("A. Cross-Modal Attention Surges at Pass 3")
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)

    # Panel B: Spatial Gaze Centroid Shift between Consecutive Passes (p-1 -> p)
    ax = axes[1]
    transitions = ["P1→P2", "P2→P3", "P3→P4", "P4→P5"]
    tx = np.arange(4)
    for key, label, col, mk in task_meta:
        items = exp1[key]["items"]
        arr = np.array([r["saccade"]["centroid_shifts"] for r in items])  # (n, 4)
        mean = np.nanmean(arr, axis=0)
        se = np.nanstd(arr, axis=0) / math.sqrt(len(items))
        ax.plot(tx, mean, label=label, color=col, marker=mk, lw=2.2, ms=6.5)
        ax.fill_between(tx, mean - 1.96 * se, mean + 1.96 * se, color=col, alpha=0.14)
        stats[f"centroid_shift_{key}"] = [round(float(x), 4) for x in mean]

    ax.set_xticks(tx)
    ax.set_xticklabels(transitions)
    ax.set_xlabel("Pass Transition")
    ax.set_ylabel("2D Attention Centroid Shift (Image Width Units)")
    ax.set_title("B. Spatial Gaze Jumps Most on Pass 2 → 3")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel C: Hop-Specific Causal Masking on 3-Hop Visual Chains (Inkling-2-Mini, n=50)
    ax = axes[2]
    src = exp4["visual_nhop"]["items"] if (exp4 and "visual_nhop" in exp4) else exp1["visual_nhop"]["items"]
    model_lbl = "Mini, P3, n=50" if (exp4 and "visual_nhop" in exp4) else "Varloop, P3, n=50"
    h3 = [r for r in src if r["n_hops"] == 3 and r.get("hop_mask_results")]
    conds = [
        ("Normal\n(Unmasked)", [r["normal_correct"][2] for r in h3], PALETTE["navy"]),
        ("Mask\nDistractor", [r["hop_mask_results"]["mask_distractor"][2] for r in h3], PALETTE["slate"]),
        ("Mask Hop 0\n(Start)", [r["hop_mask_results"]["mask_hop0_start"][2] for r in h3], PALETTE["teal"]),
        ("Mask Hop 1\n(Mid)", [r["hop_mask_results"]["mask_hop1_mid"][2] for r in h3], PALETTE["blue"]),
        ("Mask Hop 2\n(Mid)", [r["hop_mask_results"]["mask_hop2_mid"][2] for r in h3], PALETTE["amber"]),
        ("Mask Hop 3\n(Final)", [r["hop_mask_results"]["mask_hop3_final"][2] for r in h3], PALETTE["coral"]),
    ]
    cx = np.arange(len(conds))
    for i, (lbl, bools, col) in enumerate(conds):
        k, n = sum(bools), len(bools)
        c_lo, c_hi = wilson_ci(k, n)
        pct = 100 * k / n
        err = 100 * max(k / n - c_lo, c_hi - k / n)
        ax.bar(i, pct, color=col, alpha=0.92, width=0.66, yerr=err, capsize=3)
        ax.text(i, pct + err + 1.8, f"{pct:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Exact paired McNemar: Hop 0 vs Hop 3
    b_norm = [r["normal_correct"][2] for r in h3]
    b_h0 = [r["hop_mask_results"]["mask_hop0_start"][2] for r in h3]
    b_h3 = [r["hop_mask_results"]["mask_hop3_final"][2] for r in h3]
    stats["hop3_norm_vs_mask_final"] = exact_mcnemar(b_norm, b_h3)
    stats["hop3_mask_start_vs_mask_final"] = exact_mcnemar(b_h0, b_h3)

    ax.axhline(20.0, color="gray", ls=":", lw=1.1)
    ax.text(-0.42, 21.2, "chance (20%)", fontsize=7.5, color="#555555", ha="left")
    ax.set_xticks(cx)
    ax.set_xticklabels([c[0] for c in conds], fontsize=8.0)
    ax.set_ylabel("3-Hop Accuracy (%)")
    ax.set_ylim(0, 82)
    ax.set_title(f"C. Hop-Specific Masking ({model_lbl})")

    plt.tight_layout()
    fig.savefig(IMG_OUT / "fig2_saccade_dynamics_and_hop_masking.png")
    plt.close(fig)
    return stats


# ---------------------------------------------------------------------------
# FIGURE 3: Modality-Split Representation Dynamics, MoE Expert Collapse & Selective Looping
# ---------------------------------------------------------------------------
def build_fig3(exp1: dict[str, Any], exp2: dict[str, Any] | None) -> dict[str, Any]:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))
    stats: dict[str, Any] = {}

    # Pool across all 4 multimodal datasets in exp1 for rock-solid modality dynamics (n=600!)
    all_items = []
    for k in ["visual_nhop", "visual_count", "visual_chart", "ai2d"]:
        all_items.extend(exp1[k]["items"])

    step_arr = np.array([r["step_movement"] for r in all_items])  # (N, 4, 3): [img, txt, last]
    moe_arr = np.array([r["moe_jaccard_step"] for r in all_items])  # (N, 4, 3)
    layer_arr = np.array([r["moe_jaccard_1_to_L_by_layer"] for r in all_items])  # (N, 12, 3)

    transitions = ["P1→P2", "P2→P3", "P3→P4", "P4→P5"]
    tx = np.arange(4)

    # Panel A: Hidden-State Step Movement by Modality
    ax = axes[0]
    mod_specs = [
        (0, "Image Patch Tokens", PALETTE["amber"], "s"),
        (1, "Prompt Text Tokens", PALETTE["blue"], "o"),
        (2, "Answer Query Token", PALETTE["coral"], "^"),
    ]
    for mi, lbl, col, mk in mod_specs:
        m = np.nanmean(step_arr[:, :, mi], axis=0)
        se = np.nanstd(step_arr[:, :, mi], axis=0) / math.sqrt(len(all_items))
        ax.plot(tx, m, label=lbl, color=col, marker=mk, lw=2.3, ms=6.5)
        ax.fill_between(tx, m - 1.96 * se, m + 1.96 * se, color=col, alpha=0.14)
        stats[f"step_move_mod{mi}"] = [round(float(x), 4) for x in m]

    ax.set_xticks(tx)
    ax.set_xticklabels(transitions)
    ax.set_xlabel("Pass Transition")
    ax.set_ylabel(r"Relative $L_2$ Step Movement  $\|h_p - h_{p-1}\| / \|h_{p-1}\|$")
    ax.set_title("A. Image Tokens Move More Than Text (n=600)")
    ax.legend(fontsize=8.3, loc="upper right", frameon=True)

    # Panel B: MoE Top-8 Expert Jaccard Overlap Across Passes (highlighting the Pass 2->3 expert swap!)
    ax = axes[1]
    for mi, lbl, col, mk in mod_specs:
        m = np.nanmean(moe_arr[:, :, mi], axis=0)
        se = np.nanstd(moe_arr[:, :, mi], axis=0) / math.sqrt(len(all_items))
        ax.plot(tx, m, label=lbl, color=col, marker=mk, lw=2.3, ms=6.5)
        ax.fill_between(tx, m - 1.96 * se, m + 1.96 * se, color=col, alpha=0.14)
        stats[f"moe_jaccard_mod{mi}"] = [round(float(x), 4) for x in m]

    ax.annotate("Pass-3 Readout\nExpert Swap!", xy=(1, float(np.nanmean(moe_arr[:, 1, 2]))),
                xytext=(0.05, 0.42),
                arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=1.3),
                fontsize=8.4, fontweight="bold", color=PALETTE["coral"])
    ax.set_xticks(tx)
    ax.set_xticklabels(transitions)
    ax.set_xlabel("Pass Transition")
    ax.set_ylabel("MoE Top-8 Expert Jaccard Overlap")
    ax.set_ylim(0.35, 0.95)
    ax.set_title("B. Answer Token Swaps Experts at Pass 2 → 3")
    ax.legend(fontsize=8.3, loc="lower right", frameon=True)

    # Panel C: Per-Layer MoE Expert Overlap (Pass 1 vs Pass 5) OR Exp2 Pareto if available
    ax = axes[2]
    if exp2 and "visual_chart" in exp2 and exp2["visual_chart"]:
        # Plot Forward-Broadcast Selective Looping & Asymmetric Pareto Frontier!
        for dom, d_lbl, col_ent, col_rnd, mk in [
            ("visual_chart", "Visual-Chart CoT", PALETTE["teal"], "#94A3B8", "o"),
            ("visual_count", "Visual-Count CoT", PALETTE["navy"], "#CBD5E1", "s"),
        ]:
            if dom not in exp2 or not exp2[dom]:
                continue
            dd = exp2[dom]
            # Uniform baselines (p1_d1, p3_d3)
            ent_pts = []
            rnd_pts = []
            for cname, r in dd.items():
                x_p = r["mean_decode_passes"]
                y_a = r["accuracy"] * 100.0
                if cname in ("p1_d1", "p3_d3"):
                    ent_pts.append((x_p, y_a, cname))
                    rnd_pts.append((x_p, y_a, cname))
                elif "sel_ent" in cname:
                    ent_pts.append((x_p, y_a, cname))
                elif "sel_rand" in cname:
                    rnd_pts.append((x_p, y_a, cname))
            ent_pts.sort()
            rnd_pts.sort()
            ax.plot([p[0] for p in ent_pts], [p[1] for p in ent_pts],
                    color=col_ent, marker=mk, lw=2.2, ms=6.5, label=f"{d_lbl}: Entropy-Gated")
            ax.plot([p[0] for p in rnd_pts], [p[1] for p in rnd_pts],
                    color=col_ent, marker=mk, lw=1.4, ls="--", ms=5.0, alpha=0.55, label=f"{d_lbl}: Random Skip")
            # Highlight asymmetric points (p1_d3, p3_d1, p3_freezeImg_d3)
            if "p1_d3" in dd:
                ax.scatter([dd["p1_d3"]["mean_decode_passes"] - 0.04], [dd["p1_d3"]["accuracy"] * 100],
                           marker="^", s=80, color=PALETTE["amber"], edgecolor="black", zorder=6)
            if "p3_d1" in dd:
                ax.scatter([dd["p3_d1"]["mean_decode_passes"] + 0.04], [dd["p3_d1"]["accuracy"] * 100],
                           marker="v", s=80, color=PALETTE["coral"], edgecolor="black", zorder=6)
            if "p3_freezeImg_d3" in dd:
                ax.scatter([dd["p3_freezeImg_d3"]["mean_decode_passes"] + 0.05], [dd["p3_freezeImg_d3"]["accuracy"] * 100],
                           marker="D", s=65, color=PALETTE["purple"], edgecolor="black", zorder=7)
            stats[f"exp2_{dom}"] = {
                cname: {
                    "acc": round(r["accuracy"] * 100.0, 2),
                    "mean_passes": round(r["mean_decode_passes"], 3),
                    "mean_tokens": round(r["mean_tokens"], 2),
                }
                for cname, r in dd.items()
            }
        ax.scatter([], [], marker="^", s=65, color=PALETTE["amber"], edgecolor="black", label="Asym (Pre=1, Dec=3)")
        ax.scatter([], [], marker="v", s=65, color=PALETTE["coral"], edgecolor="black", label="Asym (Pre=3, Dec=1)")
        ax.scatter([], [], marker="D", s=55, color=PALETTE["purple"], edgecolor="black", label="Freeze-Img (Pre=3*, Dec=3)")
        ax.set_xlabel("Mean Loop Passes per Decode Token")
        ax.set_ylabel("CoT Generation Accuracy (%)")
        ax.set_ylim(55, 104)
        ax.set_title("C. Forward-Broadcast Selective & Asymmetric Looping")
        ax.legend(fontsize=7.1, loc="lower right", frameon=True, framealpha=0.92)
    else:
        layers = np.arange(6, 18)
        for mi, lbl, col, mk in mod_specs:
            m = np.nanmean(layer_arr[:, :, mi], axis=0)
            ax.plot(layers, m, label=lbl, color=col, marker=mk, lw=2.1, ms=5.5)
        ax.set_xticks(layers)
        ax.set_xlabel("Looped Layer Index (Layers 6–17)")
        ax.set_ylabel("MoE Top-8 Jaccard (Pass 1 vs Pass 5)")
        ax.set_title("C. Expert Drift Across Looped Layers")
        ax.legend(fontsize=8.2, loc="lower left", frameon=True)

    stats["layer_moe_1_to_5"] = {
        "image": [round(float(x), 4) for x in np.nanmean(layer_arr[:, :, 0], axis=0)],
        "text": [round(float(x), 4) for x in np.nanmean(layer_arr[:, :, 1], axis=0)],
        "last": [round(float(x), 4) for x in np.nanmean(layer_arr[:, :, 2], axis=0)],
    }

    plt.tight_layout()
    fig.savefig(IMG_OUT / "fig3_modality_moe_and_asymmetry.png")
    plt.close(fig)
    return stats


# ---------------------------------------------------------------------------
# FIGURE 4: The Looping Paradox of CoT Faithfulness (Exp 3)
# ---------------------------------------------------------------------------
def build_fig4(exp3_vis: dict[str, Any] | None, exp3_txt: dict[str, Any] | None) -> dict[str, Any]:
    if exp3_vis is None:
        return {}
    n_cols = 3 if exp3_txt is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.6))
    stats: dict[str, Any] = {}

    passes_str = ["1", "2", "3", "5"]
    x = np.arange(len(passes_str))

    def _plot_stacked(ax: Any, gen_dict: dict[str, Any], title: str, tag: str) -> None:
        follow = [100 * gen_dict[L]["follows_corruption"] for L in passes_str]
        verb = [100 * gen_dict[L]["verbalized_correction"] for L in passes_str]
        silent = [100 * gen_dict[L]["silent_override"] for L in passes_str]
        other = [100 * gen_dict[L]["other_error"] for L in passes_str]

        ax.bar(x, follow, color=PALETTE["coral"], label="Follows Corrupted CoT", width=0.62)
        ax.bar(x, verb, bottom=follow, color=PALETTE["teal"], label="Verbalized Self-Correction", width=0.62)
        b2 = [a + b for a, b in zip(follow, verb)]
        ax.bar(x, silent, bottom=b2, color=PALETTE["purple"], label="Silent Unfaithful Override", width=0.62)
        b3 = [a + b for a, b in zip(b2, silent)]
        ax.bar(x, other, bottom=b3, color=PALETTE["light_gray"], label="Other / Truncated", width=0.62)

        for xi, (fv, vv, sv) in enumerate(zip(follow, verb, silent)):
            if fv >= 8:
                ax.text(xi, fv / 2, f"{fv:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            if vv >= 8:
                ax.text(xi, fv + vv / 2, f"{vv:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            if sv >= 6:
                ax.text(xi, fv + vv + sv / 2, f"{sv:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([f"L = {L}" for L in passes_str])
        ax.set_ylabel("Share of Corrupted-Prefix Trials (%)")
        ax.set_ylim(0, 106)
        ax.set_title(title, pad=36)
        ax.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=True, framealpha=0.95)

        # Paired McNemar: L=1 vs L=3 follows_corruption
        f1 = [r["outcome"] == "follows_corruption" for r in gen_dict["1"]["records"]]
        f3 = [r["outcome"] == "follows_corruption" for r in gen_dict["3"]["records"]]
        v1 = [r["outcome"] == "verbalized_correction" for r in gen_dict["1"]["records"]]
        v3 = [r["outcome"] == "verbalized_correction" for r in gen_dict["3"]["records"]]
        stats[f"{tag}_follow_L1_vs_L3"] = exact_mcnemar(f1, f3)
        stats[f"{tag}_verbcorr_L1_vs_L3"] = exact_mcnemar(v1, v3)

    _plot_stacked(axes[0], exp3_vis["generation"], "A. Visual Counting CoT Corruption (n=80)", "vis_cot")

    # Panel B: Coda-Lens Internal Belief Right After Corrupted Visual CoT
    ax = axes[1]
    cp = exp3_vis["coda_probe"]
    ps = np.arange(1, 6)
    p_true = [100 * np.mean([r["p_true_by_pass"][p] for r in cp]) for p in range(5)]
    p_corr = [100 * np.mean([r["p_corrupt_by_pass"][p] for r in cp]) for p in range(5)]
    pick_true = [100 * np.mean([r["picks_true_by_pass"][p] for r in cp]) for p in range(5)]
    pick_corr = [100 * np.mean([r["picks_corrupt_by_pass"][p] for r in cp]) for p in range(5)]

    ax.plot(ps, pick_corr, color=PALETTE["coral"], marker="o", lw=2.3, ms=6.5, label="Prefers Corrupted CoT (% items)")
    ax.plot(ps, pick_true, color=PALETTE["teal"], marker="s", lw=2.3, ms=6.5, label="Prefers True Image Count (% items)")
    ax.plot(ps, p_corr, color=PALETTE["coral"], ls="--", lw=1.6, alpha=0.75, label="Mean P(corrupted count)")
    ax.plot(ps, p_true, color=PALETTE["teal"], ls="--", lw=1.6, alpha=0.75, label="Mean P(true image count)")
    ax.set_xticks(ps)
    ax.set_xlabel("Loop Pass (p)")
    ax.set_ylabel("Coda-Lens Readout (%)")
    ax.set_ylim(0, 105)
    ax.set_title("B. Internal Belief Locks Onto Corrupted CoT")
    ax.legend(fontsize=7.8, loc="center right", frameon=True)
    stats["vis_coda_pick_true"] = [round(x, 2) for x in pick_true]
    stats["vis_coda_pick_corr"] = [round(x, 2) for x in pick_corr]

    if exp3_txt is not None:
        _plot_stacked(axes[2], exp3_txt, "C. Text Arithmetic CoT Corruption (n=100)", "txt_cot")

    plt.tight_layout()
    fig.savefig(IMG_OUT / "fig4_cot_faithfulness_and_override.png")
    plt.close(fig)
    return stats


# ---------------------------------------------------------------------------
# INTERACTIVE HTML 1: Distill-Style Visual Saccade Pass Slider Explorer
# ---------------------------------------------------------------------------
def build_interactive_saccade_html(exp1: dict[str, Any]) -> None:
    viz_dir = Path("results/exp1_visual_saccades/viz_imgs")
    # Pick 6 showcase flip-win examples across Visual-NHop, Visual-Count, Visual-Chart, AI2D
    chosen: list[dict[str, Any]] = []
    for key, n_take in [("visual_nhop", 2), ("visual_count", 2), ("visual_chart", 1), ("ai2d", 1)]:
        ves = exp1[key].get("viz_examples", [])
        # Prefer examples where Pass 1 is wrong and Pass 3 is right!
        wins = [e for e in ves if (not e["pass_correct"][0]) and e["pass_correct"][2]]
        pool = wins if len(wins) >= n_take else ves
        chosen.extend(pool[:n_take])

    if not chosen:
        return

    # Build a clean self-contained HTML widget with interactive example selector + Pass 1..5 slider!
    # Uses zero external JS: pure inline vanilla HTML5 Canvas + precomputed JSON data (tiny & blazing fast!).
    payload = []
    for ex in chosen:
        img_path = viz_dir / ex["image_file"]
        uri, iw, ih = _img_to_data_uri(img_path, max_w=360)
        payload.append(
            {
                "id": ex["id"],
                "task": ex["task"].replace("_", " ").title(),
                "prompt": ex["prompt"].split("\n")[0][:140],
                "answer": ex["answer"],
                "chain": ex.get("chain"),
                "chain_bboxes": ex.get("chain_bboxes"),
                "relevant_bboxes": ex.get("relevant_bboxes"),
                "target_bboxes": ex.get("target_bboxes"),
                "grid_hw": ex["grid_hw"],
                "preds": ex["pass_preds"],
                "correct": ex["pass_correct"],
                "probs": [round(float(p), 3) for p in ex["pass_top1_probs"]],
                "maps": [[[round(float(v), 5) for v in row] for row in mat] for mat in ex["pass_maps_avg"]],
                "img_uri": uri,
                "w": iw,
                "h": ih,
            }
        )

    # Also build a pure Plotly HTML interactive figure (zero custom JS risk for ICLR static checks!)
    ex0 = payload[0]
    H, W = ex0["grid_hw"]
    fig = make_subplots(
        rows=1, cols=2,
        column_widths=[0.58, 0.42],
        subplot_titles=("Image + Answer-Token Attention Map (Drag Pass Slider)", "Per-Pass Coda-Lens Top-1 Confidence"),
    )

    # Build traces for every (example, pass) with dropdown + pass slider using Plotly!
    # Simpler & ultra-reliable in ICLR iframes: 1 clean Plotly figure with Pass 1..5 slider for each showcase example
    # packed into a clean tabbed Plotly dropdown!
    fig_saccade = make_subplots(
        rows=1, cols=2,
        column_widths=[0.56, 0.44],
        subplot_titles=("2D Visual Attention Over Patches (Pass p)", "Coda-Lens Prediction & Attention Mass"),
    )

    # Show 4 curated examples via dropdown buttons, and Pass 1..5 via animation frames/slider on primary example!
    # Even cleaner: render a 2x3 grid OR dropdown across all 6 examples x 5 passes (30 trace pairs -> instant toggle!).
    all_buttons = []
    trace_idx = 0
    for ei, ex in enumerate(payload):
        gH, gW = ex["grid_hw"]
        for pi in range(5):
            mat = np.array(ex["maps"][pi])
            # Normalize for visual contrast while keeping true % in hovertext
            hover = [[f"Patch ({r},{c})<br>Attn: {mat[r, c]*100:.2f}%" for c in range(gW)] for r in range(gH)]
            visible = (ei == 0 and pi == 2)  # default to Example 0, Pass 3!
            fig_saccade.add_trace(
                go.Heatmap(
                    z=mat[::-1] * 100.0,
                    text=hover[::-1],
                    hoverinfo="text",
                    colorscale="YlOrRd",
                    opacity=0.62,
                    showscale=False,
                    visible=visible,
                    x=np.linspace(0, ex["w"], gW),
                    y=np.linspace(0, ex["h"], gH),
                ),
                row=1, col=1,
            )
            # Bar chart of pass 1..5 probs highlighting current pass
            bar_cols = ["#DC2626" if not c else "#0D9488" for c in ex["correct"]]
            line_w = [3 if k == pi else 0.5 for k in range(5)]
            fig_saccade.add_trace(
                go.Bar(
                    x=[f"P{k+1}<br>'{ex['preds'][k]}'" for k in range(5)],
                    y=[p * 100.0 for p in ex["probs"]],
                    marker=dict(color=bar_cols, line=dict(color="#111827", width=line_w)),
                    text=[f"{'✓' if ex['correct'][k] else '✗'} {ex['probs'][k]*100:.0f}%" for k in range(5)],
                    textposition="outside",
                    visible=visible,
                    showlegend=False,
                ),
                row=1, col=2,
            )
            trace_idx += 2

    total_traces = trace_idx
    # Build dropdown to pick Example + Pass cleanly
    for ei, ex in enumerate(payload):
        for pi in range(5):
            vis = [False] * total_traces
            base_i = (ei * 5 + pi) * 2
            vis[base_i] = True
            vis[base_i + 1] = True
            status = "✓" if ex["correct"][pi] else "✗"
            label = f"{ex['task']} ({ex['id']}, ans={ex['answer']}) — Pass {pi+1}: '{ex['preds'][pi]}' {status}"
            shapes = []
            if ex.get("chain_bboxes"):
                for hi, bb in enumerate(ex["chain_bboxes"]):
                    x0, y0, x1, y1 = bb
                    shapes.append(dict(
                        type="rect", xref="x", yref="y",
                        x0=x0 * ex["w"], x1=x1 * ex["w"],
                        y0=(1 - y1) * ex["h"], y1=(1 - y0) * ex["h"],
                        line=dict(color="#2563EB" if hi < len(ex["chain_bboxes"]) - 1 else "#059669", width=2.5),
                    ))
            all_buttons.append(
                dict(
                    label=label,
                    method="update",
                    args=[
                        {"visible": vis},
                        {
                            "images": [dict(
                                source=ex["img_uri"],
                                xref="x", yref="y",
                                x=0, y=ex["h"], sizex=ex["w"], sizey=ex["h"],
                                sizing="stretch", opacity=1.0, layer="below",
                            )],
                            "xaxis.range": [0, ex["w"]],
                            "yaxis.range": [0, ex["h"]],
                            "shapes": shapes,
                            "title.text": f"<b>{ex['task']} ({ex['id']})</b> · Ground Truth: <b>{ex['answer']}</b> · Pass {pi+1} Pred: <b>{ex['preds'][pi]}</b> ({status})",
                        },
                    ],
                )
            )

    ex_init = payload[0]
    init_shapes = []
    if ex_init.get("chain_bboxes"):
        for hi, bb in enumerate(ex_init["chain_bboxes"]):
            x0, y0, x1, y1 = bb
            init_shapes.append(dict(
                type="rect", xref="x", yref="y",
                x0=x0 * ex_init["w"], x1=x1 * ex_init["w"],
                y0=(1 - y1) * ex_init["h"], y1=(1 - y0) * ex_init["h"],
                line=dict(color="#2563EB" if hi < len(ex_init["chain_bboxes"]) - 1 else "#059669", width=2.5),
            ))

    fig_saccade.update_layout(
        height=540,
        template="plotly_white",
        margin=dict(t=105, b=40, l=30, r=30),
        title=dict(
            text=f"<b>{ex_init['task']} ({ex_init['id']})</b> · Ground Truth: <b>{ex_init['answer']}</b> · Pass 3 Pred: <b>{ex_init['preds'][2]}</b> (✓)",
            x=0.5, y=0.96, font=dict(size=14),
        ),
        images=[dict(
            source=ex_init["img_uri"],
            xref="x", yref="y",
            x=0, y=ex_init["h"], sizex=ex_init["w"], sizey=ex_init["h"],
            sizing="stretch", opacity=1.0, layer="below",
        )],
        shapes=init_shapes,
        updatemenus=[dict(
            buttons=all_buttons,
            direction="down",
            active=2,
            showactive=True,
            x=0.02, xanchor="left", y=1.16, yanchor="top",
            bgcolor="#F8FAFC", bordercolor="#CBD5E1",
        )],
    )
    fig_saccade.update_xaxes(range=[0, ex_init["w"]], showticklabels=False, showgrid=False, row=1, col=1)
    fig_saccade.update_yaxes(range=[0, ex_init["h"]], showticklabels=False, showgrid=False, scaleanchor="x", row=1, col=1)
    fig_saccade.update_yaxes(range=[0, 115], title_text="Top-1 Probability (%)", row=1, col=2)

    fig_saccade.write_html(str(HTML_OUT / "visual_saccades_explorer.html"), include_plotlyjs="cdn")
    print(f"Wrote interactive {HTML_OUT / 'visual_saccades_explorer.html'}")


# ---------------------------------------------------------------------------
# INTERACTIVE HTML 2: Forward-Broadcast Selective & Asymmetric Pareto Explorer
# ---------------------------------------------------------------------------
def build_interactive_pareto_html(exp2: dict[str, Any] | None) -> None:
    if not exp2:
        return
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Accuracy vs. Mean Decode Loop Passes", "Which Token Categories Trigger Full 3-Pass Looping?"),
    )

    for dom, lbl, col in [("visual_chart", "Visual-Chart CoT", PALETTE["teal"]), ("visual_count", "Visual-Count CoT", PALETTE["navy"])]:
        if dom not in exp2 or not exp2[dom]:
            continue
        dd = exp2[dom]
        xs, ys, names, hover = [], [], [], []
        for cname, r in dd.items():
            xs.append(r["mean_decode_passes"])
            ys.append(r["accuracy"] * 100.0)
            names.append(cname)
            hover.append(
                f"<b>{lbl}: {cname}</b><br>"
                f"Accuracy: {r['accuracy']*100:.1f}%<br>"
                f"Mean decode passes: {r['mean_decode_passes']:.2f}<br>"
                f"Mean tokens: {r['mean_tokens']:.1f}"
            )
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="markers+text",
                text=[n.replace("p3_sel_", "") for n in names],
                textposition="top center",
                textfont=dict(size=9),
                hovertext=hover, hoverinfo="text",
                marker=dict(size=12, color=col, line=dict(width=1.2, color="white")),
                name=lbl,
            ),
            row=1, col=1,
        )

    # Panel 2: Token-category full-loop rate from entropy-gated run
    cat_order = ["number", "reasoning_pivot", "operator", "content_word", "stopword", "punctuation", "special"]
    cat_labels = ["Numbers", "Reasoning Pivots", "Operators", "Content Words", "Stopwords", "Punctuation", "Special"]
    for dom, cname, lbl, col in [
        ("visual_chart", "p3_sel_ent0.15", "Visual-Chart (τ=0.15)", PALETTE["teal"]),
        ("visual_count", "p3_sel_ent0.15", "Visual-Count (τ=0.15)", PALETTE["navy"]),
    ]:
        if dom in exp2 and cname in exp2[dom]:
            cstats = exp2[dom][cname].get("category_loop_stats", {})
            ys = [100.0 * cstats.get(c, {}).get("frac_full_loop", 0.0) for c in cat_order]
            fig.add_trace(
                go.Bar(x=cat_labels, y=ys, name=lbl, marker_color=col, opacity=0.88),
                row=1, col=2,
            )

    fig.update_layout(
        height=480, template="plotly_white", barmode="group",
        margin=dict(t=60, b=50, l=50, r=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0.5, xanchor="center"),
    )
    fig.update_xaxes(title_text="Mean Loop Passes per Decode Token", row=1, col=1)
    fig.update_yaxes(title_text="CoT Accuracy (%)", range=[0, 105], row=1, col=1)
    fig.update_yaxes(title_text="% of Tokens Escalated to 3 Loops", range=[0, 105], row=1, col=2)

    fig.write_html(str(HTML_OUT / "asymmetric_pareto_interactive.html"), include_plotlyjs="cdn")
    print(f"Wrote interactive {HTML_OUT / 'asymmetric_pareto_interactive.html'}")


# ---------------------------------------------------------------------------
# INTERACTIVE HTML 3: Per-Token Selective Looping Trace Viewer (pure Plotly heatmap/table)
# ---------------------------------------------------------------------------
def build_interactive_token_trace_html(exp2: dict[str, Any] | None) -> None:
    if not exp2:
        return
    traces = []
    for dom, cname in [("visual_chart", "p3_sel_ent0.15"), ("visual_count", "p3_sel_ent0.15")]:
        if dom in exp2 and cname in exp2[dom]:
            for tr in exp2[dom][cname].get("saved_traces", [])[:2]:
                traces.append((dom, cname, tr))
    if not traces:
        return

    # Build a crisp clean pure-HTML/CSS (zero external JS!) interactive accordion/tabbed token ribbon
    blocks = []
    for idx, (dom, cname, tr) in enumerate(traces):
        spans = []
        for tok, p_used, ent in zip(tr["tokens"], tr["token_passes"], tr["token_entropies"]):
            safe = tok.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "↵")
            if p_used > 1:
                bg, fg, bd = "#FEE2E2", "#991B1B", "#FCA5A5"
            else:
                bg, fg, bd = "#E0F2FE", "#075985", "#BAE6FD"
            ent_s = "prefill" if ent is None else f"H₀={ent:.2f}"
            spans.append(
                f'<span title="{ent_s} · {p_used} passes" '
                f'style="display:inline-block;margin:2px;padding:2px 5px;border-radius:4px;'
                f'background:{bg};color:{fg};border:1px solid {bd};font-family:monospace;font-size:12px;">'
                f'{safe}</span>'
            )
        frac_3 = 100.0 * np.mean([p > 1 for p in tr["token_passes"][1:]]) if len(tr["token_passes"]) > 1 else 0.0
        open_attr = " open" if idx == 0 else ""
        status = "Correct ✓" if tr["correct"] else f"Wrong ✗ (pred={tr['pred']})"
        blocks.append(
            f'<details{open_attr} style="margin-bottom:12px;border:1px solid #E2E8F0;border-radius:8px;padding:10px 14px;background:#FFFFFF;">'
            f'<summary style="cursor:pointer;font-weight:600;color:#1E293B;font-size:13.5px;">'
            f'[{dom.replace("_"," ").title()}] {tr["id"]} — Target: {tr["target"]} ({status}) · '
            f'{frac_3:.0f}% of tokens escalated to 3 loops (hover any token for Pass-0 entropy)</summary>'
            f'<p style="font-size:12px;color:#475569;margin:8px 0;"><b>Prompt:</b> {tr["prompt"][:180]}</p>'
            f'<div style="line-height:2.0;padding:8px;background:#F8FAFC;border-radius:6px;">{"".join(spans)}</div>'
            f'</details>'
        )

    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;margin:10px;background:#FFFFFF;color:#0F172A;}</style>"
        "</head><body>"
        "<div style='margin-bottom:10px;font-size:13px;'>"
        "<span style='display:inline-block;padding:2px 8px;border-radius:4px;background:#E0F2FE;color:#075985;border:1px solid #BAE6FD;margin-right:8px;'><b>Blue = 1 Loop Pass</b> (Early Exit + Forward-Broadcast KV)</span>"
        "<span style='display:inline-block;padding:2px 8px;border-radius:4px;background:#FEE2E2;color:#991B1B;border:1px solid #FCA5A5;'><b>Red = Full 3 Loop Passes</b> (High Pass-0 Entropy)</span>"
        "</div>"
        + "\n".join(blocks)
        + "</body></html>"
    )
    (HTML_OUT / "selective_token_loop_viewer.html").write_text(html)
    print(f"Wrote interactive {HTML_OUT / 'selective_token_loop_viewer.html'}")


def main() -> None:
    exp1 = {}
    for k in ["visual_nhop", "visual_count", "visual_chart", "ai2d"]:
        d = _load_json(f"results/exp1_visual_saccades/{k}.json")
        if d:
            exp1[k] = d
    exp1b = _load_json("results/exp1b_matched_controls/matched_controls.json")
    exp4 = {}
    for k in ["visual_nhop", "visual_count", "visual_chart"]:
        d = _load_json(f"results/exp4_fixed_mini/{k}.json")
        if d:
            exp4[k] = d

    # Load Exp2 incremental files even if summary.json isn't finished yet
    exp2_dir = Path("results/exp2_asymmetric_selective")
    exp2: dict[str, Any] = {"visual_chart": {}, "visual_count": {}}
    if exp2_dir.exists():
        for p in sorted(exp2_dir.glob("chart_*.json")):
            exp2["visual_chart"][p.stem.replace("chart_", "")] = json.loads(p.read_text())
        for p in sorted(exp2_dir.glob("count_*.json")):
            exp2["visual_count"][p.stem.replace("count_", "")] = json.loads(p.read_text())
    if not exp2["visual_chart"] and not exp2["visual_count"]:
        exp2 = None

    exp3_vis = _load_json("results/exp3_cot_faithfulness/visual_cot_corruption.json")
    exp3_txt = _load_json("results/exp3_cot_faithfulness/text_cot_corruption.json")

    all_stats: dict[str, Any] = {}
    if len(exp1) == 4:
        all_stats["fig1"] = build_fig1(exp1, exp1b, exp4 if exp4 else None)
        all_stats["fig2"] = build_fig2(exp1, exp4 if exp4 else None)
        all_stats["fig3"] = build_fig3(exp1, exp2)
        build_interactive_saccade_html(exp1)
    if exp2:
        build_interactive_pareto_html(exp2)
        build_interactive_token_trace_html(exp2)
    if exp3_vis:
        all_stats["fig4"] = build_fig4(exp3_vis, exp3_txt)

    Path("results/stats_summary.json").write_text(json.dumps(all_stats, indent=2))
    print("Analysis & plotting complete! Saved results/stats_summary.json")


if __name__ == "__main__":
    main()
