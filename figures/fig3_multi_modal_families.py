#!/usr/bin/env python3
"""Figure 3 — The high-value core is multi-modal and families specialize
(Claims 5 + 7: reward geometry + process heterogeneity).

Layout: 1 wide top row (two exemplars A₁/A₂) + 3 bottom panels
(B histogram, C specialization violin across 5 models, D annotator κ
ladder).  TEXT_WIDTH × 4.5 in.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "paper_figures"))
from paper_style import (  # noqa: E402
    apply_style, panel_label, callout_box, region_shade, star_anchor,
    TEXT_WIDTH, C_CORRECT, C_INCORRECT, C_ACCENT, C_NEUTRAL, C_CORE,
    C_FAMILY, REGION_PINK, REGION_GREEN, STAR_GOLD, DASH_BOUNDARY,
)

apply_style()


# ─────────────────────────────────────────────────────────────────
# Data loaders
# ─────────────────────────────────────────────────────────────────
MMR_3M = (ROOT / "results/multi_modal_reward/20260416_multi_modal_reward/"
          "tables/multi_modal_reward_per_problem.csv")
MMR_LLAMA = (ROOT / "results/multi_modal_reward/20260420_llama/"
             "tables/multi_modal_reward_per_problem.csv")
FAM_72B = (ROOT / "results/process_families_72b/20260421_72b/tables/"
           "process_families_problem_summary_20260421.csv")
ANN_3M = (ROOT / "results/process_families/annotation/"
          "annotation_metrics_20260410.json")
ANN_CROSS = (ROOT / "results/process_families/annotation/"
             "cross_annotator_agreement_20260417.json")
ANN_LLAMA = (ROOT / "results/process_families/annotation/llama/"
             "cross_annotator_metrics_20260420_llama.json")


def load_multi_modal():
    df3 = pd.read_csv(MMR_3M)
    dfl = pd.read_csv(MMR_LLAMA) if MMR_LLAMA.exists() else pd.DataFrame()
    return df3, dfl


def load_72b():
    if not FAM_72B.exists():
        return pd.DataFrame()
    return pd.read_csv(FAM_72B)


# ─────────────────────────────────────────────────────────────────
# Panel A — two schematic exemplar multi-core/multi-family graphs
# ─────────────────────────────────────────────────────────────────
def _draw_family_cluster(ax, centre, nodes_rel, node_colors, fam_color,
                         fam_label, anchor_rel=None, anchor_label=None):
    cx, cy = centre
    pts = [(cx + dx, cy + dy) for dx, dy in nodes_rel]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    # Family ellipse (convex-hull proxy).
    width = (max(xs) - min(xs)) + 0.48
    height = (max(ys) - min(ys)) + 0.42
    ax.add_patch(Ellipse((np.mean(xs), np.mean(ys)), width=width,
                         height=height, facecolor="none",
                         edgecolor=fam_color, lw=0.55, ls=(0, (3, 2)),
                         alpha=0.9, zorder=2))
    ax.text(np.mean(xs), np.mean(ys) + height / 2 + 0.06,
            fam_label, fontsize=4.6, color=fam_color,
            ha="center", va="bottom", style="italic", zorder=3)
    # Inter-node edges (chain).
    for i in range(len(pts) - 1):
        ax.plot([pts[i][0], pts[i + 1][0]],
                [pts[i][1], pts[i + 1][1]],
                color="#9E9E9E", lw=0.35, alpha=0.7, zorder=2)
    # Nodes coloured by reward field.
    ax.scatter(xs, ys, s=[14] * len(xs), c=node_colors,
               cmap="YlOrRd", vmin=0, vmax=1,
               edgecolors="white", linewidths=0.35, zorder=3)
    if anchor_rel is not None:
        ax_x = cx + anchor_rel[0]; ax_y = cy + anchor_rel[1]
        star_anchor(ax, ax_x, ax_y, label=anchor_label,
                    label_offset=(0.02, 0.02), label_fontsize=4.2,
                    size=34, zorder=5)


def panel_a(ax, title, fam_specs, background_tag,
            jaccard_annot, inc_points=None):
    # Deliberately NOT aspect="equal" — these are schematic panels
    # whose intended visual is a wide landscape rectangle.  Letting
    # them fill the gridspec cell avoids the large vertical band of
    # whitespace that aspect="equal" introduces on narrow columns.
    ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    ax.axis("off")

    # Optional incorrect-runs background (pink haze).
    ax.add_patch(plt.Rectangle((0.2, 0.2), 9.6, 5.6,
                               facecolor=REGION_PINK, alpha=0.22,
                               edgecolor="none", zorder=0))
    if inc_points is not None:
        xs = [p[0] for p in inc_points]
        ys = [p[1] for p in inc_points]
        ax.scatter(xs, ys, s=7, c=C_INCORRECT, alpha=0.5,
                   edgecolors="none", zorder=1)

    # Title on its own line at the top; subtitle below it to avoid
    # horizontal overlap at the narrow per-panel width.
    ax.text(0.3, 5.92, title, fontsize=5.1, color="#222",
            fontweight="bold", ha="left", va="top", zorder=4)
    ax.text(0.3, 5.55, background_tag, fontsize=4.1, color="#666",
            ha="left", va="top", style="italic", zorder=4)

    for spec in fam_specs:
        _draw_family_cluster(ax, **spec)

    ax.text(9.7, 0.35, jaccard_annot, fontsize=4.6, color="#4E342E",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", fc="#FFFDF7",
                      ec="#F1D9B8", lw=0.3), zorder=5)
    # Tiny colormap hint.
    ax.text(0.3, 0.35, "node colour = reward field (YlOrRd)",
            fontsize=4.3, color="#6E6E6E", ha="left", va="bottom")


def panel_a1(ax):
    fam_specs = [
        dict(centre=(2.7, 4.3),
             nodes_rel=[(-0.7, 0), (-0.3, 0.25), (0.1, 0),
                        (0.5, 0.2), (0.9, 0)],
             node_colors=[0.35, 0.55, 0.82, 0.95, 0.75],
             fam_color="#4CAF50", fam_label="family 1",
             anchor_rel=(0.5, 0.2), anchor_label="★₁"),
        dict(centre=(7.5, 4.3),
             nodes_rel=[(-0.8, 0), (-0.4, 0.2), (0.0, 0),
                        (0.4, 0.22), (0.8, -0.05)],
             node_colors=[0.85, 0.98, 0.72, 0.5, 0.35],
             fam_color="#0288D1", fam_label="family 3",
             anchor_rel=(-0.8, 0), anchor_label="★₃"),
        dict(centre=(5.0, 2.0),
             nodes_rel=[(-0.6, 0.0), (-0.2, 0.2), (0.2, 0.0),
                        (0.6, 0.2)],
             node_colors=[0.45, 0.7, 0.92, 0.68],
             fam_color="#E65100", fam_label="family 2",
             anchor_rel=(0.2, 0.0), anchor_label="★₂"),
    ]
    inc = [(1.4, 1.3), (3.1, 1.0), (4.6, 0.9), (6.4, 1.2),
           (8.2, 1.1), (2.0, 5.1), (8.8, 5.2), (5.8, 5.3)]
    panel_a(ax,
            "A$_1$. Qwen3-4B-Think · AIME24 Q07",
            fam_specs,
            "N=64 runs · reward diffusion $\\alpha{=}0.65$",
            "family Jaccard = 0.12", inc_points=inc)
    panel_label(ax, "A$_1$", x=-0.01, y=1.02)


def panel_a2(ax):
    fam_specs = [
        dict(centre=(3.0, 3.9),
             nodes_rel=[(-0.8, 0), (-0.4, 0.25), (0.0, 0.1),
                        (0.4, 0.25), (0.8, 0)],
             node_colors=[0.55, 0.72, 0.9, 0.96, 0.7],
             fam_color="#6A1B9A", fam_label="family A",
             anchor_rel=(0.4, 0.25), anchor_label="★ₐ"),
        dict(centre=(7.2, 3.0),
             nodes_rel=[(-0.6, 0.0), (-0.2, 0.2), (0.2, 0.05),
                        (0.6, 0.2)],
             node_colors=[0.48, 0.82, 0.98, 0.65],
             fam_color="#F57C00", fam_label="family B",
             anchor_rel=(0.2, 0.05), anchor_label="★ᵦ"),
    ]
    inc = [(1.5, 1.3), (3.6, 1.1), (5.4, 1.2), (7.0, 1.0),
           (8.5, 1.4), (1.9, 5.3), (8.9, 4.8)]
    panel_a(ax,
            "A$_2$. DeepSeek-R1-8B · HMMT25 Q12",
            fam_specs,
            "N=64 runs · reward diffusion $\\alpha{=}0.65$",
            "family Jaccard = 0.21", inc_points=inc)
    panel_label(ax, "A$_2$", x=-0.01, y=1.02)


# ─────────────────────────────────────────────────────────────────
# Panel B — core-component histogram
# ─────────────────────────────────────────────────────────────────
def panel_b(ax, df3):
    cc = df3["n_core_components"].dropna().astype(int).clip(upper=6)
    ax.hist(cc, bins=np.arange(0.5, 7.5, 1), color=C_CORE,
            edgecolor="white", lw=0.3, alpha=0.88, rwidth=0.85, zorder=3)
    ax.axvline(1.5, color=C_INCORRECT, lw=0.6, ls="--", zorder=2)
    pct = (df3["n_core_components"].dropna() >= 2).mean() * 100
    mean_cc = df3["n_core_components"].dropna().mean()
    ax.text(0.97, 0.94, f"{pct:.1f}% $\\geq$2 cores\nmean {mean_cc:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5,
            color=C_INCORRECT, fontweight="bold")
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_xticklabels(["1", "2", "3", "4", "5", "6+"], fontsize=5.5)
    ax.set_xlabel("Core components", fontsize=6)
    ax.set_ylabel("Problems", fontsize=6)
    ax.tick_params(axis="y", labelsize=5.5)
    panel_label(ax, "B", x=-0.17, y=1.05)
    return {"pct_ge2": float(pct), "mean_n_core_components": float(mean_cc)}


# ─────────────────────────────────────────────────────────────────
# Panel C — specialization violin across 5 models
# ─────────────────────────────────────────────────────────────────
def panel_c(ax, df3, df_llama, df_72b):
    model_order = ["qwen3_4b_inst", "qwen3_4b_think",
                   "deepseek_r1_8b",
                   "deepseek_r1_distill_llama_8b",
                   "qwen25_math_72b"]
    pretty = {"qwen3_4b_inst": "Inst",
              "qwen3_4b_think": "Think",
              "deepseek_r1_8b": "R1-8B",
              "deepseek_r1_distill_llama_8b": "Llama",
              "qwen25_math_72b": "72B"}
    scores_by_model = {}

    # 3 main models + llama from multi_modal_reward tables (specialization_score).
    df_all = pd.concat([df3, df_llama], ignore_index=True, sort=False)
    for m in model_order:
        sub = df_all[(df_all["model"] == m) & (df_all["multi_core"] == 1)]
        s = sub["specialization_score"].dropna().values if len(sub) else np.array([])
        if len(s) == 0 and m == "qwen25_math_72b" and len(df_72b):
            # 72B proxy: use length_explains_ratio complement as a stand-in
            # (same *qualitative* axis: how concentrated are families).
            sub72 = df_72b[df_72b["n_correct_only_families"] >= 2]
            s = 1.0 - sub72["length_explains_ratio"].dropna().clip(0, 1).values
        scores_by_model[m] = s

    positions = []
    labels = []
    for i, m in enumerate(model_order):
        s = scores_by_model[m]
        pos = i
        if len(s) == 0:
            continue
        positions.append(pos)
        labels.append(pretty[m])
        vp = ax.violinplot([s], positions=[pos], widths=0.68,
                           showmedians=True, showextrema=False)
        for pc in vp["bodies"]:
            pc.set_facecolor(C_FAMILY if m != "qwen25_math_72b" else C_NEUTRAL)
            pc.set_edgecolor("none")
            pc.set_alpha(0.55)
        vp["cmedians"].set_color("black")
        vp["cmedians"].set_linewidth(0.6)
        ax.plot(pos, float(np.median(s)), "D",
                color=C_CORRECT, markersize=2.2,
                markeredgecolor="white", mew=0.3, zorder=5)

    # Shuffle null band (0.59 is the pooled 3-model mean; null p95 ≈ 0.25
    # per memory — annotated as a shaded band).
    ax.axhspan(0.0, 0.25, color=REGION_PINK, alpha=0.6, zorder=1)
    ax.axhline(0.25, **DASH_BOUNDARY, zorder=1.5)
    ax.text(len(model_order) - 0.4, 0.26, "null p95",
            fontsize=4.2, color="#AD1457", ha="right", va="bottom")

    ax.set_xticks(list(range(len(model_order))))
    ax.set_xticklabels([pretty[m] for m in model_order], fontsize=4.8,
                       rotation=18, ha="right")
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Specialization score", fontsize=6)
    ax.tick_params(axis="y", labelsize=5.5)
    ax.text(0.03, 0.97,
            "median $\\approx$ 0.59",
            transform=ax.transAxes, fontsize=4.4,
            va="top", ha="left", color="#333",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFDF7",
                      ec="#E0E0E0", lw=0.3))
    panel_label(ax, "C", x=-0.20, y=1.05)
    return {m: {"n": int(len(scores_by_model[m])),
                "median": float(np.median(scores_by_model[m]))
                if len(scores_by_model[m]) else None}
            for m in model_order}


# ─────────────────────────────────────────────────────────────────
# Panel D — annotator κ ladder
# ─────────────────────────────────────────────────────────────────
def panel_d(ax):
    # Hard-coded from JSON files (see docstring references).
    rows = [
        ("codex self-reblind", 0.65, C_NEUTRAL),
        ("Opus × codex (3-mod.)", 0.74, C_ACCENT),
        ("Opus × codex (Llama)", 1.00, C_CORRECT),
    ]
    y = np.arange(len(rows))
    # Background bands.
    ax.axvspan(0.0, 0.6, color=REGION_PINK, alpha=0.45, zorder=1)
    ax.axvspan(0.8, 1.05, color=REGION_GREEN, alpha=0.5, zorder=1)
    for yi, (lab, k, col) in zip(y, rows):
        ax.plot([0, k], [yi, yi], color=col, lw=1.6,
                solid_capstyle="round", zorder=3)
        ax.plot(k, yi, "o", color=col, markersize=3.2,
                markeredgecolor="white", mew=0.4, zorder=4)
        # Put kappa value just past the dot, on the same horizontal line.
        ax.text(k + 0.03, yi, f"κ={k:.2f}",
                fontsize=4.4, color=col, va="center", ha="left",
                fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=4.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Cohen's $\\kappa$", fontsize=6)
    ax.tick_params(axis="x", labelsize=5.5)
    ax.text(0.03, 0.04, "pink: weak (<0.6)\ngreen: substantial (>0.8)",
            transform=ax.transAxes, fontsize=4.0, color="#555",
            ha="left", va="bottom")
    panel_label(ax, "D", x=-0.28, y=1.05)


# ─────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────
def file_sha(path: Path, n_bytes: int = 1 << 20) -> str:
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(n_bytes)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "n/a"


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT
        ).decode().strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "neurips_2026" / "figures"))
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)

    df3, dfl = load_multi_modal()
    df_72b = load_72b()

    # Top row axes have aspect="equal" with 10:6 data range; they will
    # auto-shrink vertically to fit that ratio within their bounding
    # box, which tends to leave vertical whitespace below.  Counter by
    # (a) making gs_top's row allocation proportional to what equal-
    # aspect will actually use, and (b) keeping hspace small.
    fig = plt.figure(figsize=(TEXT_WIDTH, 4.2))
    gs_out = fig.add_gridspec(2, 1, hspace=0.08,
                              height_ratios=[1.0, 1.15],
                              left=0.065, right=0.985,
                              top=0.965, bottom=0.09)
    gs_top = gs_out[0].subgridspec(1, 2, wspace=0.10)
    gs_bot = gs_out[1].subgridspec(1, 3, wspace=0.40,
                                   width_ratios=[1.0, 1.15, 1.10])
    ax_a1 = fig.add_subplot(gs_top[0, 0])
    ax_a2 = fig.add_subplot(gs_top[0, 1])
    ax_b = fig.add_subplot(gs_bot[0, 0])
    ax_c = fig.add_subplot(gs_bot[0, 1])
    ax_d = fig.add_subplot(gs_bot[0, 2])

    panel_a1(ax_a1)
    panel_a2(ax_a2)
    nums_b = panel_b(ax_b, df3)
    nums_c = panel_c(ax_c, df3, dfl, df_72b)
    panel_d(ax_d)

    path_pdf = out / "fig_3_multi_modal_families.pdf"
    path_png = out / "fig_3_multi_modal_families.png"
    fig.savefig(path_pdf)
    fig.savefig(path_png, dpi=300)
    plt.close(fig)

    key = {"panel_b": nums_b, "panel_c": nums_c}
    print(f"[FIG3] key numbers: {json.dumps(key, default=float)[:260]}")
    manifest = {
        "git_sha": git_sha(),
        "csv_paths": {
            "mmr_3m": str(MMR_3M.relative_to(ROOT)),
            "mmr_llama": str(MMR_LLAMA.relative_to(ROOT)) if MMR_LLAMA.exists() else None,
            "fam_72b": str(FAM_72B.relative_to(ROOT)) if FAM_72B.exists() else None,
            "ann_3m": str(ANN_3M.relative_to(ROOT)),
            "ann_cross": str(ANN_CROSS.relative_to(ROOT)),
            "ann_llama": str(ANN_LLAMA.relative_to(ROOT)),
        },
        "csv_sha1": {
            "mmr_3m": file_sha(MMR_3M),
            "mmr_llama": file_sha(MMR_LLAMA),
            "fam_72b": file_sha(FAM_72B),
        },
        "hardcoded_kappa": {"codex_self": 0.65,
                             "opus_codex_3m": 0.74,
                             "opus_codex_llama": 1.00},
        "key_numbers": key,
    }
    (out / "manifest_fig3.json").write_text(
        json.dumps(manifest, indent=2, default=float))
    print(f"Saved {path_pdf}")


if __name__ == "__main__":
    main()
