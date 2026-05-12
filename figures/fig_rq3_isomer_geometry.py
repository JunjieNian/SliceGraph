#!/usr/bin/env python3
"""RQ3 main result figure: two separate panels for isomer geometry.

Panel 1 (ECDF): pairwise isomer rate across primary non-code cells.
Panel 2 (scatter): n_correct_only_families vs n_core_states by model.

Outputs (one PDF per panel):
    neurips_2026/figures/fig_rq3_ecdf.pdf
    neurips_2026/figures/fig_rq3_scatter.pdf
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "paper_figures"))

from paper_style import (  # noqa: E402
    apply_style, TEXT_WIDTH,
    C_CORRECT, C_INCORRECT, C_ACCENT,
)

apply_style()

# ── Paths ────────────────────────────────────────────────────────────
FAMILIES_CSV = (
    ROOT / "results" / "process_families"
    / "20260410_process_families" / "tables"
    / "process_families_problem_summary_20260410.csv"
)
MULTI_MODAL_CSV = (
    ROOT / "results" / "multi_modal_reward"
    / "20260416_multi_modal_reward" / "tables"
    / "multi_modal_reward_per_problem.csv"
)
OUT_DIR = ROOT / "neurips_2026" / "figures"
NON_CODE = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}

PANEL_W = TEXT_WIDTH / 2.0
PANEL_H = 2.0

MODEL_COLORS = {
    "deepseek_r1_8b": C_CORRECT,
    "qwen3_4b_think": C_INCORRECT,
    "qwen3_4b_inst":  C_ACCENT,
}
MODEL_LABELS = {
    "deepseek_r1_8b": "DeepSeek-8B",
    "qwen3_4b_think": "Think",
    "qwen3_4b_inst":  "Inst",
}


def pairwise_isomer_rate(family_sizes_json: str) -> float | None:
    try:
        sizes = json.loads(family_sizes_json)
    except (json.JSONDecodeError, TypeError):
        return None
    sizes = [s for s in sizes if s > 0]
    N = sum(sizes)
    if N < 2:
        return None
    same_family_pairs = sum(n * (n - 1) for n in sizes)
    return 1.0 - same_family_pairs / (N * (N - 1))


def _save(fig, name):
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=400)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_fam = pd.read_csv(FAMILIES_CSV)
    df_fam = df_fam[df_fam["dataset"].isin(NON_CODE)].copy()
    df_mm = pd.read_csv(MULTI_MODAL_CSV)

    # ── Data for ECDF ────────────────────────────────────────────────
    df_fam["isomer_rate"] = df_fam["correct_family_sizes"].apply(
        pairwise_isomer_rate)
    rates = df_fam["isomer_rate"].dropna().values
    n_cells = len(rates)
    mean_rate = np.mean(rates)
    median_rate = np.median(rates)

    rng = np.random.RandomState(42)
    boot_means = [np.mean(rng.choice(rates, size=n_cells, replace=True))
                  for _ in range(10_000)]
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    sorted_rates = np.sort(rates)
    ecdf_y = np.arange(1, n_cells + 1) / n_cells

    # ── Panel 1: ECDF + background histogram ────────────────────────
    fig1 = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig1.add_subplot(111)
    fig1.subplots_adjust(left=0.16, right=0.90, top=0.94, bottom=0.20)

    # Background histogram on twin axis
    ax2 = ax.twinx()
    ax2.hist(rates, bins=30, range=(0, 1), color=C_CORRECT,
             alpha=0.15, edgecolor=C_CORRECT, linewidth=0.3, zorder=0)
    ax2.set_ylabel("Cell count", fontsize=6, color="#999999")
    ax2.tick_params(axis="y", colors="#999999", labelsize=5.5)
    ax2.spines["right"].set_color("#999999")
    ax2.spines["right"].set_linewidth(0.4)

    # ECDF on primary axis (drawn on top)
    ax.step(sorted_rates, ecdf_y, where="post", color=C_CORRECT, lw=1.0,
            zorder=4)
    ax.fill_between(sorted_rates, ecdf_y, step="post",
                    color=C_CORRECT, alpha=0.08, zorder=3)

    ax.axvline(mean_rate, color=C_INCORRECT, lw=0.7, ls="--", zorder=5)
    ax.axvspan(ci_lo, ci_hi, alpha=0.12, color=C_INCORRECT, zorder=1)
    ax.set_xlabel("Pairwise isomer rate")
    ax.set_ylabel("Cumulative fraction of cells")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.text(0.03, 0.95,
            f"$n = {n_cells}$ cells\nmean = {mean_rate:.1%}\n"
            f"95\\% CI [{ci_lo:.1%}, {ci_hi:.1%}]",
            transform=ax.transAxes, fontsize=5.2, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ddd",
                      lw=0.4))
    _save(fig1, "fig_rq3_ecdf")

    # ── Data for scatter ─────────────────────────────────────────────
    df_merge = df_fam.merge(
        df_mm[["model", "dataset", "problem_id", "n_core_components"]],
        on=["model", "dataset", "problem_id"], how="inner")

    # ── Panel 2: scatter ─────────────────────────────────────────────
    fig2 = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig2.add_subplot(111)
    fig2.subplots_adjust(left=0.16, right=0.96, top=0.94, bottom=0.20)

    jitter_rng = np.random.RandomState(7)
    for model_key, color in MODEL_COLORS.items():
        sub = df_merge[df_merge["model"] == model_key]
        if sub.empty:
            continue
        jx = jitter_rng.uniform(-0.25, 0.25, size=len(sub))
        jy = jitter_rng.uniform(-0.25, 0.25, size=len(sub))
        ax.scatter(sub["n_correct_only_families"].values + jx,
                   sub["n_core_components"].values + jy,
                   c=color, s=8, alpha=0.45, linewidths=0,
                   label=MODEL_LABELS[model_key])

    rho, _ = sp_stats.spearmanr(
        df_merge["n_correct_only_families"], df_merge["n_core_components"])
    lim_max = max(df_merge["n_correct_only_families"].max(),
                  df_merge["n_core_components"].max())
    ax.plot([0, lim_max], [0, lim_max], color="#aaa", lw=0.5,
            ls=":", zorder=0)
    ax.set_xlabel("Correct-only families")
    ax.set_ylabel("High-value-core components")
    ax.legend(fontsize=5.2, loc="upper left", frameon=False,
              markerscale=1.8, handletextpad=0.3)
    ax.text(0.97, 0.05,
            f"Spearman $\\rho = {rho:.2f}$\n$n = {len(df_merge)}$ cells",
            transform=ax.transAxes, fontsize=5.2, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ddd",
                      lw=0.4))
    _save(fig2, "fig_rq3_scatter")

    print(f"[fig_rq3] ECDF: n={n_cells}, mean={mean_rate:.3f}, "
          f"CI=[{ci_lo:.3f},{ci_hi:.3f}]")
    print(f"[fig_rq3] Scatter: n={len(df_merge)}, rho={rho:.3f}")


if __name__ == "__main__":
    main()
