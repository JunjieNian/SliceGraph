#!/usr/bin/env python3
"""Generate two ECDF style variants for Fig 4a comparison.

Variant A: per-model ECDFs (3 colored) + pooled (black dashed)
Variant B: pooled ECDF + background histogram

Outputs:
    neurips_2026/figures/fig_rq3_ecdf_A_permodel.png
    neurips_2026/figures/fig_rq3_ecdf_B_hist.png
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

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "paper_figures"))

from paper_style import (
    apply_style, TEXT_WIDTH,
    C_CORRECT, C_INCORRECT, C_ACCENT, C_NEUTRAL,
)

apply_style()

FAMILIES_CSV = (
    ROOT / "results" / "process_families"
    / "20260410_process_families" / "tables"
    / "process_families_problem_summary_20260410.csv"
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_fam = pd.read_csv(FAMILIES_CSV)
    df_fam = df_fam[df_fam["dataset"].isin(NON_CODE)].copy()
    df_fam["isomer_rate"] = df_fam["correct_family_sizes"].apply(
        pairwise_isomer_rate)
    df_valid = df_fam.dropna(subset=["isomer_rate"]).copy()

    rates_all = df_valid["isomer_rate"].values
    n_cells = len(rates_all)
    mean_rate = np.mean(rates_all)
    median_rate = np.median(rates_all)

    rng = np.random.RandomState(42)
    boot_means = [np.mean(rng.choice(rates_all, size=n_cells, replace=True))
                  for _ in range(10_000)]
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    # ── Variant A: per-model ECDFs ────────────────────────────────────
    fig1 = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig1.add_subplot(111)
    fig1.subplots_adjust(left=0.16, right=0.96, top=0.94, bottom=0.20)

    # Per-model ECDFs
    for model_key, color in MODEL_COLORS.items():
        sub = df_valid[df_valid["model"] == model_key]
        if sub.empty:
            continue
        r = np.sort(sub["isomer_rate"].values)
        y = np.arange(1, len(r) + 1) / len(r)
        ax.step(r, y, where="post", color=color, lw=0.8, alpha=0.85,
                label=MODEL_LABELS[model_key])

    # Pooled ECDF (thin black)
    sorted_rates = np.sort(rates_all)
    ecdf_y = np.arange(1, n_cells + 1) / n_cells
    ax.step(sorted_rates, ecdf_y, where="post", color="k", lw=0.6,
            ls="--", alpha=0.5, label="Pooled")

    # Mean + CI
    ax.axvline(mean_rate, color=C_INCORRECT, lw=0.7, ls="--", zorder=3)
    ax.axvspan(ci_lo, ci_hi, alpha=0.12, color=C_INCORRECT, zorder=0)

    ax.set_xlabel("Pairwise isomer rate")
    ax.set_ylabel("Cumulative fraction of cells")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=5.0, loc="lower right", frameon=False,
              handlelength=1.5, handletextpad=0.4, labelspacing=0.3)
    ax.text(0.03, 0.95,
            f"$n = {n_cells}$ cells\nmean = {mean_rate:.1%}\n"
            f"95\\% CI [{ci_lo:.1%}, {ci_hi:.1%}]",
            transform=ax.transAxes, fontsize=5.2, va="top",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#ddd",
                      lw=0.4))

    fig1.savefig(OUT_DIR / "fig_rq3_ecdf_A_permodel.png", dpi=400)
    fig1.savefig(OUT_DIR / "fig_rq3_ecdf_A_permodel.pdf")
    plt.close(fig1)

    # ── Variant B: ECDF + histogram ───────────────────────────────────
    fig2 = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig2.add_subplot(111)
    fig2.subplots_adjust(left=0.16, right=0.90, top=0.94, bottom=0.20)

    # Background histogram on twin axis
    ax2 = ax.twinx()
    ax2.hist(rates_all, bins=30, range=(0, 1), color=C_CORRECT,
             alpha=0.15, edgecolor=C_CORRECT, linewidth=0.3, zorder=0)
    ax2.set_ylabel("Cell count", fontsize=6, color=C_NEUTRAL)
    ax2.tick_params(axis="y", colors=C_NEUTRAL, labelsize=5.5)
    ax2.spines["right"].set_color(C_NEUTRAL)
    ax2.spines["right"].set_linewidth(0.4)

    # ECDF on primary axis (drawn on top)
    ax.step(sorted_rates, ecdf_y, where="post", color=C_CORRECT, lw=1.0,
            zorder=4)
    # Fill under ECDF
    ax.fill_between(sorted_rates, ecdf_y, step="post",
                    color=C_CORRECT, alpha=0.08, zorder=3)

    # Mean + CI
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

    fig2.savefig(OUT_DIR / "fig_rq3_ecdf_B_hist.png", dpi=400)
    fig2.savefig(OUT_DIR / "fig_rq3_ecdf_B_hist.pdf")
    plt.close(fig2)

    print(f"[ecdf variants] n={n_cells}, mean={mean_rate:.3f}, "
          f"CI=[{ci_lo:.3f},{ci_hi:.3f}]")
    print("Saved: fig_rq3_ecdf_A_permodel.png, fig_rq3_ecdf_B_hist.png")


if __name__ == "__main__":
    main()
