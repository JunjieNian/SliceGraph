#!/usr/bin/env python3
"""RQ4 panel: family--core specialization on the 324 multi-core cells.

Third panel of Figure 4 in the paper (``fig_rq3_specialization.pdf``):
violin + strip of the per-cell specialization score, split by model, with
the pooled mean (0.59) marked.

Built from results/multi_modal_reward/multi_modal_reward_per_problem.csv;
no activation caches required.

Output:
    figures/output/fig_rq3_specialization.pdf
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import MULTI_MODAL_CSV, ensure_out_dir  # noqa: E402

MODEL_LABELS = {
    "deepseek_r1_8b": "R1-8B",
    "qwen3_4b_think": "Think",
    "qwen3_4b_inst":  "Inst",
}
COLORS = {
    "deepseek_r1_8b": "#E07B54",
    "qwen3_4b_think": "#5B8DBE",
    "qwen3_4b_inst":  "#6EAA78",
}
MODELS = ["deepseek_r1_8b", "qwen3_4b_think", "qwen3_4b_inst"]


def main() -> None:
    out_dir = ensure_out_dir()
    df = pd.read_csv(MULTI_MODAL_CSV)
    mc = df[df["multi_core"] == 1].copy()

    mean_spec = mc["specialization_score"].mean()
    print(f"[fig_rq3_specialization] multi-core cells: {len(mc)} / {len(df)}")
    print(f"[fig_rq3_specialization] pooled mean specialization: {mean_spec:.3f}")
    for m in MODELS:
        v = mc.loc[mc["model"] == m, "specialization_score"]
        print(f"    {m}: n={len(v)}, median={v.median():.3f}, mean={v.mean():.3f}")

    fig, ax = plt.subplots(figsize=(2.75, 2.0))
    rng = np.random.default_rng(42)

    for i, m in enumerate(MODELS):
        vals = mc.loc[mc["model"] == m, "specialization_score"].values
        n = len(vals)

        parts = ax.violinplot(vals, positions=[i], widths=0.6,
                              showmeans=False, showextrema=False,
                              showmedians=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(COLORS[m])
            pc.set_alpha(0.22)
            pc.set_edgecolor(COLORS[m])
            pc.set_linewidth(0.6)

        jitter = rng.uniform(-0.13, 0.13, n)
        ax.scatter(i + jitter, vals, s=4, alpha=0.40,
                   color=COLORS[m], edgecolors="none", zorder=3)

        med = float(np.median(vals))
        ax.plot([i - 0.16, i + 0.16], [med, med],
                color=COLORS[m], lw=1.5, zorder=4)
        ax.text(i, -0.10, f"$n$={n}", ha="center", va="top",
                fontsize=5.5, color="#555")

    ax.axhline(mean_spec, color="#333", ls="--", lw=0.7, alpha=0.5, zorder=1)
    ax.text(-0.47, mean_spec + 0.04, f"mean\n{mean_spec:.2f}",
            ha="left", va="bottom", fontsize=5.5, color="#333",
            linespacing=0.85)

    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=6.5)
    ax.set_ylabel("Specialization", fontsize=7)
    ax.set_ylim(-0.15, 1.08)
    ax.set_xlim(-0.55, 2.55)
    ax.tick_params(axis="y", labelsize=6)
    ax.tick_params(axis="x", length=0)

    fig.tight_layout(pad=0.3)
    out = out_dir / "fig_rq3_specialization.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[fig_rq3_specialization] wrote {out}")


if __name__ == "__main__":
    main()
