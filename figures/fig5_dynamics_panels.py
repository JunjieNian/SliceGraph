#!/usr/bin/env python3
"""Figure 5 panels: family-specific typed-state dynamics.

Regenerates the three panels used in Section 4.6 of the paper:

  (a) fig5_a_family_kernels.png -- typed-state traffic of the max-TV family
      pair on one atlas (Inst / GPQA-64), from the exported case-study
      kernel JSON.
  (b) fig5_b_tv_null.png        -- real family-TV vs the size-preserving
      family-label shuffle p95 (80.9% of 403 cells above).
  (c) fig5_c_cs_tv_null.png     -- the same comparison restricted to typed
      states visited by both families (77.4% above).

All three are built from results/; no activation caches required.

Usage:
    python figures/fig5_dynamics_panels.py
"""
from __future__ import annotations

import json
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
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _paths import (  # noqa: E402
    CASE_KERNEL_JSON, COMMON_SUPPORT_TV_CSV, FAMILY_TV_NULL_CSV,
    PER_FAMILY_DYN_CSV, ensure_out_dir,
)

C_ABOVE = "#4C8C9B"
C_BELOW = "#D8DCE0"
FAM_COLORS = ("#1E9E3E", "#F07C1E")

ROLE_ABBR = {
    "shared_trunk": "T",
    "decision_point": "D",
    "intermediate": "I",
    "weak_basin": "WB",
    "answer_basin": "AB",
}
PHASE_ABBR = {"early": "E", "mid": "M", "late": "L"}
CORE_ABBR = {"outer": "o", "core": "c"}


# ── Panel A helpers (typed-state traffic) ────────────────────────────
def _abbr_state(state: str) -> str:
    if state == "EOS_correct":
        return "EOS✓"
    if state == "EOS_wrong":
        return "EOS✗"
    role, phase, core = state.split("|")
    return (f"{ROLE_ABBR.get(role, role)}-{PHASE_ABBR.get(phase, phase)}"
            f"-{CORE_ABBR.get(core, core)}")


def _typed_state_key(state: str):
    if state == "EOS_correct":
        return (3, 5, 0)
    if state == "EOS_wrong":
        return (3, 6, 0)
    role, phase, core = state.split("|")
    phase_order = {"early": 0, "mid": 1, "late": 2}
    role_order = {"shared_trunk": 0, "decision_point": 1, "intermediate": 2,
                  "weak_basin": 3, "answer_basin": 4}
    core_order = {"outer": 0, "core": 1}
    return (phase_order.get(phase, 9), role_order.get(role, 9),
            core_order.get(core, 9))


def _typed_state_pos(state: str):
    if state == "EOS_correct":
        return (3.85, 2.15)
    if state == "EOS_wrong":
        return (3.85, 0.80)
    role, phase, core = state.split("|")
    x_map = {"early": 0.55, "mid": 1.70, "late": 2.85}
    y_base = {"shared_trunk": 3.15, "decision_point": 2.45,
              "intermediate": 1.55, "weak_basin": 0.90, "answer_basin": 1.15}
    y = y_base.get(role, 1.5) + (0.24 if core == "core" else -0.04)
    return (x_map.get(phase, 0.0), y)


def _top_traffic_edges(kernel, visits, keep_idx, n_edges=8):
    keep = set(int(i) for i in keep_idx)
    traffic = []
    for i in keep:
        if visits[i] <= 0:
            continue
        for j in keep:
            if i == j:
                continue
            score = float(visits[i]) * float(kernel[i, j])
            if score <= 0:
                continue
            traffic.append((score, i, j, float(kernel[i, j])))
    traffic.sort(reverse=True)
    return traffic[:n_edges]


def _load_case_kernel_pair() -> dict:
    """Max-TV family pair for the exported case study."""
    obj = json.loads(CASE_KERNEL_JSON.read_text())
    pairwise = np.array(obj["pairwise_tv_matrix"], dtype=float).copy()
    np.fill_diagonal(pairwise, -1.0)
    i, j = np.unravel_index(np.argmax(pairwise), pairwise.shape)
    fam_i, fam_j = obj["families"][int(i)], obj["families"][int(j)]
    family_ids = (int(fam_i["family_id"]), int(fam_j["family_id"]))

    meta = {}
    if PER_FAMILY_DYN_CSV.exists():
        per_family = pd.read_csv(PER_FAMILY_DYN_CSV)
        sub = per_family[
            (per_family["model"] == "qwen3_4b_inst")
            & (per_family["dataset"] == "gpqa")
            & (per_family["problem_id"].astype(str) == "gpqa-64")
            & (per_family["family_id"].isin(family_ids))
        ]
        if not sub.empty:
            meta = sub.set_index("family_id").to_dict("index")

    return {
        "states": obj["all_states"],
        "family_ids": family_ids,
        "family_sizes": (int(fam_i["size"]), int(fam_j["size"])),
        "kernels": (np.array(fam_i["kernel"], dtype=float),
                    np.array(fam_j["kernel"], dtype=float)),
        "visits": (np.array(fam_i["visits"], dtype=float),
                   np.array(fam_j["visits"], dtype=float)),
        "pair_tv": float(pairwise[i, j]),
        "metrics": meta,
    }


def _draw_family_traffic(ax, case, fam_idx, color, title, show_phase_labels):
    states = case["states"]
    kernel = case["kernels"][fam_idx]
    visits = case["visits"][fam_idx]
    combined = case["visits"][0] + case["visits"][1]
    nonzero = np.where(combined > 0)[0]
    if len(nonzero) > 8:
        keep_idx = list(nonzero[np.argsort(combined[nonzero])[-8:]])
    else:
        keep_idx = list(nonzero)
    eos_idx = next((i for i, s in enumerate(states) if s == "EOS_correct"), None)
    if eos_idx is not None and eos_idx not in keep_idx:
        keep_idx.append(eos_idx)
    keep_idx = sorted(set(keep_idx), key=lambda i: _typed_state_key(states[i]))

    ax.set_xlim(0.0, 4.25)
    ax.set_ylim(0.35, 3.65)
    ax.set_aspect("equal")
    ax.axis("off")

    for x, lab in [(0.55, "early"), (1.70, "mid"), (2.85, "late"), (3.85, "EOS")]:
        ax.axvline(x, ymin=0.05, ymax=0.95, color="#E3E6EA",
                   linewidth=0.6, zorder=0)
        if show_phase_labels:
            ax.text(x, 3.55, lab, fontsize=7.5, color="#666666",
                    ha="center", va="bottom")

    for i in keep_idx:
        x, y = _typed_state_pos(states[i])
        visited = visits[i] > 0
        ax.scatter([x], [y], s=70 + 22 * float(visits[i]),
                   facecolor="#FFFFFF" if visited else "#F2F4F7",
                   edgecolor=color if visited else "#B8C0C8",
                   linewidth=1.1, alpha=1.0 if visited else 0.42, zorder=3)
        ax.text(x, y + 0.18, _abbr_state(states[i]), fontsize=6.4,
                ha="center", va="bottom",
                color="#2A2A2A" if visited else "#AAB0B6")

    edges = _top_traffic_edges(kernel, visits, keep_idx, n_edges=8)
    max_score = max((e[0] for e in edges), default=1.0)
    for score, i, j, _prob in edges:
        x0, y0 = _typed_state_pos(states[i])
        x1, y1 = _typed_state_pos(states[j])
        rad = 0.15 if y1 >= y0 else -0.15
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9.0,
            linewidth=0.7 + 2.6 * (score / max_score), color=color,
            alpha=0.35 + 0.60 * (score / max_score), zorder=2,
            connectionstyle=f"arc3,rad={rad}"))

    ax.text(-0.02, 0.92, title, transform=ax.transAxes, fontsize=11.0,
            fontweight="bold", color=color, ha="left", va="bottom")


def build_panel_a(out_dir: Path) -> None:
    if not CASE_KERNEL_JSON.exists():
        print(f"[fig5a] SKIP: {CASE_KERNEL_JSON} not found")
        return
    case = _load_case_kernel_pair()
    fig, axes = plt.subplots(2, 1, figsize=(4.2, 4.2))
    for ax, fam_idx, color, show in [
        (axes[0], 0, FAM_COLORS[0], True),
        (axes[1], 1, FAM_COLORS[1], False),
    ]:
        _draw_family_traffic(
            ax, case, fam_idx, color,
            f"family {case['family_ids'][fam_idx]}", show)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.97, bottom=0.02, hspace=0.05)
    out = out_dir / "fig5_a_family_kernels.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"[fig5a] Inst/GPQA-64 max-TV pair: families {case['family_ids']}, "
          f"TV = {case['pair_tv']:.3f} -> {out}")


# ── Panels B and C (real TV vs matched null p95) ─────────────────────
def _scatter_vs_null(out_path: Path, x, y, above_pct: float, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(2.6, 2.5))
    above = y > x
    ax.scatter(x[~above], y[~above], s=11, color=C_BELOW, alpha=0.85,
               linewidths=0, zorder=2)
    ax.scatter(x[above], y[above], s=11, color=C_ABOVE, alpha=0.75,
               linewidths=0, zorder=3)
    lim = float(max(x.max(), y.max())) * 1.06
    ax.plot([0, lim], [0, lim], ls="--", lw=0.8, color="#AAAAAA", zorder=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel(r"null $p_{95}$", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.text(0.03, 0.97, f"{above_pct:.1f}% above", transform=ax.transAxes,
            fontsize=10.5, fontweight="bold", color=C_ABOVE,
            ha="left", va="top")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def build_panel_b(out_dir: Path) -> None:
    df = pd.read_csv(FAMILY_TV_NULL_CSV).dropna(subset=["family_tv_real",
                                                        "family_tv_null_p95"])
    pct = float(df["family_tv_above_p95"].mean() * 100)
    _scatter_vs_null(out_dir / "fig5_b_tv_null.png",
                     df["family_tv_null_p95"].values,
                     df["family_tv_real"].values,
                     pct, "real family-TV")
    print(f"[fig5b] n={len(df)} cells, {pct:.1f}% above null p95")


def build_panel_c(out_dir: Path) -> None:
    df = pd.read_csv(COMMON_SUPPORT_TV_CSV)
    df = df[df["status"] == "ok"]
    # Rate is over every eligible cell (paper: 77.4% of 403); a cell with an
    # undefined common-support TV simply has no point to plot.
    pct = float(df["family_tv_common_above_p95"].mean() * 100)
    plot = df.dropna(subset=["family_tv_common_real",
                             "family_tv_common_null_p95"])
    _scatter_vs_null(out_dir / "fig5_c_cs_tv_null.png",
                     plot["family_tv_common_null_p95"].values,
                     plot["family_tv_common_real"].values,
                     pct, "common-support TV")
    print(f"[fig5c] n={len(df)} cells ({len(plot)} plotted), "
          f"{pct:.1f}% above null p95")


def main() -> None:
    out_dir = ensure_out_dir("panels")
    build_panel_a(out_dir)
    build_panel_b(out_dir)
    build_panel_c(out_dir)


if __name__ == "__main__":
    main()
