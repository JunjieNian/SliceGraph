# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Run-Number Sufficiency Analysis (Modules A and B).

Tests whether N=64 runs is sufficient for the paper's core findings to
stabilise, using 512-run caches (deepseek_r1_8b, aime24 + aime25).

Strategy
--------
Build the full 512-run SliceGraph once per problem (expensive, done once).
Then subsample N runs from the 512 trajectories / block-visit sets and
re-measure effects. This is a valid approximation: the BCC structure is
fixed at the full resolution, but sampling variability in Cohen's d
and family detection is measured correctly.

Module A — Label-free primitives Cohen's d convergence
  For N in N_VALUES, repeat R times: sample N run-ids, split correct/incorrect,
  compute pooled Cohen's d for the 4 label-free primitives.
  Output: mean d ± std per (N, metric); convergence figure.

Module B — Process-family detection saturation
  For N in N_VALUES, repeat R times: sample N run-ids, run Louvain on
  the subgraph of block-visit sets, record n_correct_families.
  Also compute family-coverage vs. the 512-run reference partition.
  Output: mean n_families(N) ± std; coverage curve; saturation figure.

Usage
-----
    python3 scripts/analyze_run_number_sufficiency.py            # full
    python3 scripts/analyze_run_number_sufficiency.py --max-problems 5
    python3 scripts/analyze_run_number_sufficiency.py --modules A  # A only
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure
from scripts.analyze_process_families import (
    SEP_UP,
    build_covisitation_graph,
    detect_families,
    extract_run_block_sets,
)
# CACHE_LISTS: configure with paths to your own model cache lists
# from scripts.analyze_run_level_primitives import cohens_d  # not released; inlined below


def cohens_d(a, b) -> float:
    """Pooled-SD Cohen's d (inlined from the internal primitives module)."""
    import numpy as _np
    a = _np.asarray(a, dtype=float)
    b = _np.asarray(b, dtype=float)
    a = a[_np.isfinite(a)]
    b = b[_np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va, vb = a.var(ddof=1), b.var(ddof=1)
    pooled = ((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)
    if pooled <= 0:
        return float("nan")
    return float((a.mean() - b.mean()) / pooled ** 0.5)



# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CACHE_LIST = ROOT / "cache_list_512samples.txt"
N_VALUES = [8, 16, 32, 64, 128, 256, 512]
N_REPEATS_SMALL = 20   # repeats for N < 512
N_REPEATS_LARGE = 5    # repeats for N >= 256 (still some variance)
RNG_SEED = 42
DATE_TAG = time.strftime("%Y%m%d")

LABEL_FREE_METRICS = [
    "exploration_ratio",
    "bccs_per_step",
    "bcc_switch_rate_proxy",
    "long_range_backtrack_ratio",
]

METRIC_COLORS = {
    "exploration_ratio": "#e45756",
    "bccs_per_step": "#4c78a8",
    "bcc_switch_rate_proxy": "#f58518",
    "long_range_backtrack_ratio": "#54a24b",
}

OUTPUT_DIR = ROOT / "results" / "run_number_sufficiency" / f"{DATE_TAG}_run_N_sufficiency"
DRAFT_ROOT = ROOT / "drafts" / "current_campaign_20260403"


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# Per-run primitive extraction from a payload
# ---------------------------------------------------------------------------
def extract_all_run_primitives(payload: dict) -> Dict[int, dict]:
    """Return {run_id: {metric: float, is_correct: int}} for all runs."""
    topo = payload.get("topological_cot", {})
    result: Dict[int, dict] = {}
    for traj in topo.get("trajectories", []):
        rid = traj.get("run_id")
        if rid is None:
            continue
        step_dist = traj.get("step_distribution", {}) or {}
        reflection = float(step_dist.get("reflection", 0.0) or 0.0)
        exploration = float(step_dist.get("exploration", 0.0) or 0.0)
        result[int(rid)] = {
            "is_correct": int(bool(traj.get("is_correct", False))),
            "exploration_ratio": exploration,
            "bccs_per_step": float(traj.get("bccs_per_step", math.nan)),
            "bcc_switch_rate_proxy": reflection + exploration,
            "long_range_backtrack_ratio": float(
                traj.get("long_range_backtrack_ratio", math.nan)
            ),
        }
    return result


def build_run_correctness(payload: dict) -> Dict[int, bool]:
    topo = payload.get("topological_cot", {})
    return {
        int(t["run_id"]): bool(t.get("is_correct", False))
        for t in topo.get("trajectories", [])
        if t.get("run_id") is not None
    }


# ---------------------------------------------------------------------------
# Module A helpers
# ---------------------------------------------------------------------------
def module_a_one_problem(
    run_primitives: Dict[int, dict],
    rng: np.random.Generator,
) -> List[dict]:
    """Sample N runs and compute Cohen's d for each label-free metric."""
    all_rids = sorted(run_primitives.keys())
    n_total = len(all_rids)
    rows: List[dict] = []

    for n_target in N_VALUES:
        if n_target > n_total:
            continue
        n_reps = 1 if n_target == n_total else (
            N_REPEATS_LARGE if n_target >= 256 else N_REPEATS_SMALL
        )
        for rep in range(n_reps):
            chosen = rng.choice(all_rids, size=n_target, replace=False).tolist()
            for metric in LABEL_FREE_METRICS:
                correct_vals = [
                    run_primitives[r][metric]
                    for r in chosen
                    if run_primitives[r]["is_correct"] == 1
                    and math.isfinite(run_primitives[r][metric])
                ]
                incorrect_vals = [
                    run_primitives[r][metric]
                    for r in chosen
                    if run_primitives[r]["is_correct"] == 0
                    and math.isfinite(run_primitives[r][metric])
                ]
                d = cohens_d(
                    np.array(correct_vals, dtype=float),
                    np.array(incorrect_vals, dtype=float),
                )
                rows.append({"n": n_target, "rep": rep, "metric": metric, "cohens_d": d})
    return rows


# ---------------------------------------------------------------------------
# Module B helpers
# ---------------------------------------------------------------------------
def family_coverage(
    sub_families: List[dict],
    ref_families: List[dict],
    subsample_rids: Set[int],
) -> float:
    """Fraction of reference correct-only families that are 'recovered'.

    A reference family F_ref is recovered if some subsample family F_sub
    contains >= 50% of F_ref's members that appear in the subsample.
    """
    if not ref_families:
        return math.nan
    recovered = 0
    for fref in ref_families:
        ref_members_in_sub = {m for m in fref["members"] if m in subsample_rids}
        if not ref_members_in_sub:
            # All reference members excluded from subsample — can't judge
            continue
        best_overlap = 0.0
        for fsub in sub_families:
            sub_members = set(fsub["members"])
            overlap = len(ref_members_in_sub & sub_members) / len(ref_members_in_sub)
            if overlap > best_overlap:
                best_overlap = overlap
        if best_overlap >= 0.5:
            recovered += 1
    # Only count reference families with at least one member in subsample
    evaluable = sum(
        1 for fref in ref_families
        if any(m in subsample_rids for m in fref["members"])
    )
    return recovered / evaluable if evaluable > 0 else math.nan


def module_b_one_problem(
    run_block_sets: Dict[int, Set[int]],
    blocks: List[dict],
    run_correctness: Dict[int, bool],
    ref_correct_families: List[dict],
    rng: np.random.Generator,
) -> List[dict]:
    """Sample N runs, run family detection, measure saturation."""
    all_rids = sorted(run_block_sets.keys())
    n_total = len(all_rids)
    rows: List[dict] = []

    for n_target in N_VALUES:
        if n_target > n_total:
            continue
        n_reps = 1 if n_target == n_total else (
            N_REPEATS_LARGE if n_target >= 256 else N_REPEATS_SMALL
        )
        for rep in range(n_reps):
            chosen = set(rng.choice(all_rids, size=n_target, replace=False).tolist())
            sub_block_sets = {r: run_block_sets[r] for r in chosen}
            sub_correctness = {r: run_correctness[r] for r in chosen}

            # Need both correct and incorrect for family detection to be meaningful
            n_corr = sum(1 for r in chosen if run_correctness.get(r, False))
            n_incorr = n_target - n_corr
            if n_corr < 2 or n_incorr < 2:
                continue

            try:
                G = build_covisitation_graph(sub_block_sets, blocks)
                fam_result = detect_families(G, sub_correctness)
            except Exception:
                continue

            correct_fams = fam_result.get("correct_only_families", [])
            n_correct_fams = len(correct_fams)

            # Coverage vs 512-run reference
            coverage = family_coverage(correct_fams, ref_correct_families, chosen)

            rows.append({
                "n": n_target,
                "rep": rep,
                "n_correct_families": n_correct_fams,
                "n_all_families": fam_result.get("n_families", 0),
                "family_coverage": coverage,
            })
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_module_a(summary_df: pd.DataFrame, out_path: Path) -> None:
    """4-panel convergence curves for label-free Cohen's d."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    axes_flat = axes.flatten()

    # Reference d at N=512
    ref_df = summary_df[summary_df["n"] == 512]

    for idx, metric in enumerate(LABEL_FREE_METRICS):
        ax = axes_flat[idx]
        sub = summary_df[summary_df["metric"] == metric]
        ref_row = ref_df[ref_df["metric"] == metric]
        ref_d = float(ref_row["mean_d"].iloc[0]) if len(ref_row) else math.nan

        ax.errorbar(
            sub["n"], sub["mean_d"], yerr=sub["std_d"],
            color=METRIC_COLORS.get(metric, "#888888"),
            marker="o", capsize=3, linewidth=1.8, markersize=5,
            label=metric,
        )
        if math.isfinite(ref_d):
            ax.axhline(ref_d, color="gray", linestyle="--", linewidth=1,
                       label=f"N=512 ref (d={ref_d:+.3f})")
            ax.axhspan(ref_d * 0.9, ref_d * 1.1, alpha=0.08, color="gray")

        # Mark N=64
        ax.axvline(64, color="navy", linestyle=":", linewidth=1.2, alpha=0.6,
                   label="N=64 (paper default)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(N_VALUES)
        ax.set_xticklabels([str(n) for n in N_VALUES], fontsize=8)
        ax.set_xlabel("N runs", fontsize=9)
        ax.set_ylabel("Cohen's d (correct − incorrect)", fontsize=9)
        ax.set_title(metric, fontsize=10)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.legend(fontsize=7)

    fig.suptitle(
        "Module A: Label-Free Cohen's d Convergence\n"
        "(deepseek_r1_8b, aime24+aime25, mean ± std across problems × repeats)",
        fontsize=11,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_module_b(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Two-panel: (1) n_correct_families vs N, (2) family coverage vs N."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    ref_n_fam = summary_df.loc[summary_df["n"] == 512, "mean_n_correct_families"]
    ref_val = float(ref_n_fam.iloc[0]) if len(ref_n_fam) else math.nan

    # Panel 1: n_correct_families
    ax = axes[0]
    ax.errorbar(
        summary_df["n"], summary_df["mean_n_correct_families"],
        yerr=summary_df["std_n_correct_families"],
        color="#e45756", marker="o", capsize=3, linewidth=1.8, markersize=5,
    )
    if math.isfinite(ref_val):
        ax.axhline(ref_val, color="gray", linestyle="--", linewidth=1,
                   label=f"N=512 ref ({ref_val:.2f})")
    ax.axvline(64, color="navy", linestyle=":", linewidth=1.2, alpha=0.6,
               label="N=64 (paper default)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(N_VALUES)
    ax.set_xticklabels([str(n) for n in N_VALUES], fontsize=8)
    ax.set_xlabel("N runs", fontsize=9)
    ax.set_ylabel("Mean n_correct_only_families", fontsize=9)
    ax.set_title("Correct Family Count vs N", fontsize=10)
    ax.legend(fontsize=8)

    # Panel 2: family coverage
    ax = axes[1]
    cov_df = summary_df.dropna(subset=["mean_coverage"])
    ax.errorbar(
        cov_df["n"], cov_df["mean_coverage"],
        yerr=cov_df["std_coverage"],
        color="#4c78a8", marker="s", capsize=3, linewidth=1.8, markersize=5,
    )
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Perfect coverage")
    ax.axvline(64, color="navy", linestyle=":", linewidth=1.2, alpha=0.6,
               label="N=64 (paper default)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(N_VALUES)
    ax.set_xticklabels([str(n) for n in N_VALUES], fontsize=8)
    ax.set_xlabel("N runs", fontsize=9)
    ax.set_ylabel("Family coverage vs N=512 reference", fontsize=9)
    ax.set_title("Family Coverage vs N (50%-member threshold)", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

    fig.suptitle(
        "Module B: Process Family Detection Saturation\n"
        "(deepseek_r1_8b, aime24+aime25, mean ± std across problems × repeats)",
        fontsize=11,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def build_report(
    a_summary: pd.DataFrame,
    b_summary: pd.DataFrame,
    n_problems: int,
) -> str:
    lines = [
        f"# Run-Number Sufficiency Report ({DATE_TAG})",
        "",
        "## Setup",
        "- Model: deepseek_r1_8b (DeepSeek-R1-0528-Qwen3-8B)",
        "- Datasets: aime24 + aime25",
        f"- Problems: {n_problems}  (30 per dataset)",
        "- Full cache: 512 runs/problem",
        f"- N values tested: {N_VALUES}",
        f"- Repeats per N: {N_REPEATS_SMALL} (N<256), {N_REPEATS_LARGE} (N≥256), 1 (N=512)",
        "- BCC structure: fixed at N=512 full graph (primitives / block-visit sets",
        "  computed from the full payload; subsampling varies trajectory selection only)",
        "",
        "---",
        "",
        "## Module A: Label-Free Cohen's d Convergence",
        "",
    ]

    if not a_summary.empty:
        # Key number: N=64 d vs N=512 d
        ref = a_summary[a_summary["n"] == 512].set_index("metric")
        n64 = a_summary[a_summary["n"] == 64].set_index("metric")

        lines.append("| Metric | d(N=512) | d(N=64) | rel_diff | stabilised? |")
        lines.append("|--------|:--------:|:-------:|:--------:|:-----------:|")
        for m in LABEL_FREE_METRICS:
            d512 = float(ref.loc[m, "mean_d"]) if m in ref.index else math.nan
            d64 = float(n64.loc[m, "mean_d"]) if m in n64.index else math.nan
            if math.isfinite(d512) and math.isfinite(d64) and abs(d512) > 1e-6:
                rel = abs(d64 - d512) / abs(d512) * 100
                stable = "✓" if rel < 15 else "~"
            else:
                rel = math.nan
                stable = "?"
            d512_s = f"{d512:+.3f}" if math.isfinite(d512) else "nan"
            d64_s = f"{d64:+.3f}" if math.isfinite(d64) else "nan"
            rel_s = f"{rel:.1f}%" if math.isfinite(rel) else "nan"
            lines.append(f"| {m} | {d512_s} | {d64_s} | {rel_s} | {stable} |")
        lines.append("")

        # Find smallest N where all metrics are within 15% of N=512
        for n_cand in sorted(N_VALUES):
            sub = a_summary[a_summary["n"] == n_cand].set_index("metric")
            all_stable = True
            for m in LABEL_FREE_METRICS:
                if m not in sub.index or m not in ref.index:
                    all_stable = False
                    break
                d_n = float(sub.loc[m, "mean_d"])
                d_ref = float(ref.loc[m, "mean_d"])
                if not (math.isfinite(d_n) and math.isfinite(d_ref)):
                    all_stable = False
                    break
                if abs(d_ref) > 1e-6 and abs(d_n - d_ref) / abs(d_ref) > 0.15:
                    all_stable = False
                    break
            if all_stable:
                lines.append(
                    f"**Convergence threshold (all metrics within 15% of N=512): N = {n_cand}**"
                )
                lines.append("")
                break

        lines.append("### Full table")
        lines.append("")
        lines.append("| n | metric | mean_d | std_d | n_obs |")
        lines.append("|---|--------|-------:|------:|------:|")
        for _, row in a_summary.sort_values(["metric", "n"]).iterrows():
            lines.append(
                f"| {int(row['n'])} | {row['metric']} | "
                f"{row['mean_d']:+.4f} | {row['std_d']:.4f} | {int(row['n_obs'])} |"
            )
        lines.append("")

    lines += [
        "---",
        "",
        "## Module B: Process Family Detection Saturation",
        "",
    ]

    if not b_summary.empty:
        ref_b = b_summary[b_summary["n"] == 512]
        n64_b = b_summary[b_summary["n"] == 64]

        ref_fam = float(ref_b["mean_n_correct_families"].iloc[0]) if len(ref_b) else math.nan
        n64_fam = float(n64_b["mean_n_correct_families"].iloc[0]) if len(n64_b) else math.nan
        ref_cov = float(ref_b["mean_coverage"].iloc[0]) if len(ref_b) else math.nan
        n64_cov = float(n64_b["mean_coverage"].iloc[0]) if len(n64_b) else math.nan

        lines += [
            f"- **n_correct_families at N=512**: {ref_fam:.2f}",
            f"- **n_correct_families at N=64**: {n64_fam:.2f} "
            f"({(n64_fam/ref_fam*100):.1f}% of N=512)" if math.isfinite(ref_fam) and ref_fam > 0 else "",
            f"- **Family coverage at N=64**: {n64_cov:.3f} "
            f"({n64_cov*100:.1f}% of N=512 families recoverable)" if math.isfinite(n64_cov) else "",
            "",
            "| n | mean_n_correct_families | std | mean_coverage | std_cov | n_obs |",
            "|---|:-----------------------:|:---:|:-------------:|:-------:|------:|",
        ]
        for _, row in b_summary.sort_values("n").iterrows():
            cov_s = f"{row['mean_coverage']:.3f}" if math.isfinite(row.get("mean_coverage", math.nan)) else "—"
            std_cov_s = f"{row['std_coverage']:.3f}" if math.isfinite(row.get("std_coverage", math.nan)) else "—"
            lines.append(
                f"| {int(row['n'])} | {row['mean_n_correct_families']:.2f} | "
                f"{row['std_n_correct_families']:.2f} | {cov_s} | {std_cov_s} | {int(row['n_obs'])} |"
            )
        lines.append("")

    lines += [
        "---",
        "",
        "## Paper Integration",
        "",
        "**§3.6 Regime Boundaries** (N-run sufficiency sub-section):",
        "",
        "- Module A supports: 'N=64 runs is sufficient; the label-free Cohen's d values",
        "  are within X% of the N=512 estimates, and the convergence threshold is N≈Y.'",
        "- Module B supports: 'Process family detection saturates by N~64; the N=512",
        "  reference partition is Z% recovered at N=64.'",
        "",
        "## Figures",
        "- `figures/module_a_d_convergence.png`",
        "- `figures/module_b_family_saturation.png`",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main data collection loop
# ---------------------------------------------------------------------------
def collect(max_problems: Optional[int], modules: List[str]) -> Tuple[
    List[dict], List[dict], int
]:
    rng = np.random.default_rng(RNG_SEED)
    a_rows: List[dict] = []
    b_rows: List[dict] = []
    n_problems = 0

    cache_paths = parse_cache_list(str(CACHE_LIST))
    print(f"Caches: {len(cache_paths)}")

    for cache_path in cache_paths:
        ds = dataset_name(cache_path)
        max_p = max_problems
        problems = load_problems(cache_path, sep_up=SEP_UP, max_problems=max_p)
        print(f"\n[{ds}] {len(problems)} problems")

        for pi, prob in enumerate(problems):
            pid = prob.get("problem_id", f"unk_{pi}")
            t0 = time.time()

            try:
                payload = build_full_sequence_payload(
                    prob, neighbor_k=6, mutual_knn=True,
                    dist_scale=0.35, max_nodes=2600,
                )
            except Exception as exc:
                print(f"  [skip] {pid}: {exc}")
                continue

            n_traj = len(payload.get("topological_cot", {}).get("trajectories", []))
            if n_traj < 16:
                print(f"  [skip] {pid}: only {n_traj} trajectories")
                continue

            run_correctness = build_run_correctness(payload)
            n_corr = sum(1 for v in run_correctness.values() if v)
            n_incorr = len(run_correctness) - n_corr
            if n_corr < 4 or n_incorr < 4:
                print(f"  [skip] {pid}: degenerate correctness ({n_corr}/{len(run_correctness)})")
                continue

            # ── Module A ──
            if "A" in modules:
                run_primitives = extract_all_run_primitives(payload)
                rows_a = module_a_one_problem(run_primitives, rng)
                for r in rows_a:
                    r["dataset"] = ds
                    r["problem_id"] = str(pid)
                a_rows.extend(rows_a)

            # ── Module B ──
            if "B" in modules:
                run_block_sets = extract_run_block_sets(payload)
                blocks = payload.get("bcc_analysis", {}).get("blocks", [])

                # Compute N=512 reference partition
                try:
                    G_ref = build_covisitation_graph(run_block_sets, blocks)
                    ref_result = detect_families(G_ref, run_correctness)
                    ref_correct_fams = ref_result.get("correct_only_families", [])
                except Exception:
                    ref_correct_fams = []

                rows_b = module_b_one_problem(
                    run_block_sets, blocks, run_correctness,
                    ref_correct_fams, rng,
                )
                for r in rows_b:
                    r["dataset"] = ds
                    r["problem_id"] = str(pid)
                b_rows.extend(rows_b)

            n_problems += 1
            elapsed = time.time() - t0
            print(f"  [{pi+1}/{len(problems)}] {pid}: "
                  f"n_runs={n_traj} corr={n_corr} "
                  f"a={len(rows_a) if 'A' in modules else '-'} "
                  f"b={len(rows_b) if 'B' in modules else '-'} "
                  f"({elapsed:.1f}s)")

    return a_rows, b_rows, n_problems


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate_module_a(a_rows: List[dict]) -> pd.DataFrame:
    if not a_rows:
        return pd.DataFrame()
    df = pd.DataFrame(a_rows)
    df = df.dropna(subset=["cohens_d"])

    agg = (
        df.groupby(["n", "metric"])["cohens_d"]
        .agg(mean_d="mean", std_d="std", n_obs="count")
        .reset_index()
    )
    agg["std_d"] = agg["std_d"].fillna(0.0)
    return agg.sort_values(["metric", "n"])


def aggregate_module_b(b_rows: List[dict]) -> pd.DataFrame:
    if not b_rows:
        return pd.DataFrame()
    df = pd.DataFrame(b_rows)

    agg = (
        df.groupby("n")
        .agg(
            mean_n_correct_families=("n_correct_families", "mean"),
            std_n_correct_families=("n_correct_families", "std"),
            mean_n_all_families=("n_all_families", "mean"),
            mean_coverage=("family_coverage", "mean"),
            std_coverage=("family_coverage", "std"),
            n_obs=("n_correct_families", "count"),
        )
        .reset_index()
    )
    agg["std_n_correct_families"] = agg["std_n_correct_families"].fillna(0.0)
    return agg.sort_values("n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run-number sufficiency analysis")
    parser.add_argument("--max-problems", type=int, default=0,
                        help="Max problems per cache (0=all)")
    parser.add_argument("--modules", nargs="+", default=["A", "B"],
                        choices=["A", "B"], help="Which modules to run")
    args = parser.parse_args()

    max_p = args.max_problems if args.max_problems > 0 else None
    modules = [m.upper() for m in args.modules]

    tables_dir = ensure_dir(OUTPUT_DIR / "tables")
    figures_dir = ensure_dir(OUTPUT_DIR / "figures")
    for d in ["reports", "tables", "figures"]:
        ensure_dir(DRAFT_ROOT / d)

    print("=" * 60)
    print("Run-Number Sufficiency Analysis")
    print(f"Modules: {modules}, max_problems: {max_p or 'all'}")
    print("=" * 60)

    t_global = time.time()
    a_rows, b_rows, n_problems = collect(max_p, modules)

    print(f"\n[aggregate] {n_problems} problems processed")
    a_summary = aggregate_module_a(a_rows)
    b_summary = aggregate_module_b(b_rows)

    # ── Save tables ──
    if not a_summary.empty:
        a_raw_path = tables_dir / f"module_a_d_by_N_{DATE_TAG}.csv"
        a_sum_path = tables_dir / f"module_a_d_summary_{DATE_TAG}.csv"
        pd.DataFrame(a_rows).to_csv(a_raw_path, index=False)
        a_summary.to_csv(a_sum_path, index=False)
        print(f"Wrote {a_sum_path}")

    if not b_summary.empty:
        b_raw_path = tables_dir / f"module_b_families_by_N_{DATE_TAG}.csv"
        b_sum_path = tables_dir / f"module_b_families_summary_{DATE_TAG}.csv"
        pd.DataFrame(b_rows).to_csv(b_raw_path, index=False)
        b_summary.to_csv(b_sum_path, index=False)
        print(f"Wrote {b_sum_path}")

    # ── Figures ──
    if not a_summary.empty and "A" in modules:
        fig_a = figures_dir / f"module_a_d_convergence_{DATE_TAG}.png"
        plot_module_a(a_summary, fig_a)
        if fig_a.exists():
            (DRAFT_ROOT / "figures" / fig_a.name).write_bytes(fig_a.read_bytes())

    if not b_summary.empty and "B" in modules:
        fig_b = figures_dir / f"module_b_family_saturation_{DATE_TAG}.png"
        plot_module_b(b_summary, fig_b)
        if fig_b.exists():
            (DRAFT_ROOT / "figures" / fig_b.name).write_bytes(fig_b.read_bytes())

    # ── Report ──
    report = build_report(a_summary, b_summary, n_problems)
    report_path = OUTPUT_DIR / f"report_run_N_sufficiency_{DATE_TAG}.md"
    report_path.write_text(report, encoding="utf-8")
    draft_report = DRAFT_ROOT / "reports" / report_path.name
    draft_report.write_text(report, encoding="utf-8")
    print(f"Wrote {report_path}")

    # ── Stdout summary ──
    elapsed_total = time.time() - t_global
    print(f"\n{'='*60}")
    print(f"Done in {elapsed_total:.0f}s. Results in {OUTPUT_DIR}")

    if not a_summary.empty:
        print("\n[Module A] d at N=64 vs N=512:")
        ref = a_summary[a_summary["n"] == 512].set_index("metric")
        n64 = a_summary[a_summary["n"] == 64].set_index("metric")
        for m in LABEL_FREE_METRICS:
            if m in ref.index and m in n64.index:
                d512 = float(ref.loc[m, "mean_d"])
                d64 = float(n64.loc[m, "mean_d"])
                rel = abs(d64 - d512) / max(abs(d512), 1e-6) * 100
                print(f"  {m}: d(512)={d512:+.3f} d(64)={d64:+.3f} rel_diff={rel:.1f}%")

    if not b_summary.empty:
        ref_b = b_summary[b_summary["n"] == 512]
        n64_b = b_summary[b_summary["n"] == 64]
        if len(ref_b) and len(n64_b):
            rf = float(ref_b["mean_n_correct_families"].iloc[0])
            n64f = float(n64_b["mean_n_correct_families"].iloc[0])
            cov64 = float(n64_b["mean_coverage"].iloc[0])
            print(f"\n[Module B] families at N=512: {rf:.2f}, N=64: {n64f:.2f} "
                  f"({n64f/rf*100:.1f}%), coverage: {cov64:.3f}")


if __name__ == "__main__":
    main()
