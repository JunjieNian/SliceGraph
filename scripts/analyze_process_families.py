# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Process Families via Run-to-Block Co-visitation Graph + Community Detection.

Identifies distinct "process families" among runs by building a run-run
co-visitation graph (weighted Jaccard over shared non-trivial BCC blocks)
and running community detection (Louvain by default).

Key outputs:
  - Per-problem summary: n_families, n_correct_only_families, length_explains_ratio
  - Aggregate table: distribution across models/datasets
  - Fork table: decision_point blocks where families diverge
  - Distribution figure + markdown report

Usage:
    python3 scripts/analyze_process_families.py --max-problems-per-cache 3   # smoke
    python3 scripts/analyze_process_families.py --max-problems-per-cache 0   # full

Sensitivity sweep (20260410 v2):
    python3 scripts/analyze_process_families.py \
        --jaccard-threshold 0.10 \
        --louvain-resolution 1.5 \
        --louvain-seed 7 \
        --community-algo louvain

Filenames embed hyperparameters when they differ from the default
(jt=0.05, res=1.0, seed=42, algo=louvain), so multiple configurations
can coexist on disk without colliding with the original 20260410 outputs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure

from slicegraph.constants import SEP_UP, JACCARD_THRESHOLD, LOUVAIN_RESOLUTION, LOUVAIN_SEED
from slicegraph.process_families import (
    extract_run_block_sets,
    build_covisitation_graph,
    detect_families,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# CACHE_LISTS: configure with paths to your own model cache lists

# Paper uses only non-code datasets.
NON_CODE_DATASETS = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}

# Default community-detection hyperparameters; changing these breaks
# back-compat with already-committed downstream consumers.
DEFAULT_JACCARD_THRESHOLD = JACCARD_THRESHOLD
DEFAULT_LOUVAIN_RESOLUTION = LOUVAIN_RESOLUTION
DEFAULT_LOUVAIN_SEED = LOUVAIN_SEED
DEFAULT_COMMUNITY_ALGO = "louvain"


def is_default_config(
    jaccard_threshold: float,
    louvain_resolution: float,
    louvain_seed: int,
    community_algo: str,
) -> bool:
    """Is this exactly the back-compatible default config?"""
    return (
        math.isclose(jaccard_threshold, DEFAULT_JACCARD_THRESHOLD)
        and math.isclose(louvain_resolution, DEFAULT_LOUVAIN_RESOLUTION)
        and louvain_seed == DEFAULT_LOUVAIN_SEED
        and community_algo == DEFAULT_COMMUNITY_ALGO
    )


def config_suffix(
    jaccard_threshold: float,
    louvain_resolution: float,
    louvain_seed: int,
    community_algo: str,
) -> str:
    """Filename suffix embedding hyperparameters.

    Empty string for the default config (back-compat).
    Otherwise: `_jt{jt}_res{res}_seed{seed}_{algo}`.
    """
    if is_default_config(jaccard_threshold, louvain_resolution, louvain_seed, community_algo):
        return ""
    return (
        f"_jt{jaccard_threshold:g}_res{louvain_resolution:g}"
        f"_seed{louvain_seed}_{community_algo}"
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 4. Fork analysis: decision_point blocks where families diverge
# ---------------------------------------------------------------------------
def analyze_forks(
    families: List[dict],
    run_block_sets: Dict[int, Set[int]],
    block_info: List[dict],
) -> List[dict]:
    """For each decision_point block, which families pass through it
    and what are their downstream block distributions."""
    decision_blocks = [b for b in block_info if b.get("block_type") == "decision_point"]
    if not decision_blocks or not families:
        return []

    # Build run->family map
    run_to_family: Dict[int, int] = {}
    for fam in families:
        for rid in fam["members"]:
            run_to_family[rid] = fam["family_id"]

    fork_rows = []
    for db in decision_blocks:
        bid = db["block_id"]
        # Which runs pass through this decision block?
        families_through: Dict[int, int] = Counter()
        for rid, bset in run_block_sets.items():
            if bid in bset:
                fid = run_to_family.get(rid, -1)
                families_through[fid] += 1

        if len(families_through) < 2:
            continue  # no fork -- only one family uses this block

        fork_rows.append({
            "block_id": bid,
            "block_type": db.get("block_type", "decision_point"),
            "temporal_span": db.get("temporal_span", 0.0),
            "n_families_through": len(families_through),
            "families_through": dict(families_through),
            "total_runs_through": sum(families_through.values()),
        })

    return fork_rows


# ---------------------------------------------------------------------------
# 5. Length control: does family structure just recapitulate length?
# ---------------------------------------------------------------------------
def check_length_control(
    families: List[dict],
    trajectories: List[dict],
) -> float:
    """Between-family length variance / total variance.

    Returns ratio in [0,1]. Low = families are NOT just length clusters.
    """
    run_len = {t["run_id"]: t.get("n_steps", 0) for t in trajectories}
    if not families or not run_len:
        return math.nan

    all_lens = []
    family_means = []
    family_sizes = []
    for fam in families:
        fam_lens = [run_len.get(r, 0) for r in fam["members"] if r in run_len]
        if not fam_lens:
            continue
        all_lens.extend(fam_lens)
        family_means.append(np.mean(fam_lens))
        family_sizes.append(len(fam_lens))

    if len(all_lens) < 3 or len(family_means) < 2:
        return math.nan

    total_var = float(np.var(all_lens, ddof=1))
    if total_var < 1e-12:
        return math.nan

    grand_mean = np.mean(all_lens)
    between_var = sum(
        n * (m - grand_mean) ** 2 for n, m in zip(family_sizes, family_means)
    ) / max(1, len(all_lens) - 1)

    return float(between_var / total_var)


# ---------------------------------------------------------------------------
# Main per-problem processing
# ---------------------------------------------------------------------------
def process_one_problem(
    *,
    model: str,
    dataset: str,
    problem_id: str,
    payload: dict,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    louvain_resolution: float = DEFAULT_LOUVAIN_RESOLUTION,
    louvain_seed: int = DEFAULT_LOUVAIN_SEED,
    community_algo: str = DEFAULT_COMMUNITY_ALGO,
) -> Tuple[Optional[dict], List[dict]]:
    """Process a single problem. Returns (summary_row, fork_rows)."""
    topo = payload.get("topological_cot", {})
    trajectories = topo.get("trajectories", [])
    if not trajectories:
        return None, []

    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    non_trivial_blocks = [b for b in blocks if not b.get("is_trivial", False)]

    # 1. Extract run block sets
    run_block_sets = extract_run_block_sets(payload)
    if len(run_block_sets) < 2:
        return None, []

    # 2. Build correctness map
    run_correctness: Dict[int, bool] = {}
    for t in trajectories:
        rid = t.get("run_id")
        if rid is not None:
            run_correctness[int(rid)] = bool(t.get("is_correct", False))

    # 3. Build co-visitation graph
    G = build_covisitation_graph(run_block_sets, blocks, jaccard_threshold=jaccard_threshold)

    # 4. Detect families
    fam_result = detect_families(
        G, run_correctness,
        resolution=louvain_resolution,
        seed=louvain_seed,
        algo=community_algo,
    )
    families = fam_result["families"]
    correct_only_families = fam_result["correct_only_families"]

    # 5. Fork analysis
    fork_rows_raw = analyze_forks(families, run_block_sets, blocks)
    fork_rows = []
    for fr in fork_rows_raw:
        fork_rows.append({
            "model": model,
            "dataset": dataset,
            "problem_id": problem_id,
            **fr,
        })

    # 6. Length control
    length_explains_ratio = check_length_control(families, trajectories)

    # 7. Summary stats
    n_correct = sum(1 for c in run_correctness.values() if c)
    n_incorrect = sum(1 for c in run_correctness.values() if not c)

    # Compute modularity if possible
    modularity = math.nan
    if families and G.number_of_edges() > 0:
        partition = [set(f["members"]) for f in families]
        try:
            modularity = float(nx.community.modularity(G, partition, weight="weight"))
        except Exception:
            pass

    summary = {
        "model": model,
        "dataset": dataset,
        "problem_id": problem_id,
        "n_runs": len(run_correctness),
        "n_correct": n_correct,
        "n_incorrect": n_incorrect,
        "n_non_trivial_blocks": len(non_trivial_blocks),
        "n_graph_nodes": G.number_of_nodes(),
        "n_graph_edges": G.number_of_edges(),
        "n_families": fam_result["n_families"],
        "n_correct_only_families": fam_result["n_correct_only_families"],
        "modularity": modularity,
        "length_explains_ratio": length_explains_ratio,
        "n_decision_forks": len(fork_rows),
        "family_sizes": json.dumps([f["size"] for f in families]),
        "family_correct_ratios": json.dumps([round(f["correct_ratio"], 3) for f in families]),
        "correct_family_sizes": json.dumps([f["size"] for f in correct_only_families]),
    }
    return summary, fork_rows


# ---------------------------------------------------------------------------
# Data collection loop
# ---------------------------------------------------------------------------
def dataset_passes_filter(dataset: str, datasets_include: str) -> bool:
    """Filter a dataset name by the `--datasets-include` selector.

    Supported selectors:
      - "all"      -> keep everything
      - "non_code" -> keep only NON_CODE_DATASETS (paper default)
      - comma list (e.g. "aime24,aime25") -> exact match against provided names
    """
    sel = datasets_include.strip().lower()
    if sel in ("", "all"):
        return True
    if sel == "non_code":
        return dataset in NON_CODE_DATASETS
    # comma list
    wanted = {s.strip() for s in sel.split(",") if s.strip()}
    return dataset in wanted


# Private alias kept for any legacy in-module callers; tests may import either.
_dataset_passes_filter = dataset_passes_filter


# ---------------------------------------------------------------------------
# Aggregate table
# ---------------------------------------------------------------------------
def compute_aggregate(problem_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per model x dataset and overall."""
    if problem_df.empty:
        return pd.DataFrame()

    rows = []
    for (model, dataset), grp in problem_df.groupby(["model", "dataset"]):
        rows.append(_agg_row(grp, model=str(model), dataset=str(dataset)))
    # Overall
    rows.append(_agg_row(problem_df, model="ALL", dataset="ALL"))
    # Per model
    for model, grp in problem_df.groupby("model"):
        rows.append(_agg_row(grp, model=str(model), dataset="ALL"))
    return pd.DataFrame(rows)


def _agg_row(df: pd.DataFrame, model: str, dataset: str) -> dict:
    return {
        "model": model,
        "dataset": dataset,
        "n_problems": len(df),
        "mean_n_families": round(float(df["n_families"].mean()), 2),
        "median_n_families": round(float(df["n_families"].median()), 1),
        "mean_n_correct_families": round(float(df["n_correct_only_families"].mean()), 2),
        "median_n_correct_families": round(float(df["n_correct_only_families"].median()), 1),
        "pct_multi_correct_families": round(
            float((df["n_correct_only_families"] > 1).mean()) * 100, 1
        ),
        "mean_modularity": round(float(df["modularity"].mean()), 3),
        "mean_length_explains": round(float(df["length_explains_ratio"].mean()), 3),
        "pct_length_below_50": round(
            float((df["length_explains_ratio"] < 0.5).mean()) * 100, 1
        ),
        "mean_decision_forks": round(float(df["n_decision_forks"].mean()), 2),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_family_count_distribution(problem_df: pd.DataFrame, out_path: Path) -> None:
    """Histogram of n_families and n_correct_only_families."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    ax = axes[0]
    vals = problem_df["n_families"].dropna().values
    bins = np.arange(0.5, max(vals.max() + 1.5, 8), 1)
    ax.hist(vals, bins=bins, color="#4c78a8", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Number of process families")
    ax.set_ylabel("Number of problems")
    ax.set_title("All runs")
    ax.axvline(np.median(vals), color="red", linestyle="--", label=f"median={np.median(vals):.1f}")
    ax.legend()

    ax = axes[1]
    vals_c = problem_df["n_correct_only_families"].dropna().values
    bins_c = np.arange(0.5, max(vals_c.max() + 1.5, 8), 1)
    ax.hist(vals_c, bins=bins_c, color="#54a24b", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Number of correct-only families")
    ax.set_ylabel("Number of problems")
    ax.set_title("Correct runs only")
    ax.axvline(np.median(vals_c), color="red", linestyle="--", label=f"median={np.median(vals_c):.1f}")
    ax.legend()

    fig.suptitle("Process family count distribution", fontsize=13)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def markdown_table(df: pd.DataFrame, columns: Sequence[str]) -> str:
    subset = df.loc[:, list(columns)].copy()
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    body: List[str] = []
    for _, row in subset.iterrows():
        values = []
        for col in columns:
            v = row[col]
            if isinstance(v, float):
                values.append(f"{v:.3f}" if math.isfinite(v) else "nan")
            else:
                values.append(str(v))
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, divider] + body)


def build_report(
    problem_df: pd.DataFrame,
    agg_df: pd.DataFrame,
    fork_df: pd.DataFrame,
    figure_name: str,
    tag: str,
) -> str:
    overall = agg_df[(agg_df["model"] == "ALL") & (agg_df["dataset"] == "ALL")]
    if not overall.empty:
        o = overall.iloc[0]
    else:
        o = {k: math.nan for k in agg_df.columns}

    multi_correct_pct = o.get("pct_multi_correct_families", o["pct_multi_correct_families"] if isinstance(o, pd.Series) else math.nan)
    mean_len_explains = o.get("mean_length_explains", o["mean_length_explains"] if isinstance(o, pd.Series) else math.nan)
    pct_len_below = o.get("pct_length_below_50", o["pct_length_below_50"] if isinstance(o, pd.Series) else math.nan)

    lines = [
        f"# Process Families Report ({tag})",
        "",
        "## Method",
        "- Build run-run co-visitation graph: each run visits a set of non-trivial BCC blocks.",
        "- Edge weight = weighted Jaccard (blocks weighted by 1/response_coverage).",
        "- Community detection: Louvain (resolution=1.0, seed=42).",
        "- Correct-only subgraph: re-run Louvain on correct runs only.",
        "- Length control: between-family length variance / total variance.",
        "",
        "## Key Findings",
        f"- **{_fmt(multi_correct_pct)}% of problems** have >1 correct-only process family -> within-correct heterogeneity exists.",
        f"- Mean families per problem: {_fmt(o.get('mean_n_families', math.nan) if isinstance(o, pd.Series) else o.get('mean_n_families', math.nan))} (all), {_fmt(o.get('mean_n_correct_families', math.nan) if isinstance(o, pd.Series) else o.get('mean_n_correct_families', math.nan))} (correct-only).",
        f"- Mean length-explains ratio: {_fmt(mean_len_explains)} ({_fmt(pct_len_below)}% of problems < 0.5 -> families are NOT just length clusters).",
        f"- Mean decision forks per problem: {_fmt(o.get('mean_decision_forks', math.nan) if isinstance(o, pd.Series) else o.get('mean_decision_forks', math.nan))}.",
        "",
        "## Aggregate Table",
        "",
        markdown_table(agg_df, [
            "model", "dataset", "n_problems",
            "mean_n_families", "mean_n_correct_families",
            "pct_multi_correct_families",
            "mean_modularity", "mean_length_explains",
        ]),
        "",
        "## Interpretation",
        "- Multiple correct-only families confirm that *correct reasoning is not monolithic*.",
        "- Low length-explains ratios rule out the trivial explanation that families merely recapitulate output length.",
        "- Decision-point forks identify structural branching locations where alternative successful strategies diverge.",
        "- Failure motifs can be read off families with low correct_ratio; distinct failure families indicate multiple failure modes.",
        "",
        "## Figure",
        f"- `{figure_name}`",
        "",
        "## Paper Integration",
        "- **RQ3**: \"Do correct runs follow a single process, or are there distinct successful strategies?\"",
        "- Section A: Within-correct heterogeneity (>1 correct family in X% of problems).",
        "- Section B: Failure motifs (families with low correct_ratio).",
        "- Baseline comparison: this is a pure graph-topology finding; no primitive features required.",
    ]
    return "\n".join(lines) + "\n"


def _fmt(v) -> str:
    if isinstance(v, float) and math.isfinite(v):
        return f"{v:.2f}"
    if isinstance(v, (int, np.integer)):
        return str(v)
    return str(v)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Process families analysis via run-block co-visitation graph")
    parser.add_argument("--output-root", default="results/process_families/20260410_process_families",
                        help="Output root directory")
    parser.add_argument("--draft-root", default="drafts/current_campaign_20260403",
                        help="Draft campaign root")
    parser.add_argument("--date-tag", default="20260410", help="Date tag for outputs")
    parser.add_argument("--max-problems-per-cache", type=int, default=0,
                        help="Cap per cache for smoke test; 0 = full")
    parser.add_argument(
        "--jaccard-threshold", type=float, default=DEFAULT_JACCARD_THRESHOLD,
        help=f"Weighted-Jaccard edge threshold (default {DEFAULT_JACCARD_THRESHOLD})",
    )
    parser.add_argument(
        "--louvain-resolution", type=float, default=DEFAULT_LOUVAIN_RESOLUTION,
        help=f"Louvain/greedy-modularity resolution (default {DEFAULT_LOUVAIN_RESOLUTION})",
    )
    parser.add_argument(
        "--louvain-seed", type=int, default=DEFAULT_LOUVAIN_SEED,
        help=f"Community-detection seed (default {DEFAULT_LOUVAIN_SEED})",
    )
    parser.add_argument(
        "--community-algo",
        choices=["louvain", "greedy_modularity", "label_propagation"],
        default=DEFAULT_COMMUNITY_ALGO,
        help=f"Community-detection algorithm (default {DEFAULT_COMMUNITY_ALGO})",
    )
    parser.add_argument(
        "--datasets-include", default="all",
        help="Dataset filter: 'all' | 'non_code' | 'code' | comma list (default all)",
    )
    args = parser.parse_args()

    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("The collect_all() data loop references internal infrastructure")
    print("(alignment_lite, batch_export_analysis, knn_viz_server) that is")
    print("not included. See README.md for details on running with your own data.")


if __name__ == "__main__":
    main()
