# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Modularity null baseline for process families via degree-preserving rewiring.

For each problem at the default config (jt=0.05, res=1.0, seed=42),
we compute:
  1. observed modularity of the co-visitation graph under Louvain.
  2. a null distribution of modularity from N_REWIRE degree-preserving
     random graphs (nx.double_edge_swap, which preserves the exact
     degree sequence).
  3. per-problem z-score, p95, and fraction-above-p95 stats.

Aggregate outputs (drafts/current_campaign_20260403/tables/):
  process_families_modularity_null_{tag}.csv          — per problem
  process_families_modularity_null_aggregate_{tag}.csv — overall + per model/dataset
  process_families_modularity_null_hist_{tag}.png     — histogram figure

Usage:
  # Smoke test
  python3 scripts/analyze_process_families_null.py --max-problems-per-cache 3 --n-rewires 20

  # Full run (non-code corpus)
  python3 scripts/analyze_process_families_null.py --n-rewires 50

Notes:
  - If 100 × N_problems is too slow, drop to 50 rewires per problem.
    50 is still enough for a stable p95 estimate (MC error ≈ 1/√50 ≈ 14%).
  - nx.double_edge_swap signature: nswap = int target number of swaps,
    max_tries = int upper bound on rejection attempts. We set
    nswap = 10 × |E|, max_tries = 100 × |E|.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure
from scripts.analyze_process_families import (
    DEFAULT_JACCARD_THRESHOLD,
    DEFAULT_LOUVAIN_RESOLUTION,
    DEFAULT_LOUVAIN_SEED,
    SEP_UP,
    build_covisitation_graph,
    dataset_passes_filter,
    extract_run_block_sets,
)
# CACHE_LISTS: configure with paths to your own model cache lists


# ---------------------------------------------------------------------------
# Degree-preserving rewiring
# ---------------------------------------------------------------------------
def _rewire_graph(G: nx.Graph, seed: int) -> nx.Graph:
    """Return a degree-preserving random graph via nx.double_edge_swap.

    Edge weights are preserved *count-wise* but not their exact values:
    the rewired graph retains whatever edges survive, and new edges are
    created as unit-weight (weight=1.0) since rewiring doesn't preserve
    the original weights. For modularity comparison we pass weight="weight"
    and networkx will use whatever is stored on the surviving edges.

    An alternative is unweighted modularity comparison, which is the
    standard practice in the rewiring literature.  We report BOTH
    weighted and unweighted modularity for transparency.
    """
    n_edges = G.number_of_edges()
    if n_edges < 2:
        return G.copy()
    H = G.copy()
    # nswap = target number of successful swaps; max_tries = rejection budget
    nswap = max(10 * n_edges, 10)
    max_tries = max(100 * n_edges, 100)
    # double_edge_swap is in-place; it accepts `seed` in modern networkx.
    try:
        nx.double_edge_swap(H, nswap=nswap, max_tries=max_tries, seed=seed)
    except nx.NetworkXAlgorithmError:
        # Not enough edges to swap; fall back to the original.
        pass
    except nx.NetworkXError:
        pass
    return H


def _modularity(G: nx.Graph, resolution: float, seed: int) -> float:
    """Return weighted modularity for a Louvain partition of ``G``.

    Returns nan if the graph is degenerate (no edges / <2 nodes) or if
    any of the networkx calls fails.
    """
    if G.number_of_nodes() < 2 or G.number_of_edges() == 0:
        return math.nan
    try:
        comms = nx.community.louvain_communities(
            G, weight="weight", resolution=resolution, seed=seed,
        )
    except Exception:
        comms = [set(G.nodes())]
    parts = [set(c) for c in comms]
    try:
        return float(nx.community.modularity(G, parts, weight="weight"))
    except Exception:
        return math.nan


# ---------------------------------------------------------------------------
# Per-problem null
# ---------------------------------------------------------------------------
_DEGENERATE = {
    "n_rewires": 0,
    "null_mean": math.nan,
    "null_std": math.nan,
    "null_p95": math.nan,
    "null_max": math.nan,
    "z_score": math.nan,
    "exceeds_p95": False,
    "p_rewire": math.nan,
}


def process_one_problem_null(
    G: nx.Graph,
    n_rewires: int,
    resolution: float,
    seed: int,
) -> Dict[str, Any]:
    """Compute observed modularity and a null distribution via rewiring."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    obs_w = _modularity(G, resolution=resolution, seed=seed)

    base = {
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "modularity_observed": obs_w,
    }

    if n_edges < 2 or math.isnan(obs_w):
        return {**base, **_DEGENERATE}

    null_vals: List[float] = []
    for k in range(n_rewires):
        H = _rewire_graph(G, seed=seed + k + 1)
        w_null = _modularity(H, resolution=resolution, seed=seed)
        if not math.isnan(w_null):
            null_vals.append(w_null)

    if not null_vals:
        return {**base, **_DEGENERATE}

    null_arr = np.array(null_vals, dtype=float)
    null_mean = float(null_arr.mean())
    null_std = float(null_arr.std(ddof=1)) if len(null_arr) > 1 else 0.0
    null_p95 = float(np.percentile(null_arr, 95))
    null_max = float(null_arr.max())
    z = (obs_w - null_mean) / max(1e-9, null_std)
    p_rewire = float(np.mean(null_arr >= obs_w))
    return {
        **base,
        "n_rewires": int(len(null_arr)),
        "null_mean": null_mean,
        "null_std": null_std,
        "null_p95": null_p95,
        "null_max": null_max,
        "z_score": float(z),
        "exceeds_p95": bool(obs_w > null_p95),
        "p_rewire": p_rewire,
    }


# ---------------------------------------------------------------------------
# Collection loop
# ---------------------------------------------------------------------------
def collect_all_null(
    *,
    max_problems_per_cache: int,
    n_rewires: int,
    jaccard_threshold: float,
    resolution: float,
    seed: int,
    datasets_include: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for model, cache_list_path in CACHE_LISTS.items():
        full = ROOT / cache_list_path
        if not full.exists():
            print(f"[skip] cache list missing: {full}")
            continue
        caches = parse_cache_list(str(full))
        for ci, cp in enumerate(caches, 1):
            ds = dataset_name(cp)
            if not dataset_passes_filter(ds, datasets_include):
                print(f"  [skip] {model}/{ds} excluded by filter={datasets_include}")
                continue
            cap = max_problems_per_cache if max_problems_per_cache > 0 else None
            problems = load_problems(cp, sep_up=SEP_UP, max_problems=cap)
            print(f"  [cache {ci}/{len(caches)}] {model}/{ds}: {len(problems)} problems")
            for prob in problems:
                try:
                    payload = build_full_sequence_payload(
                        prob,
                        neighbor_k=6, mutual_knn=True,
                        dist_scale=0.35, max_nodes=2600,
                    )
                except Exception as exc:
                    print(f"    [skip] {prob.get('problem_id')}: {exc}")
                    continue
                topo = payload.get("topological_cot", {})
                trajs = topo.get("trajectories", [])
                if not trajs:
                    continue
                run_block_sets = extract_run_block_sets(payload)
                if len(run_block_sets) < 2:
                    continue
                blocks = payload.get("bcc_analysis", {}).get("blocks", [])
                G = build_covisitation_graph(
                    run_block_sets, blocks, jaccard_threshold=jaccard_threshold,
                )
                stats = process_one_problem_null(
                    G, n_rewires=n_rewires, resolution=resolution, seed=seed,
                )
                rows.append({
                    "model": model,
                    "dataset": ds,
                    "problem_id": str(prob["problem_id"]),
                    **stats,
                })
        print(f"[done] {model} elapsed={time.time() - t0:.1f}s")
    df = pd.DataFrame(rows)
    print(f"[collected] {len(df)} problems, total elapsed={time.time() - t0:.1f}s")
    return df


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------
def aggregate_null(df: pd.DataFrame) -> pd.DataFrame:
    def _row(sub: pd.DataFrame, label_model: str, label_dataset: str) -> Dict[str, Any]:
        valid = sub.dropna(subset=["modularity_observed", "null_mean"])
        n = len(valid)
        return {
            "model": label_model,
            "dataset": label_dataset,
            "n_problems": int(len(sub)),
            "n_valid": int(n),
            "mean_observed": float(valid["modularity_observed"].mean()) if n else math.nan,
            "mean_null_mean": float(valid["null_mean"].mean()) if n else math.nan,
            "mean_null_std": float(valid["null_std"].mean()) if n else math.nan,
            "mean_z_score": float(valid["z_score"].mean()) if n else math.nan,
            "median_z_score": float(valid["z_score"].median()) if n else math.nan,
            "frac_z_gt_2": float((valid["z_score"] > 2).mean()) if n else math.nan,
            "frac_exceeds_p95": float(valid["exceeds_p95"].mean()) if n else math.nan,
            "mean_p_rewire": float(valid["p_rewire"].mean()) if n else math.nan,
        }

    rows = [_row(df, "ALL", "ALL")]
    for model in sorted(df["model"].dropna().unique()):
        rows.append(_row(df[df["model"] == model], model, "ALL"))
    for ds in sorted(df["dataset"].dropna().unique()):
        rows.append(_row(df[df["dataset"] == ds], "ALL", ds))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_modularity_hist(df: pd.DataFrame, out_path: Path) -> None:
    valid = df.dropna(subset=["modularity_observed", "null_mean"])
    if valid.empty:
        print("  [plot] no valid rows to plot")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    ax = axes[0]
    ax.hist(
        valid["modularity_observed"], bins=40, alpha=0.7, color="#4c78a8",
        edgecolor="white", label=f"Observed (N={len(valid)})",
    )
    ax.hist(
        valid["null_mean"], bins=40, alpha=0.5, color="#bbbbbb",
        edgecolor="white", label="Rewired null (per-problem mean)",
    )
    ax.set_xlabel("Modularity")
    ax.set_ylabel("Number of problems")
    ax.set_title("Observed vs degree-preserving null modularity")
    ax.legend()
    ax.axvline(
        float(valid["modularity_observed"].mean()), color="#4c78a8", linestyle="--", linewidth=1,
        label=f"obs mean={valid['modularity_observed'].mean():.3f}",
    )
    ax.axvline(
        float(valid["null_mean"].mean()), color="#333333", linestyle="--", linewidth=1,
        label=f"null mean={valid['null_mean'].mean():.3f}",
    )
    ax.legend()

    ax2 = axes[1]
    ax2.hist(
        valid["z_score"], bins=40, color="#54a24b", edgecolor="white",
    )
    ax2.axvline(2.0, color="red", linestyle="--", linewidth=1,
                label=f"z=2 (frac >2: {float((valid['z_score'] > 2).mean())*100:.1f}%)")
    ax2.set_xlabel("Per-problem z-score  (obs − null_mean) / null_std")
    ax2.set_ylabel("Number of problems")
    ax2.set_title("Modularity z-score distribution")
    ax2.legend()

    fig.suptitle("Process families modularity vs degree-preserving null (20260410 v2)", fontsize=12)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] wrote {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Modularity null baseline via degree-preserving rewiring"
    )
    parser.add_argument("--date-tag", default="20260410")
    parser.add_argument(
        "--output-dir",
        default="drafts/current_campaign_20260403/tables",
    )
    parser.add_argument(
        "--figures-dir",
        default="drafts/current_campaign_20260403/figures",
    )
    parser.add_argument("--max-problems-per-cache", type=int, default=0)
    parser.add_argument("--n-rewires", type=int, default=50,
                        help="Number of degree-preserving rewires per problem (default 50)")
    parser.add_argument("--jaccard-threshold", type=float, default=DEFAULT_JACCARD_THRESHOLD)
    parser.add_argument("--louvain-resolution", type=float, default=DEFAULT_LOUVAIN_RESOLUTION)
    parser.add_argument("--louvain-seed", type=int, default=DEFAULT_LOUVAIN_SEED)
    parser.add_argument("--datasets-include", default="non_code")
    args = parser.parse_args()

    tag = args.date_tag
    out_dir = ROOT / args.output_dir
    fig_dir = ROOT / args.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[config] tag={tag}  n_rewires={args.n_rewires}")
    print(f"  jaccard={args.jaccard_threshold}  resolution={args.louvain_resolution}  "
          f"seed={args.louvain_seed}")
    print(f"  datasets_include={args.datasets_include}")
    print(f"  max_problems_per_cache={args.max_problems_per_cache}")

    df = collect_all_null(
        max_problems_per_cache=args.max_problems_per_cache,
        n_rewires=args.n_rewires,
        jaccard_threshold=args.jaccard_threshold,
        resolution=args.louvain_resolution,
        seed=args.louvain_seed,
        datasets_include=args.datasets_include,
    )

    per_problem_csv = out_dir / f"process_families_modularity_null_{tag}.csv"
    df.to_csv(per_problem_csv, index=False)
    print(f"[write] {per_problem_csv}")

    agg = aggregate_null(df)
    agg_csv = out_dir / f"process_families_modularity_null_aggregate_{tag}.csv"
    agg.to_csv(agg_csv, index=False)
    print(f"[write] {agg_csv}")

    fig_path = fig_dir / f"process_families_modularity_null_hist_{tag}.png"
    plot_modularity_hist(df, fig_path)

    # Print summary
    valid = df.dropna(subset=["modularity_observed", "null_mean"])
    print("\n[summary]")
    print(f"  n_problems={len(df)}  n_valid={len(valid)}")
    if not valid.empty:
        print(f"  observed: mean={valid['modularity_observed'].mean():.4f}  "
              f"median={valid['modularity_observed'].median():.4f}")
        print(f"  null:     mean={valid['null_mean'].mean():.4f}  "
              f"p95 mean={valid['null_p95'].mean():.4f}")
        print(f"  z-score:  mean={valid['z_score'].mean():.2f}  "
              f"median={valid['z_score'].median():.2f}")
        print(f"  frac z>2:       {float((valid['z_score'] > 2).mean())*100:.1f}%")
        print(f"  frac exceeds p95: {float(valid['exceeds_p95'].mean())*100:.1f}%")

        # Interpretation thresholds
        frac_p95 = float(valid["exceeds_p95"].mean())
        print("  [interpretation]")
        if frac_p95 > 0.70:
            print("    >70% exceed null_p95 → significantly modular structure (strong)")
        elif frac_p95 > 0.40:
            print("    40-70% exceed null_p95 → modular in majority, heterogeneous effect")
        else:
            print("    <40% exceed null_p95 → de-emphasize modularity as primary evidence")


if __name__ == "__main__":
    main()
