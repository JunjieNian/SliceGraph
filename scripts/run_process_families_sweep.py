# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Full-corpus hyperparameter × seed sweep for process families (v2).

Drives scripts/analyze_process_families.py's per-problem detection across
a grid of (jaccard_threshold, louvain_resolution, seed) values AND
(optionally) three community-detection algorithms at the default config.

Key design choice — load payloads once, detect many:
  Loading 1,455 payloads is the expensive step (~minutes).  Running Louvain
  on the already-built graph is milliseconds.  So we iterate
    (model, dataset, problem) → extract_run_block_sets(payload)
                              → build_covisitation_graph(...) per jaccard
                              → detect_families(...) per (resolution, seed)
  All in memory.  Subprocessing analyze_process_families.py per config would
  re-load payloads 80× and take ~hours.

Grid (default):
  jaccard_threshold   ∈ {0.02, 0.05, 0.10, 0.15}
  louvain_resolution  ∈ {0.5, 1.0, 1.5, 2.0}
  seed                ∈ {42, 7, 13, 99, 2024}
  → 4 × 4 × 5 = 80 configs

Plus an independent A.4 comparison at default config across 3 algorithms.

Outputs (drafts/current_campaign_20260403/tables/):
  process_families_full_corpus_sweep_{tag}.csv           — 80 rows, overall stats
  process_families_full_corpus_sweep_by_dataset_{tag}.csv — 80 × N_datasets
  process_families_full_corpus_sweep_by_model_{tag}.csv  — 80 × 3
  process_families_seed_stability_{tag}.csv             — 16 × (mean, std) over seeds
  process_families_sweep_delta_from_default_{tag}.csv   — per-problem delta
  process_families_algo_comparison_{tag}.csv            — 3-row A.4 comparison

Usage:
  # Smoke test: 3 problems/cache, 2 seeds → fast validation
  python3 scripts/run_process_families_sweep.py --max-problems-per-cache 3 --seeds 42,7

  # Full sweep (default): all problems, full grid
  python3 scripts/run_process_families_sweep.py
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import networkx as nx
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
    check_length_control,
    dataset_passes_filter,
    detect_families,
    extract_run_block_sets,
)
# CACHE_LISTS: configure with paths to your own model cache lists


# ---------------------------------------------------------------------------
# Grid definitions
# ---------------------------------------------------------------------------
DEFAULT_JACCARDS = [0.02, 0.05, 0.10, 0.15]
DEFAULT_RESOLUTIONS = [0.5, 1.0, 1.5, 2.0]
DEFAULT_SEEDS = [42, 7, 13, 99, 2024]
ALGOS = ["louvain", "greedy_modularity", "label_propagation"]


# ---------------------------------------------------------------------------
# Payload loading (once per problem, reused across configs)
# ---------------------------------------------------------------------------
def load_all_problem_payloads(
    max_problems_per_cache: int = 0,
    datasets_include: str = "non_code",
) -> List[Dict[str, Any]]:
    """Return a list of per-problem dicts, each with everything the
    inner detect loop needs — loaded **once** so we can re-run detection
    many times without re-building payloads.

    Each entry:
      {
        "model": str, "dataset": str, "problem_id": str,
        "run_block_sets": Dict[int, Set[int]],
        "blocks": List[dict],
        "run_correctness": Dict[int, bool],
        "trajectories": List[dict],
      }
    """
    entries: List[Dict[str, Any]] = []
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
                print(f"  [skip cache {ci}/{len(caches)}] {model}/{ds} excluded by filter={datasets_include}")
                continue
            cap = max_problems_per_cache if max_problems_per_cache > 0 else None
            problems = load_problems(cp, sep_up=SEP_UP, max_problems=cap)
            kept = 0
            for prob in problems:
                try:
                    payload = build_full_sequence_payload(
                        prob,
                        neighbor_k=6, mutual_knn=True,
                        dist_scale=0.35, max_nodes=2600,
                    )
                except Exception as exc:
                    print(f"    [payload error] {model}/{ds}/{prob.get('problem_id')}: {exc}")
                    continue
                topo = payload.get("topological_cot", {})
                trajs = topo.get("trajectories", [])
                if not trajs:
                    continue
                run_block_sets = extract_run_block_sets(payload)
                if len(run_block_sets) < 2:
                    continue
                run_correctness: Dict[int, bool] = {}
                for t in trajs:
                    rid = t.get("run_id")
                    if rid is not None:
                        run_correctness[int(rid)] = bool(t.get("is_correct", False))
                entries.append({
                    "model": model,
                    "dataset": ds,
                    "problem_id": str(prob["problem_id"]),
                    "run_block_sets": run_block_sets,
                    "blocks": payload.get("bcc_analysis", {}).get("blocks", []),
                    "run_correctness": run_correctness,
                    "trajectories": trajs,
                })
                kept += 1
            print(f"  [cache {ci}/{len(caches)}] {model}/{ds}: kept={kept}/{len(problems)} "
                  f"(elapsed={time.time() - t0:.1f}s)")

    print(f"[payloads loaded] total={len(entries)} elapsed={time.time() - t0:.1f}s")
    return entries


# ---------------------------------------------------------------------------
# Per-problem statistics at a single config
# ---------------------------------------------------------------------------
def _problem_stats_at_config(
    entry: Dict[str, Any],
    G: nx.Graph,
    resolution: float,
    seed: int,
    algo: str,
) -> Dict[str, Any]:
    """Detect families and compute the small set of stats the sweep needs."""
    fam = detect_families(
        G, entry["run_correctness"],
        resolution=resolution, seed=seed, algo=algo,
    )
    families = fam["families"]
    # length-explains ratio (delegated to the authoritative helper)
    length_explains = check_length_control(families, entry["trajectories"])
    # modularity
    modularity = math.nan
    if families and G.number_of_edges() > 0:
        try:
            parts = [set(f["members"]) for f in families]
            modularity = float(nx.community.modularity(G, parts, weight="weight"))
        except Exception:
            pass
    return {
        "n_families": fam["n_families"],
        "n_correct_only_families": fam["n_correct_only_families"],
        "modularity": modularity,
        "length_explains_ratio": length_explains,
    }


# ---------------------------------------------------------------------------
# Sweep engine
# ---------------------------------------------------------------------------
def run_sweep(
    entries: List[Dict[str, Any]],
    jaccards: Sequence[float],
    resolutions: Sequence[float],
    seeds: Sequence[int],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sweep (jt × res × seed) over all problems.

    Returns:
      full_per_problem: (config_id × problem) long DataFrame with per-problem stats
      overall:          one row per config — aggregate stats
      by_dataset:       (config × dataset) rows
      by_model:         (config × model)   rows
    """
    records: List[Dict[str, Any]] = []
    n_entries = len(entries)
    n_configs = len(jaccards) * len(resolutions) * len(seeds)
    print(f"[sweep] {n_entries} problems × {n_configs} configs = "
          f"{n_entries * n_configs} detections")

    # Group by jt so we only build the graph once per jt
    for jt in jaccards:
        t_jt = time.time()
        # Build per-entry graph at this jaccard threshold (then reuse across res/seed)
        graphs: List[nx.Graph] = []
        for entry in entries:
            G = build_covisitation_graph(
                entry["run_block_sets"], entry["blocks"], jaccard_threshold=jt,
            )
            graphs.append(G)
        t_graph = time.time() - t_jt
        print(f"  [jt={jt}] graphs built in {t_graph:.1f}s")

        for res in resolutions:
            for seed in seeds:
                t0 = time.time()
                for entry, G in zip(entries, graphs):
                    stats = _problem_stats_at_config(
                        entry, G,
                        resolution=res, seed=seed, algo="louvain",
                    )
                    records.append({
                        "jaccard_threshold": jt,
                        "louvain_resolution": res,
                        "seed": seed,
                        "model": entry["model"],
                        "dataset": entry["dataset"],
                        "problem_id": entry["problem_id"],
                        "n_families": stats["n_families"],
                        "n_correct_only_families": stats["n_correct_only_families"],
                        "modularity": stats["modularity"],
                        "length_explains_ratio": stats["length_explains_ratio"],
                    })
                print(f"    [jt={jt} res={res} seed={seed}] "
                      f"{n_entries} problems in {time.time() - t0:.1f}s")

    full = pd.DataFrame.from_records(records)
    overall = _aggregate_sweep(full, group_cols=["jaccard_threshold", "louvain_resolution", "seed"])
    by_dataset = _aggregate_sweep(
        full, group_cols=["jaccard_threshold", "louvain_resolution", "seed", "dataset"],
    )
    by_model = _aggregate_sweep(
        full, group_cols=["jaccard_threshold", "louvain_resolution", "seed", "model"],
    )
    return full, overall, by_dataset, by_model


def _aggregate_sweep(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Aggregate per-problem stats across the configured group columns."""
    rows = []
    for keys, grp in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["n_problems"] = int(len(grp))
        row["mean_n_families"] = float(grp["n_families"].mean())
        row["median_n_families"] = float(grp["n_families"].median())
        row["mean_n_correct_families"] = float(grp["n_correct_only_families"].mean())
        row["median_n_correct_families"] = float(grp["n_correct_only_families"].median())
        row["pct_multi_correct"] = float((grp["n_correct_only_families"] > 1).mean()) * 100.0
        row["mean_modularity"] = float(grp["modularity"].mean(skipna=True))
        row["mean_length_explains"] = float(grp["length_explains_ratio"].mean(skipna=True))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Derived tables
# ---------------------------------------------------------------------------
def build_seed_stability(overall: pd.DataFrame) -> pd.DataFrame:
    """For each (jt, res), aggregate across seeds: mean ± std of pct_multi_correct."""
    rows = []
    for (jt, res), grp in overall.groupby(["jaccard_threshold", "louvain_resolution"]):
        vals = grp["pct_multi_correct"].values
        rows.append({
            "jaccard_threshold": jt,
            "louvain_resolution": res,
            "n_seeds": int(len(vals)),
            "pct_multi_correct_mean": float(np.mean(vals)),
            "pct_multi_correct_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "pct_multi_correct_min": float(np.min(vals)),
            "pct_multi_correct_max": float(np.max(vals)),
            "mean_modularity_mean": float(grp["mean_modularity"].mean()),
            "mean_n_families_mean": float(grp["mean_n_families"].mean()),
        })
    return pd.DataFrame(rows)


def build_delta_from_default(full: pd.DataFrame) -> pd.DataFrame:
    """Per-problem stability metric: how much does n_correct_only_families
    deviate from the default-config value across the other 79 configs?
    """
    default_mask = (
        (full["jaccard_threshold"] == DEFAULT_JACCARD_THRESHOLD)
        & (full["louvain_resolution"] == DEFAULT_LOUVAIN_RESOLUTION)
        & (full["seed"] == DEFAULT_LOUVAIN_SEED)
    )
    default_df = full[default_mask].copy()
    default_map = {
        (r["model"], r["dataset"], r["problem_id"]): r["n_correct_only_families"]
        for _, r in default_df.iterrows()
    }

    rows = []
    for (model, dataset, pid), grp in full.groupby(["model", "dataset", "problem_id"]):
        default_val = default_map.get((model, dataset, pid))
        if default_val is None or not grp.size:
            continue
        vals = grp["n_correct_only_families"].values
        # Fraction of configs where the problem is still multi-correct
        n_configs = int(len(vals))
        n_multi = int((vals > 1).sum())
        rows.append({
            "model": model,
            "dataset": dataset,
            "problem_id": pid,
            "default_n_correct_families": int(default_val),
            "n_configs": n_configs,
            "n_multi_correct_configs": n_multi,
            "frac_multi_correct": n_multi / max(1, n_configs),
            "mean_n_correct_families": float(np.mean(vals)),
            "std_n_correct_families": float(np.std(vals, ddof=1)) if n_configs > 1 else 0.0,
            "max_minus_min": int(vals.max() - vals.min()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Algorithm comparison (A.4) — default config only, 3 algos
# ---------------------------------------------------------------------------
def run_algo_comparison(
    entries: List[Dict[str, Any]],
    jt: float = DEFAULT_JACCARD_THRESHOLD,
    resolution: float = DEFAULT_LOUVAIN_RESOLUTION,
    seed: int = DEFAULT_LOUVAIN_SEED,
) -> pd.DataFrame:
    """Run {louvain, greedy_modularity, label_propagation} at default config."""
    # Build graphs once at the default jaccard threshold
    graphs = [
        build_covisitation_graph(e["run_block_sets"], e["blocks"], jaccard_threshold=jt)
        for e in entries
    ]
    rows = []
    for algo in ALGOS:
        n_problems = 0
        pct_multi_count = 0
        n_families_list: List[int] = []
        n_correct_families_list: List[int] = []
        modularity_list: List[float] = []
        length_explains_list: List[float] = []
        t0 = time.time()
        for entry, G in zip(entries, graphs):
            stats = _problem_stats_at_config(entry, G, resolution=resolution, seed=seed, algo=algo)
            n_problems += 1
            if stats["n_correct_only_families"] > 1:
                pct_multi_count += 1
            n_families_list.append(stats["n_families"])
            n_correct_families_list.append(stats["n_correct_only_families"])
            if not math.isnan(stats["modularity"]):
                modularity_list.append(stats["modularity"])
            if not math.isnan(stats["length_explains_ratio"]):
                length_explains_list.append(stats["length_explains_ratio"])
        rows.append({
            "community_algo": algo,
            "jaccard_threshold": jt,
            "louvain_resolution": resolution,
            "seed": seed,
            "n_problems": n_problems,
            "pct_multi_correct": pct_multi_count / max(1, n_problems) * 100.0,
            "mean_n_families": float(np.mean(n_families_list)) if n_families_list else math.nan,
            "mean_n_correct_families": float(np.mean(n_correct_families_list)) if n_correct_families_list else math.nan,
            "mean_modularity": float(np.mean(modularity_list)) if modularity_list else math.nan,
            "mean_length_explains": float(np.mean(length_explains_list)) if length_explains_list else math.nan,
        })
        print(f"  [algo={algo}] pct_multi_correct={rows[-1]['pct_multi_correct']:.1f}% "
              f"mean_modularity={rows[-1]['mean_modularity']:.3f} "
              f"elapsed={time.time() - t0:.1f}s")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-corpus process families hyperparameter + seed sweep (v2)"
    )
    parser.add_argument("--date-tag", default="20260410")
    parser.add_argument(
        "--output-dir",
        default="drafts/current_campaign_20260403/tables",
        help="Destination directory for sweep CSV artefacts",
    )
    parser.add_argument(
        "--max-problems-per-cache", type=int, default=0,
        help="Cap per cache for smoke-test; 0 = full",
    )
    parser.add_argument(
        "--datasets-include", default="non_code",
        help="Dataset filter: 'all' | 'non_code' | 'code' | comma list",
    )
    parser.add_argument(
        "--jaccards",
        default=",".join(f"{v:g}" for v in DEFAULT_JACCARDS),
        help="Comma list of Jaccard thresholds",
    )
    parser.add_argument(
        "--resolutions",
        default=",".join(f"{v:g}" for v in DEFAULT_RESOLUTIONS),
        help="Comma list of Louvain resolutions",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(v) for v in DEFAULT_SEEDS),
        help="Comma list of seeds",
    )
    parser.add_argument(
        "--skip-algo-comparison", action="store_true",
        help="Do not run the A.4 algorithm comparison (faster sanity sweep)",
    )
    args = parser.parse_args()

    tag = args.date_tag
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    jaccards = _parse_float_list(args.jaccards)
    resolutions = _parse_float_list(args.resolutions)
    seeds = _parse_int_list(args.seeds)

    print(f"[config] tag={tag}")
    print(f"  jaccards={jaccards}")
    print(f"  resolutions={resolutions}")
    print(f"  seeds={seeds}")
    print(f"  datasets_include={args.datasets_include}")
    print(f"  max_problems_per_cache={args.max_problems_per_cache}")

    entries = load_all_problem_payloads(
        max_problems_per_cache=args.max_problems_per_cache,
        datasets_include=args.datasets_include,
    )
    if not entries:
        raise SystemExit("no problems loaded — check cache lists / filters")

    full, overall, by_dataset, by_model = run_sweep(entries, jaccards, resolutions, seeds)

    # Seed stability table
    seed_stab = build_seed_stability(overall)

    # Per-problem delta-from-default
    delta_df = build_delta_from_default(full)

    # Write primary sweep outputs
    full_csv = out_dir / f"process_families_full_corpus_sweep_{tag}.csv"
    by_ds_csv = out_dir / f"process_families_full_corpus_sweep_by_dataset_{tag}.csv"
    by_mod_csv = out_dir / f"process_families_full_corpus_sweep_by_model_{tag}.csv"
    seed_csv = out_dir / f"process_families_seed_stability_{tag}.csv"
    delta_csv = out_dir / f"process_families_sweep_delta_from_default_{tag}.csv"

    overall.to_csv(full_csv, index=False)
    by_dataset.to_csv(by_ds_csv, index=False)
    by_model.to_csv(by_mod_csv, index=False)
    seed_stab.to_csv(seed_csv, index=False)
    delta_df.to_csv(delta_csv, index=False)

    print(f"\n[write] {full_csv}")
    print(f"[write] {by_ds_csv}")
    print(f"[write] {by_mod_csv}")
    print(f"[write] {seed_csv}")
    print(f"[write] {delta_csv}")

    # A.4 algorithm comparison at default config
    if not args.skip_algo_comparison:
        print("\n[algo-comparison] default config, 3 community detection algorithms")
        algo_df = run_algo_comparison(entries)
        algo_csv = out_dir / f"process_families_algo_comparison_{tag}.csv"
        algo_df.to_csv(algo_csv, index=False)
        print(f"[write] {algo_csv}")

    # Quick summary
    default_row = overall[
        (overall["jaccard_threshold"] == DEFAULT_JACCARD_THRESHOLD)
        & (overall["louvain_resolution"] == DEFAULT_LOUVAIN_RESOLUTION)
        & (overall["seed"] == DEFAULT_LOUVAIN_SEED)
    ]
    print("\n[summary]")
    if not default_row.empty:
        r = default_row.iloc[0]
        print(f"  default (jt={DEFAULT_JACCARD_THRESHOLD}, res={DEFAULT_LOUVAIN_RESOLUTION}, "
              f"seed={DEFAULT_LOUVAIN_SEED}): "
              f"pct_multi_correct={r['pct_multi_correct']:.1f}%  "
              f"mean_modularity={r['mean_modularity']:.3f}  "
              f"n_problems={int(r['n_problems'])}")
    if len(overall) > 1:
        pmin = float(overall["pct_multi_correct"].min())
        pmax = float(overall["pct_multi_correct"].max())
        pmean = float(overall["pct_multi_correct"].mean())
        pstd = float(overall["pct_multi_correct"].std(ddof=1))
        print(f"  sweep range: pct_multi_correct ∈ [{pmin:.1f}%, {pmax:.1f}%] "
              f"mean±std = {pmean:.1f} ± {pstd:.1f}")
    # Seed-stability summary
    print("  seed stability (std of pct_multi_correct across 5 seeds at each (jt,res)):")
    for _, row in seed_stab.iterrows():
        print(f"    jt={row['jaccard_threshold']:g}, res={row['louvain_resolution']:g}: "
              f"{row['pct_multi_correct_mean']:.1f}% ± {row['pct_multi_correct_std']:.2f}pp "
              f"[{row['pct_multi_correct_min']:.1f}–{row['pct_multi_correct_max']:.1f}]")


if __name__ == "__main__":
    main()
