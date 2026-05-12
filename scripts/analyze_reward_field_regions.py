# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Reward-aware high-value region analysis on SliceGraph.

This script redoes the old "pivotal blocks" analysis with two upgrades:

1. RewardFlow-style propagation:
   - Use terminal correctness as a block-level reward seed.
   - Build a block graph from the block-cut tree plus observed temporal
     transitions.
   - Diffuse the seed into a continuous reward field over non-trivial
     BCC blocks.

2. StaCQ-style reachable high-value analysis:
   - For each run prefix, ask not only whether a high-value region
     exists globally, but whether it is close / reachable from the
     current block set.
   - Measure entry time, dwell, escape, recovery, and reachable mass.

To keep comparison fair with the old pivotal-block pipeline, the main
run-level metrics are computed from leave-one-out (LOO) reward seeds:
the label of run ``r`` never contributes to the reward field used to
score run ``r``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure

from slicegraph.constants import SEP_UP
from slicegraph.process_families import extract_run_block_sets
from slicegraph.typed_state_mdp import cohens_d
from slicegraph.reward_field import (
    nontrivial_block_info,
    reconstruct_run_sequences,
    build_run_correctness,
    build_visit_sets,
    build_block_graph,
    build_transition_matrix,
    compute_seed_vector,
    diffuse_reward_field,
    make_core_mask,
)

# CACHE_LISTS: configure with paths to your own model cache lists

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


DEFAULT_MAX_PROBLEMS = 20
DEFAULT_MIN_RUN_SUPPORT = 3
DEFAULT_PROPAGATION_ALPHA = 0.65
DEFAULT_PROPAGATION_STEPS = 24
DEFAULT_SUPPORT_SHRINK_EXP = 0.5
DEFAULT_CORE_POS_Q = 0.75
DEFAULT_REACHABLE_HOPS = 2
DEFAULT_PREFIX_THRESHOLD = 0.3


METRIC_SPECS: List[Dict[str, Any]] = [
    {
        "metric": "mean_field_score",
        "label": "Mean propagated field",
        "higher_is_better": True,
    },
    {
        "metric": "core_dwell_ratio",
        "label": "High-value core dwell",
        "higher_is_better": True,
    },
    {
        "metric": "entry_progress_core",
        "label": "Entry progress to core",
        "higher_is_better": False,
    },
    {
        "metric": "escape_rate",
        "label": "Escape rate from core",
        "higher_is_better": False,
    },
    {
        "metric": "correction_return",
        "label": "Return after escape",
        "higher_is_better": True,
    },
    {
        "metric": "reachable_mass_h2_mean",
        "label": "Mean reachable positive mass",
        "higher_is_better": True,
    },
    {
        "metric": "reachable_mass_h2_prefix_0_3",
        "label": "Prefix reachable positive mass",
        "higher_is_better": True,
    },
    {
        "metric": "dist_to_core_prefix_0_3",
        "label": "Prefix distance to core",
        "higher_is_better": False,
    },
]

PRIMARY_METRIC_KEYS = {"mean_field_score", "entry_progress_core"}

ROBUSTNESS_CONFIGS = [
    {"label": "alpha_0.50", "propagation_alpha": 0.50, "core_pos_q": 0.75},
    {"label": "alpha_0.80", "propagation_alpha": 0.80, "core_pos_q": 0.75},
    {"label": "coreq_0.50", "propagation_alpha": 0.65, "core_pos_q": 0.50},
    {"label": "coreq_0.90", "propagation_alpha": 0.65, "core_pos_q": 0.90},
]

_METRIC_SIGN_MAP: Dict[str, float] = {}
for _spec in METRIC_SPECS:
    _METRIC_SIGN_MAP[_spec["metric"]] = 1.0 if _spec["higher_is_better"] else -1.0


def choose_primary_block(block_ids: Sequence[int], block_meta: Dict[int, dict]) -> Optional[int]:
    bids = [int(bid) for bid in block_ids if int(bid) in block_meta]
    if not bids:
        return None
    return max(
        bids,
        key=lambda bid: (
            int(block_meta[bid].get("n_nodes", 0)),
            int(block_meta[bid].get("n_unique_runs", 0)),
            -int(block_meta[bid].get("min_pos", 0)),
            -int(bid),
        ),
    )


def all_pairs_shortest_paths(
    nodes: Sequence[int],
    adjacency: Dict[int, Set[int]],
) -> Dict[int, Dict[int, int]]:
    dists: Dict[int, Dict[int, int]] = {}
    for source in nodes:
        source = int(source)
        seen = {source: 0}
        queue = [source]
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            base = seen[cur]
            for nbr in adjacency.get(cur, set()):
                nbr = int(nbr)
                if nbr in seen:
                    continue
                seen[nbr] = base + 1
                queue.append(nbr)
        dists[source] = seen
    return dists


def graph_diameter(distances: Dict[int, Dict[int, int]]) -> int:
    max_dist = 0
    for seen in distances.values():
        if seen:
            max_dist = max(max_dist, max(seen.values()))
    return max_dist


def normalize_distance(
    distance: Optional[int],
    *,
    max_distance: int,
) -> float:
    if distance is None or not math.isfinite(distance):
        return 1.0
    return float(min(1.0, distance / max(1, max_distance)))


def min_distance_to_core(
    block_ids: Iterable[int],
    core_bids: Set[int],
    distances: Dict[int, Dict[int, int]],
) -> Optional[int]:
    bids = [int(bid) for bid in block_ids]
    if not bids or not core_bids:
        return None
    best: Optional[int] = None
    for bid in bids:
        seen = distances.get(int(bid), {})
        for target in core_bids:
            dist = seen.get(int(target))
            if dist is None:
                continue
            if best is None or dist < best:
                best = dist
    return best


def reachable_positive_mass(
    block_ids: Iterable[int],
    nodes: Sequence[int],
    node_to_idx: Dict[int, int],
    positive_field: np.ndarray,
    distances: Dict[int, Dict[int, int]],
    *,
    hops: int,
) -> float:
    total_positive = float(np.sum(np.maximum(positive_field, 0.0)))
    if total_positive <= 1e-12:
        return 0.0
    allowed: Set[int] = set()
    for bid in block_ids:
        seen = distances.get(int(bid), {})
        for target, dist in seen.items():
            if dist <= hops:
                allowed.add(int(target))
    if not allowed:
        return 0.0
    mass = 0.0
    for bid in allowed:
        idx = node_to_idx.get(int(bid))
        if idx is None:
            continue
        mass += max(0.0, float(positive_field[idx]))
    return float(min(1.0, mass / total_positive))


def summarize_run_metrics(
    *,
    seq: Sequence[dict],
    field: np.ndarray,
    core_mask: np.ndarray,
    nodes: Sequence[int],
    node_to_idx: Dict[int, int],
    distances: Dict[int, Dict[int, int]],
    max_distance: int,
    reachable_hops: int,
    prefix_threshold: float,
) -> Dict[str, float]:
    if not seq:
        return {
            "mean_field_score": math.nan,
            "core_dwell_ratio": math.nan,
            "entry_progress_core": math.nan,
            "escape_rate": math.nan,
            "correction_return": math.nan,
            "reachable_mass_h2_mean": math.nan,
            "reachable_mass_h2_prefix_0_3": math.nan,
            "dist_to_core_prefix_0_3": math.nan,
        }

    core_bids = {int(nodes[idx]) for idx, flag in enumerate(core_mask) if bool(flag)}
    field_scores: List[float] = []
    in_core_flags: List[bool] = []
    reachable_vals: List[float] = []
    prefix_reachable_vals: List[float] = []
    prefix_dist_vals: List[float] = []
    entry_progress = 1.0
    entered = False

    for step in seq:
        bids = tuple(int(bid) for bid in step.get("block_ids", ()))
        if not bids:
            continue
        current_scores = [
            float(field[node_to_idx[bid]])
            for bid in bids
            if bid in node_to_idx
        ]
        if not current_scores:
            continue
        in_core = any(core_mask[node_to_idx[bid]] for bid in bids if bid in node_to_idx)
        if in_core and not entered:
            entry_progress = float(step.get("progress", 1.0))
            entered = True
        field_scores.append(max(current_scores))
        in_core_flags.append(bool(in_core))
        reachable = reachable_positive_mass(
            bids, nodes, node_to_idx, field, distances, hops=reachable_hops,
        )
        reachable_vals.append(reachable)
        if float(step.get("progress", 0.0)) <= prefix_threshold:
            prefix_reachable_vals.append(reachable)
            prefix_dist = min_distance_to_core(bids, core_bids, distances)
            prefix_dist_vals.append(
                normalize_distance(prefix_dist, max_distance=max_distance)
            )

    if not field_scores:
        return {
            "mean_field_score": math.nan,
            "core_dwell_ratio": math.nan,
            "entry_progress_core": math.nan,
            "escape_rate": math.nan,
            "correction_return": math.nan,
            "reachable_mass_h2_mean": math.nan,
            "reachable_mass_h2_prefix_0_3": math.nan,
            "dist_to_core_prefix_0_3": math.nan,
        }

    dwell_ratio = float(np.mean(in_core_flags)) if in_core_flags else math.nan

    departures = 0
    escapes = 0
    for prev_flag, cur_flag in zip(in_core_flags[:-1], in_core_flags[1:]):
        if prev_flag:
            departures += 1
            if not cur_flag:
                escapes += 1
    escape_rate = float(escapes / departures) if departures > 0 else math.nan

    correction_return = math.nan
    seen_entry = False
    seen_exit = False
    for flag in in_core_flags:
        if flag and not seen_entry:
            seen_entry = True
            continue
        if seen_entry and not flag:
            seen_exit = True
            continue
        if seen_exit and flag:
            correction_return = 1.0
            break
    if seen_exit and math.isnan(correction_return):
        correction_return = 0.0

    if not prefix_reachable_vals and reachable_vals:
        prefix_reachable_vals = [reachable_vals[0]]
    if not prefix_dist_vals:
        prefix_dist_vals = [1.0]

    return {
        "mean_field_score": round(float(np.mean(field_scores)), 4),
        "core_dwell_ratio": round(dwell_ratio, 4) if math.isfinite(dwell_ratio) else math.nan,
        "entry_progress_core": round(float(entry_progress), 4),
        "escape_rate": round(escape_rate, 4) if math.isfinite(escape_rate) else math.nan,
        "correction_return": round(correction_return, 4) if math.isfinite(correction_return) else math.nan,
        "reachable_mass_h2_mean": round(float(np.mean(reachable_vals)), 4),
        "reachable_mass_h2_prefix_0_3": round(float(np.mean(prefix_reachable_vals)), 4),
        "dist_to_core_prefix_0_3": round(float(np.min(prefix_dist_vals)), 4),
    }


def build_global_block_rows(
    *,
    model: str,
    dataset: str,
    problem_id: str,
    nodes: Sequence[int],
    block_meta: Dict[int, dict],
    global_seed: np.ndarray,
    global_field: np.ndarray,
    global_core: np.ndarray,
) -> List[dict]:
    rows: List[dict] = []
    for idx, bid in enumerate(nodes):
        meta = block_meta[int(bid)]
        rows.append(
            {
                "model": model,
                "dataset": dataset,
                "problem_id": problem_id,
                "block_id": int(bid),
                "block_type": meta.get("block_type", "unknown"),
                "n_nodes": int(meta.get("n_nodes", 0)),
                "n_unique_runs": int(meta.get("n_unique_runs", 0)),
                "response_coverage": float(meta.get("response_coverage", 0.0)),
                "correctness_ratio": float(meta.get("correctness_ratio", 0.0)),
                "min_pos": int(meta.get("min_pos", 0)),
                "max_pos": int(meta.get("max_pos", 0)),
                "seed_reward": round(float(global_seed[idx]), 4),
                "propagated_reward": round(float(global_field[idx]), 4),
                "is_high_value_core": int(bool(global_core[idx])),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Null shuffle control
# ---------------------------------------------------------------------------

def compute_null_for_problem(
    *,
    run_rows: List[dict],
    n_shuffles: int,
    rng_seed: int,
    target_metrics: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    """Label-permutation null: keep LOO metrics fixed, shuffle labels."""
    rng = np.random.default_rng(rng_seed)
    labels = np.array([bool(r["is_correct"]) for r in run_rows], dtype=bool)
    metric_arrays: Dict[str, np.ndarray] = {}
    metric_valid: Dict[str, np.ndarray] = {}
    for m in target_metrics:
        vals = np.array([r.get(m, math.nan) for r in run_rows], dtype=float)
        valid = np.isfinite(vals)
        metric_arrays[m] = vals
        metric_valid[m] = valid

    d_per_metric: Dict[str, List[float]] = {m: [] for m in target_metrics}

    for _ in range(n_shuffles):
        shuffled = rng.permutation(labels)
        n_correct = int(shuffled.sum())
        n_wrong = len(shuffled) - n_correct
        if n_correct < 2 or n_wrong < 2:
            continue

        for m in target_metrics:
            vals = metric_arrays[m]
            valid = metric_valid[m]
            c = vals[shuffled & valid]
            w = vals[~shuffled & valid]
            if len(c) >= 2 and len(w) >= 2:
                raw_d = cohens_d(c, w)
                oriented_d = raw_d * _METRIC_SIGN_MAP.get(m, 1.0)
                d_per_metric[m].append(oriented_d)

    result: Dict[str, Dict[str, float]] = {}
    for m in target_metrics:
        ds = d_per_metric[m]
        if ds:
            result[m] = {
                "mean_d": float(np.mean(ds)),
                "std_d": float(np.std(ds, ddof=0)),
                "n_shuffles": len(ds),
            }
        else:
            result[m] = {"mean_d": math.nan, "std_d": math.nan, "n_shuffles": 0}
    return result


# ---------------------------------------------------------------------------
# Per-problem processing
# ---------------------------------------------------------------------------

def process_one_problem(
    *,
    model: str,
    dataset: str,
    problem_id: str,
    prob: dict,
    payload: dict,
    min_run_support: int,
    propagation_alpha: float,
    propagation_steps: int,
    support_shrink_exp: float,
    core_pos_q: float,
    reachable_hops: int,
    prefix_threshold: float,
    n_shuffles: int = 0,
    rng_seed: int = 42,
    robustness_sweep: bool = False,
) -> Tuple[Optional[dict], List[dict], List[dict], List[dict], str]:
    """Returns (problem_row, block_rows, run_rows, robustness_rows, skip_reason)."""
    run_sequences = reconstruct_run_sequences(prob, payload)
    block_meta = nontrivial_block_info(payload)
    if not run_sequences:
        return None, [], [], [], "no_run_sequences"
    if not block_meta:
        return None, [], [], [], "no_nontrivial_blocks"

    run_correctness = build_run_correctness(payload)
    if not run_correctness:
        return None, [], [], [], "no_run_correctness"
    n_runs = len(run_correctness)
    n_correct = sum(1 for rid in run_correctness if run_correctness[rid])
    n_wrong = n_runs - n_correct
    if n_correct < min_run_support or n_wrong < min_run_support:
        return None, [], [], [], "degenerate_correctness"

    run_block_sets, block_run_sets = build_visit_sets(run_sequences)
    nodes = sorted(block_meta)
    adjacency = build_block_graph(payload, run_sequences)
    if not nodes:
        return None, [], [], [], "empty_block_graph"
    transition_matrix, node_to_idx = build_transition_matrix(nodes, adjacency)
    distances = all_pairs_shortest_paths(nodes, adjacency)
    max_distance = graph_diameter(distances)

    global_seed = compute_seed_vector(
        run_id=None, nodes=nodes, block_run_sets=block_run_sets,
        run_correctness=run_correctness,
        min_run_support=min_run_support,
        support_shrink_exp=support_shrink_exp,
    )
    global_field = diffuse_reward_field(
        global_seed, transition_matrix,
        alpha=propagation_alpha, n_steps=propagation_steps,
    )
    global_core = make_core_mask(global_field, positive_quantile=core_pos_q)

    block_rows = build_global_block_rows(
        model=model, dataset=dataset, problem_id=problem_id,
        nodes=nodes, block_meta=block_meta,
        global_seed=global_seed, global_field=global_field,
        global_core=global_core,
    )

    # --- LOO run-level metrics (main analysis) ---
    run_rows: List[dict] = []
    for rid in sorted(run_correctness):
        seq = run_sequences.get(rid, [])
        if not seq:
            continue
        loo_seed = compute_seed_vector(
            run_id=rid, nodes=nodes, block_run_sets=block_run_sets,
            run_correctness=run_correctness,
            min_run_support=min_run_support,
            support_shrink_exp=support_shrink_exp,
        )
        loo_field = diffuse_reward_field(
            loo_seed, transition_matrix,
            alpha=propagation_alpha, n_steps=propagation_steps,
        )
        loo_core = make_core_mask(loo_field, positive_quantile=core_pos_q)
        metrics = summarize_run_metrics(
            seq=seq, field=loo_field, core_mask=loo_core,
            nodes=nodes, node_to_idx=node_to_idx,
            distances=distances, max_distance=max_distance,
            reachable_hops=reachable_hops,
            prefix_threshold=prefix_threshold,
        )
        run_rows.append(
            {
                "model": model, "dataset": dataset, "problem_id": problem_id,
                "run_id": int(rid),
                "is_correct": bool(run_correctness[rid]),
                "n_seq_states": int(len(seq)),
                **metrics,
            }
        )

    if not run_rows:
        return None, [], [], [], "no_run_rows"

    # --- Problem-level summary ---
    problem_row: Dict[str, Any] = {
        "model": model, "dataset": dataset, "problem_id": problem_id,
        "n_runs": int(n_runs), "n_correct": int(n_correct), "n_wrong": int(n_wrong),
        "n_nontrivial_blocks": int(len(nodes)),
        "n_graph_edges": int(sum(len(v) for v in adjacency.values()) // 2),
        "positive_block_fraction": round(float(np.mean(global_field > 0)), 4),
        "core_block_fraction": round(float(np.mean(global_core)), 4),
        "max_graph_distance": int(max_distance),
    }

    # --- Null shuffle ---
    target_metrics = sorted(PRIMARY_METRIC_KEYS)
    if n_shuffles > 0:
        null_stats = compute_null_for_problem(
            run_rows=run_rows, n_shuffles=n_shuffles,
            rng_seed=rng_seed, target_metrics=target_metrics,
        )
        for m in target_metrics:
            stats = null_stats.get(m, {})
            problem_row[f"null_mean_d_{m}"] = stats.get("mean_d", math.nan)
            problem_row[f"null_std_d_{m}"] = stats.get("std_d", math.nan)

    # --- Robustness sweep ---
    robustness_rows: List[dict] = []
    if robustness_sweep:
        for config in ROBUSTNESS_CONFIGS:
            alt_field = diffuse_reward_field(
                global_seed, transition_matrix,
                alpha=config["propagation_alpha"], n_steps=propagation_steps,
            )
            alt_core = make_core_mask(alt_field, positive_quantile=config["core_pos_q"])
            for rid in sorted(run_correctness):
                seq = run_sequences.get(rid, [])
                if not seq:
                    continue
                metrics = summarize_run_metrics(
                    seq=seq, field=alt_field, core_mask=alt_core,
                    nodes=nodes, node_to_idx=node_to_idx,
                    distances=distances, max_distance=max_distance,
                    reachable_hops=reachable_hops,
                    prefix_threshold=prefix_threshold,
                )
                row: Dict[str, Any] = {
                    "config_label": config["label"],
                    "model": model, "dataset": dataset, "problem_id": problem_id,
                    "run_id": int(rid),
                    "is_correct": bool(run_correctness[rid]),
                }
                for m in target_metrics:
                    row[m] = metrics.get(m, math.nan)
                robustness_rows.append(row)

    return problem_row, block_rows, run_rows, robustness_rows, ""


def compute_metric_tables(
    run_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: List[dict] = []
    problem_gap_rows: List[dict] = []

    for spec in METRIC_SPECS:
        metric = spec["metric"]
        higher_is_better = bool(spec["higher_is_better"])
        sign = 1.0 if higher_is_better else -1.0
        sub = run_df[["model", "dataset", "problem_id", "run_id", "is_correct", metric]].dropna().copy()
        if sub.empty:
            summary_rows.append(
                {
                    "metric": metric, "label": spec["label"],
                    "n_runs": 0, "correct_mean": math.nan,
                    "incorrect_mean": math.nan, "pooled_gap": math.nan,
                    "pooled_cohens_d": math.nan, "oriented_cohens_d": math.nan,
                    "problem_mean_gap": math.nan, "problem_direction_rate": math.nan,
                }
            )
            continue

        correct = sub.loc[sub["is_correct"] == 1, metric].to_numpy(dtype=float)
        incorrect = sub.loc[sub["is_correct"] == 0, metric].to_numpy(dtype=float)
        pooled_gap = float(np.mean(correct) - np.mean(incorrect)) if len(correct) and len(incorrect) else math.nan
        pooled_d = cohens_d(correct, incorrect)

        per_problem_gaps: List[float] = []
        per_problem_matches: List[float] = []
        for (model_v, dataset_v, problem_id_v), group in sub.groupby(["model", "dataset", "problem_id"], sort=True):
            pos = group.loc[group["is_correct"] == 1, metric].to_numpy(dtype=float)
            neg = group.loc[group["is_correct"] == 0, metric].to_numpy(dtype=float)
            if len(pos) == 0 or len(neg) == 0:
                continue
            gap = float(np.mean(pos) - np.mean(neg))
            per_problem_gaps.append(gap)
            if gap != 0.0:
                per_problem_matches.append(float(np.sign(gap) == sign))
            else:
                per_problem_matches.append(0.5)
            problem_gap_rows.append(
                {
                    "metric": metric, "label": spec["label"],
                    "model": model_v, "dataset": dataset_v,
                    "problem_id": problem_id_v,
                    "correct_mean": float(np.mean(pos)),
                    "incorrect_mean": float(np.mean(neg)),
                    "problem_gap": gap,
                }
            )

        summary_rows.append(
            {
                "metric": metric, "label": spec["label"],
                "n_runs": int(len(sub)),
                "correct_mean": round(float(np.mean(correct)), 4) if len(correct) else math.nan,
                "incorrect_mean": round(float(np.mean(incorrect)), 4) if len(incorrect) else math.nan,
                "pooled_gap": round(pooled_gap, 4) if math.isfinite(pooled_gap) else math.nan,
                "pooled_cohens_d": round(pooled_d, 4) if math.isfinite(pooled_d) else math.nan,
                "oriented_cohens_d": round(sign * pooled_d, 4) if math.isfinite(pooled_d) else math.nan,
                "problem_mean_gap": round(float(np.mean(per_problem_gaps)), 4) if per_problem_gaps else math.nan,
                "problem_direction_rate": round(float(np.mean(per_problem_matches)), 4) if per_problem_matches else math.nan,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    problem_gap_df = pd.DataFrame(problem_gap_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values("oriented_cohens_d", ascending=False).reset_index(drop=True)
    return summary_df, problem_gap_df


def compute_pooled_null(
    run_df: pd.DataFrame,
    *,
    n_shuffles: int,
    rng_seed: int,
    target_metrics: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    """Pooled label-permutation null over the full run table."""
    rng = np.random.default_rng(rng_seed)
    is_correct = run_df["is_correct"].values.astype(bool)

    problem_groups: List[np.ndarray] = []
    for _, group in run_df.groupby(["model", "dataset", "problem_id"], sort=False):
        problem_groups.append(group.index.to_numpy())

    metric_vals: Dict[str, np.ndarray] = {}
    metric_valid: Dict[str, np.ndarray] = {}
    for m in target_metrics:
        v = run_df[m].values.astype(float)
        metric_vals[m] = v
        metric_valid[m] = np.isfinite(v)

    d_per_metric: Dict[str, List[float]] = {m: [] for m in target_metrics}

    for _ in range(n_shuffles):
        shuffled = is_correct.copy()
        for idx in problem_groups:
            shuffled[idx] = rng.permutation(shuffled[idx])

        for m in target_metrics:
            v = metric_vals[m]
            valid = metric_valid[m]
            c = v[shuffled & valid]
            w = v[~shuffled & valid]
            if len(c) >= 2 and len(w) >= 2:
                raw_d = cohens_d(c, w)
                d_per_metric[m].append(raw_d * _METRIC_SIGN_MAP.get(m, 1.0))

    result: Dict[str, Dict[str, float]] = {}
    for m in target_metrics:
        ds = d_per_metric[m]
        v = metric_vals[m]
        valid = metric_valid[m]
        c = v[is_correct & valid]
        w = v[~is_correct & valid]
        real_d = cohens_d(c, w) * _METRIC_SIGN_MAP.get(m, 1.0) if len(c) >= 2 and len(w) >= 2 else math.nan

        if ds:
            mean_d = float(np.mean(ds))
            std_d = float(np.std(ds, ddof=0))
            z = (real_d - mean_d) / std_d if std_d > 1e-9 else math.nan
        else:
            mean_d = std_d = z = math.nan

        result[m] = {
            "real_d": round(real_d, 4) if math.isfinite(real_d) else math.nan,
            "mean_d": round(mean_d, 4) if math.isfinite(mean_d) else math.nan,
            "std_d": round(std_d, 4) if math.isfinite(std_d) else math.nan,
            "z_score": round(z, 1) if math.isfinite(z) else math.nan,
            "n_shuffles": len(ds),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reward-aware high-value region analysis on SliceGraph",
    )
    parser.add_argument("--model", default="qwen3_4b_inst")
    parser.add_argument("--sep-up", type=int, default=SEP_UP)
    parser.add_argument("--neighbor-k", type=int, default=6)
    parser.add_argument("--max-problems", type=int, default=DEFAULT_MAX_PROBLEMS, help="0 = unlimited")
    parser.add_argument("--min-run-support", type=int, default=DEFAULT_MIN_RUN_SUPPORT)
    parser.add_argument("--propagation-alpha", type=float, default=DEFAULT_PROPAGATION_ALPHA)
    parser.add_argument("--propagation-steps", type=int, default=DEFAULT_PROPAGATION_STEPS)
    parser.add_argument("--support-shrink-exp", type=float, default=DEFAULT_SUPPORT_SHRINK_EXP)
    parser.add_argument("--core-pos-q", type=float, default=DEFAULT_CORE_POS_Q)
    parser.add_argument("--reachable-hops", type=int, default=DEFAULT_REACHABLE_HOPS)
    parser.add_argument("--prefix-threshold", type=float, default=DEFAULT_PREFIX_THRESHOLD)
    parser.add_argument("--n-shuffles", type=int, default=0)
    parser.add_argument("--rng-seed", type=int, default=42)
    parser.add_argument("--robustness-sweep", action="store_true", default=False)
    parser.add_argument("--output-root", default="results/reward_field_regions/20260412_reward_field_regions_v2")
    parser.add_argument("--draft-root", default="drafts/current_campaign_20260403")
    parser.add_argument("--date-tag", default="20260412_v2")
    args = parser.parse_args()

    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("The collect_all() data loop references internal infrastructure")
    print("(alignment_lite, batch_export_analysis, knn_viz_server) that is")
    print("not included. See README.md for details on running with your own data.")


if __name__ == "__main__":
    main()
