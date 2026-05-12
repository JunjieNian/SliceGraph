# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Compute common-support family-TV per cell for the fig5b inset.

Outputs a CSV with per-cell common-support TV and null statistics,
keyed by (model, dataset, problem_id) to merge with the existing
family_tv_null CSV.
"""
from __future__ import annotations
import math, os, sys, time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure

from slicegraph.constants import SEP_UP, EOS_CORRECT, EOS_WRONG
from slicegraph.typed_state_mdp import build_typed_sequences, build_kernel
from slicegraph.reward_field import (
    reconstruct_run_sequences, build_run_correctness,
    nontrivial_block_info, build_visit_sets,
    build_block_graph, build_transition_matrix,
    compute_seed_vector, diffuse_reward_field, make_core_mask,
)
from slicegraph.process_families import (
    extract_run_block_sets, build_covisitation_graph, detect_families,
)

# CACHE_LISTS: configure with paths to your own model cache lists

NON_CODE_DATASETS = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}


def pairwise_cs_tv(
    Ps: Sequence[np.ndarray],
    visits_list: Sequence[np.ndarray],
) -> Tuple[float, float]:
    """Mean pairwise TV restricted to rows visited by both families.
    Returns (mean_cs_tv, mean_n_shared_states)."""
    if len(Ps) < 2:
        return math.nan, 0.0
    tvs, shared_counts = [], []
    for i in range(len(Ps)):
        for j in range(i + 1, len(Ps)):
            mask = (visits_list[i] > 0) & (visits_list[j] > 0)
            n_shared = int(mask.sum())
            if n_shared == 0:
                continue
            tv = 0.5 * float(np.mean(np.abs(Ps[i][mask] - Ps[j][mask]).sum(axis=1)))
            tvs.append(tv)
            shared_counts.append(n_shared)
    if not tvs:
        return math.nan, 0.0
    return float(np.mean(tvs)), float(np.mean(shared_counts))


def process_cell(prob, payload, alpha=0.5, n_null=50, rng_seed=42,
                 min_run_support=3, jaccard_threshold=0.05,
                 louvain_resolution=1.0, louvain_seed=42,
                 min_family_size=3, propagation_alpha=0.65,
                 propagation_steps=24, support_shrink_exp=0.5,
                 core_pos_q=0.75):
    """Return dict with common-support TV + null for one cell."""
    run_correctness = build_run_correctness(payload)
    n_correct = sum(1 for c in run_correctness.values() if c)
    n_wrong = len(run_correctness) - n_correct
    if not run_correctness or n_correct < min_run_support or n_wrong < min_run_support:
        return None

    run_sequences = reconstruct_run_sequences(prob, payload)
    if not run_sequences:
        return None
    block_meta = nontrivial_block_info(payload)
    if not block_meta:
        return None
    nodes = sorted(block_meta)

    _, block_run_sets = build_visit_sets(run_sequences)
    adjacency = build_block_graph(payload, run_sequences)
    transition_matrix, node_to_idx = build_transition_matrix(nodes, adjacency)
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

    run_typed = build_typed_sequences(run_sequences, block_meta, global_core, node_to_idx)
    if not run_typed:
        return None

    observed_typed = sorted({code for seq in run_typed.values() for code in seq})
    if not observed_typed:
        return None
    all_states = observed_typed + [EOS_CORRECT, EOS_WRONG]

    # Detect families
    run_block_sets = extract_run_block_sets(payload)
    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    block_info_full = [b for b in blocks if not b.get("is_trivial", False)]
    G = build_covisitation_graph(run_block_sets, block_info_full,
                                 jaccard_threshold=jaccard_threshold)
    fam_result = detect_families(G, run_correctness,
                                 resolution=louvain_resolution,
                                 seed=louvain_seed, algo="louvain")
    correct_families = fam_result["correct_only_families"]
    eligible = [
        [int(r) for r in fam["members"] if int(r) in run_typed]
        for fam in correct_families
    ]
    eligible = [m for m in eligible if len(m) >= min_family_size]
    if len(eligible) < 2:
        return None

    real_Ps, real_visits = [], []
    for members in eligible:
        P_f, vis, _ = build_kernel(run_typed, members, run_correctness,
                                   all_states, alpha_smoothing=alpha)
        real_Ps.append(P_f)
        real_visits.append(vis)
    real_cs_tv, mean_shared = pairwise_cs_tv(real_Ps, real_visits)
    if not math.isfinite(real_cs_tv):
        return None

    # Null: shuffle run->family preserving sizes
    family_sizes = [len(m) for m in eligible]
    all_members = [r for m in eligible for r in m]
    rng = np.random.default_rng(rng_seed)
    null_tvs = []
    for _ in range(n_null):
        shuffled = rng.permutation(all_members)
        null_groups, idx = [], 0
        for size in family_sizes:
            null_groups.append(list(shuffled[idx:idx + size]))
            idx += size
        null_Ps, null_vis = [], []
        for members in null_groups:
            P_f, vis, _ = build_kernel(run_typed, members, run_correctness,
                                       all_states, alpha_smoothing=alpha)
            null_Ps.append(P_f)
            null_vis.append(vis)
        tv_v, _ = pairwise_cs_tv(null_Ps, null_vis)
        if math.isfinite(tv_v):
            null_tvs.append(tv_v)

    out = {"cs_tv_real": real_cs_tv, "cs_n_shared_states": mean_shared}
    if null_tvs:
        arr = np.asarray(null_tvs)
        out["cs_tv_null_mean"] = float(arr.mean())
        out["cs_tv_null_p95"] = float(np.quantile(arr, 0.95))
        out["cs_tv_null_std"] = float(arr.std(ddof=0))
        if out["cs_tv_null_std"] > 1e-9:
            out["cs_tv_null_z"] = float(
                (real_cs_tv - out["cs_tv_null_mean"]) / out["cs_tv_null_std"])
        else:
            out["cs_tv_null_z"] = math.nan
        out["cs_tv_above_p95"] = bool(real_cs_tv > out["cs_tv_null_p95"])
    else:
        for k in ("cs_tv_null_mean", "cs_tv_null_p95", "cs_tv_null_std",
                   "cs_tv_null_z"):
            out[k] = math.nan
        out["cs_tv_above_p95"] = None
    return out


def main():
    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("See README.md for details on running with your own data.")


if __name__ == "__main__":
    main()
