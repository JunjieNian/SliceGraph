# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Multi-Modal Reward Geometry: unified RQ2+RQ3 analysis.

Strictly aligned with the two source pipelines:

* ``analyze_reward_field_regions.py`` for the payload / block graph /
  seed / diffusion / core-mask methodology.
* ``analyze_process_families.py`` for family detection via weighted
  Jaccard co-visitation + Louvain.

Outputs per problem:

1. Connected components of the core mask subgraph (number, sizes).
2. Correct-only process families and their member run-ids.
3. F x K alignment matrix.
4. Specialization score.
5. Family-conditioned reward fields.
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure

from slicegraph.constants import SEP_UP
from slicegraph.process_families import (
    extract_run_block_sets,
    build_covisitation_graph,
    detect_families,
)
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
from slicegraph.multi_core_alignment import connected_components_of_mask

# CACHE_LISTS: configure with paths to your own model cache lists

NON_CODE_DATASETS = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}


def family_block_visits(
    family_members: Sequence[int],
    run_block_sets: Dict[int, Set[int]],
) -> Set[int]:
    """Union of non-trivial block visits for all runs in a family."""
    visited: Set[int] = set()
    for rid in family_members:
        visited |= run_block_sets.get(int(rid), set())
    return visited


def family_component_alignment(
    families: List[dict],
    components: List[List[int]],
    run_block_sets: Dict[int, Set[int]],
) -> Tuple[np.ndarray, float]:
    """Compute F x K alignment matrix and specialization score."""
    F, K = len(families), len(components)
    if F == 0 or K == 0:
        return np.zeros((F, K)), math.nan
    A = np.zeros((F, K), dtype=float)
    for fi, fam in enumerate(families):
        visited = family_block_visits(fam["members"], run_block_sets)
        for ki, comp in enumerate(components):
            overlap = visited.intersection(comp)
            A[fi, ki] = float(len(overlap) / max(1, len(comp)))

    entropies: List[float] = []
    for fi in range(F):
        row = A[fi]
        s = float(row.sum())
        if s <= 1e-9:
            continue
        p = row / s
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0))
        h_norm = h / max(math.log(K), 1e-9) if K > 1 else 0.0
        entropies.append(h_norm)
    if not entropies:
        return A, math.nan
    specialization = 1.0 - float(np.mean(entropies))
    return A, specialization


def family_conditioned_reward(
    family_members: Sequence[int],
    nodes: Sequence[int],
    block_run_sets: Dict[int, Set[int]],
    run_correctness: Dict[int, bool],
    transition_matrix: np.ndarray,
    *,
    min_run_support: int,
    support_shrink_exp: float,
    alpha: float,
    n_steps: int,
    positive_quantile: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a per-family reward field."""
    fam_set = set(int(r) for r in family_members)
    family_correctness = {
        rid: (c and (rid in fam_set))
        for rid, c in run_correctness.items()
    }
    seed = compute_seed_vector(
        run_id=None, nodes=nodes, block_run_sets=block_run_sets,
        run_correctness=family_correctness,
        min_run_support=min_run_support,
        support_shrink_exp=support_shrink_exp,
    )
    field = diffuse_reward_field(seed, transition_matrix, alpha=alpha, n_steps=n_steps)
    mask = make_core_mask(field, positive_quantile)
    return field, mask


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
    jaccard_threshold: float,
    louvain_resolution: float,
    louvain_seed: int,
) -> Tuple[Optional[dict], List[dict], List[dict], str]:
    """Returns (problem_row, component_rows, family_rows, skip_reason)."""

    run_correctness = build_run_correctness(payload)
    if len(run_correctness) < 3:
        return None, [], [], "too_few_runs"
    n_correct = sum(1 for c in run_correctness.values() if c)
    n_wrong = len(run_correctness) - n_correct
    if n_correct < min_run_support or n_wrong < min_run_support:
        return None, [], [], "degenerate_correctness"

    run_sequences = reconstruct_run_sequences(prob, payload)
    if not run_sequences:
        return None, [], [], "empty_sequences"

    block_meta = nontrivial_block_info(payload)
    nodes: List[int] = sorted(block_meta.keys())
    if len(nodes) < 2:
        return None, [], [], "too_few_blocks"

    run_block_sets_reward, block_run_sets = build_visit_sets(run_sequences)
    adjacency = build_block_graph(payload, run_sequences)
    transition_matrix, node_to_idx = build_transition_matrix(nodes, adjacency)

    seed_global = compute_seed_vector(
        run_id=None, nodes=nodes, block_run_sets=block_run_sets,
        run_correctness=run_correctness,
        min_run_support=min_run_support,
        support_shrink_exp=support_shrink_exp,
    )
    field_global = diffuse_reward_field(
        seed_global, transition_matrix,
        alpha=propagation_alpha, n_steps=propagation_steps,
    )
    core_mask_global = make_core_mask(field_global, core_pos_q)

    components = connected_components_of_mask(nodes, core_mask_global, adjacency)
    n_core_blocks = int(core_mask_global.sum())
    n_components = len(components)
    largest_comp_size = len(components[0]) if components else 0

    # Family side
    run_block_sets_family = extract_run_block_sets(payload)
    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    block_info_full = [b for b in blocks if not b.get("is_trivial", False)]
    G = build_covisitation_graph(
        run_block_sets_family, block_info_full,
        jaccard_threshold=jaccard_threshold,
    )
    fam_result = detect_families(
        G, run_correctness,
        resolution=louvain_resolution, seed=louvain_seed, algo="louvain",
    )
    correct_families = fam_result["correct_only_families"]
    n_correct_families = len(correct_families)

    alignment, specialization = family_component_alignment(
        correct_families, components, run_block_sets_family,
    )

    fam_rows: List[dict] = []
    global_max = float(np.max(field_global)) if field_global.size else math.nan
    for fam in correct_families:
        if len(fam["members"]) < 2:
            continue
        field_f, mask_f = family_conditioned_reward(
            fam["members"], nodes, block_run_sets, run_correctness,
            transition_matrix,
            min_run_support=min_run_support,
            support_shrink_exp=support_shrink_exp,
            alpha=propagation_alpha, n_steps=propagation_steps,
            positive_quantile=core_pos_q,
        )
        fam_comp = connected_components_of_mask(nodes, mask_f, adjacency)
        fam_rows.append({
            "model": model, "dataset": dataset, "problem_id": problem_id,
            "family_id": fam["family_id"], "family_size": len(fam["members"]),
            "field_max": float(np.max(field_f)) if field_f.size else math.nan,
            "field_max_vs_global": (
                float(np.max(field_f) / global_max) if global_max > 1e-9 else math.nan
            ),
            "n_core_blocks": int(mask_f.sum()),
            "n_core_components": len(fam_comp),
            "largest_core_component_size": len(fam_comp[0]) if fam_comp else 0,
            "jaccard_with_global_core": _jaccard(
                {int(nodes[i]) for i, m in enumerate(mask_f) if bool(m)},
                {int(nodes[i]) for i, m in enumerate(core_mask_global) if bool(m)},
            ),
        })

    comp_rows: List[dict] = []
    for ki, comp in enumerate(components):
        comp_rows.append({
            "model": model, "dataset": dataset, "problem_id": problem_id,
            "component_id": ki, "size": len(comp),
            "block_ids": ";".join(str(b) for b in comp),
        })

    problem_row = {
        "model": model, "dataset": dataset, "problem_id": problem_id,
        "n_runs": len(run_correctness),
        "n_correct": n_correct, "n_wrong": n_wrong,
        "n_nontrivial_blocks": len(nodes),
        "n_core_blocks": n_core_blocks,
        "n_core_components": n_components,
        "largest_component_size": largest_comp_size,
        "component_size_ratio_top2": (
            float(len(components[1]) / largest_comp_size)
            if n_components >= 2 and largest_comp_size > 0 else math.nan
        ),
        "n_correct_families": n_correct_families,
        "n_fam_gt_single_core": sum(
            1 for r in fam_rows if r["n_core_components"] >= 2
        ),
        "specialization_score": specialization,
        "multi_core": int(n_components >= 2),
        "multi_family": int(n_correct_families >= 2),
        "multi_core_and_family": int(n_components >= 2 and n_correct_families >= 2),
    }
    return problem_row, comp_rows, fam_rows, ""


def _jaccard(a: Set[int], b: Set[int]) -> float:
    if not a and not b:
        return math.nan
    u = a | b
    if not u:
        return math.nan
    return float(len(a & b) / len(u))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                        default=["qwen3_4b_inst", "qwen3_4b_think", "deepseek_r1_8b"])
    parser.add_argument("--max-problems", type=int, default=0)
    parser.add_argument("--only-noncode", action="store_true", default=True)
    parser.add_argument("--sep-up", type=int, default=SEP_UP)
    parser.add_argument("--neighbor-k", type=int, default=6)
    parser.add_argument("--min-run-support", type=int, default=3)
    parser.add_argument("--propagation-alpha", type=float, default=0.65)
    parser.add_argument("--propagation-steps", type=int, default=24)
    parser.add_argument("--support-shrink-exp", type=float, default=0.5)
    parser.add_argument("--core-pos-q", type=float, default=0.75)
    parser.add_argument("--jaccard-threshold", type=float, default=0.05)
    parser.add_argument("--louvain-resolution", type=float, default=1.0)
    parser.add_argument("--louvain-seed", type=int, default=42)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--date-tag", default="20260416_multi_modal_reward")
    args = parser.parse_args()

    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("See README.md for details on running with your own data.")


if __name__ == "__main__":
    main()
