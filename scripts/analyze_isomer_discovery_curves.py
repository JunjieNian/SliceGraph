# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Isomer-discovery curves under run subsampling.

For each (model, problem) cell with N=64 runs, this script repeats
the family detection and reward-field core mask under
N in {8, 16, 32, 64} sampled runs (R replicates per N) and records:

  - n_families: number of correct-only Louvain communities at this N
  - n_cores:    number of connected high-value-core components at this N
  - block_coverage: |union of non-trivial blocks visited by N runs| /
                    |union of non-trivial blocks visited by all 64 runs|

Usage:
    python scripts/analyze_isomer_discovery_curves.py \\
        --models qwen3_4b_inst qwen3_4b_think deepseek_r1_8b \\
        --replicates 5 --n-values 8 16 32 64
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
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

NEIGHBOR_K = 6
DIST_SCALE = 0.35
MAX_NODES = 2600
MIN_RUN_SUPPORT = 3
PROPAGATION_ALPHA = 0.65
PROPAGATION_STEPS = 24
SUPPORT_SHRINK_EXP = 0.5
CORE_POS_Q = 0.75
JACCARD_THRESHOLD = 0.05
LOUVAIN_RESOLUTION = 1.0
LOUVAIN_SEED = 42


# ---------------------------------------------------------------------------
# Per-cell precomputed state
# ---------------------------------------------------------------------------
def _precompute_cell(prob: dict, payload: dict) -> Optional[dict]:
    """Pre-compute payload-derived state once per cell."""
    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    block_info_full = [b for b in blocks if not b.get("is_trivial", False)]
    if not block_info_full:
        return None

    run_block_sets_family = extract_run_block_sets(payload)
    if len(run_block_sets_family) < 4:
        return None
    run_correctness = build_run_correctness(payload)
    if len(run_correctness) < 4:
        return None

    run_sequences = reconstruct_run_sequences(prob, payload)
    if not run_sequences:
        return None
    block_meta = nontrivial_block_info(payload)
    nodes: List[int] = sorted(block_meta.keys())
    if len(nodes) < 2:
        return None

    run_block_sets_reward, _ = build_visit_sets(run_sequences)
    adjacency = build_block_graph(payload, run_sequences)
    transition_matrix, _ = build_transition_matrix(nodes, adjacency)

    full_union: Set[int] = set()
    for s in run_block_sets_family.values():
        full_union |= s
    if not full_union:
        return None

    return {
        "block_info_full": block_info_full,
        "run_block_sets_family": run_block_sets_family,
        "run_correctness": run_correctness,
        "run_sequences": run_sequences,
        "nodes": nodes,
        "adjacency": adjacency,
        "transition_matrix": transition_matrix,
        "full_union": full_union,
    }


def _evaluate_subsample(
    cell: dict, run_subset: Set[int], seed_offset: int,
) -> Tuple[int, int, float]:
    """Compute (n_families, n_cores, block_coverage) on the given run subset."""
    run_block_sets_family = {
        rid: s for rid, s in cell["run_block_sets_family"].items()
        if rid in run_subset
    }
    run_correctness = {
        rid: c for rid, c in cell["run_correctness"].items()
        if rid in run_subset
    }
    if len(run_block_sets_family) < 2:
        n_families = 0
    else:
        G = build_covisitation_graph(
            run_block_sets_family, cell["block_info_full"],
            jaccard_threshold=JACCARD_THRESHOLD,
        )
        fam_result = detect_families(
            G, run_correctness,
            resolution=LOUVAIN_RESOLUTION,
            seed=LOUVAIN_SEED + seed_offset,
            algo="louvain",
        )
        n_families = int(fam_result["n_correct_only_families"])

    run_sequences = {
        rid: seq for rid, seq in cell["run_sequences"].items()
        if rid in run_subset
    }
    if not run_sequences:
        return n_families, 0, 0.0
    sub_run_block_sets, sub_block_run_sets = build_visit_sets(run_sequences)

    n_correct = sum(1 for c in run_correctness.values() if c)
    n_wrong = len(run_correctness) - n_correct
    n_cores = 0
    if (
        n_correct >= MIN_RUN_SUPPORT
        and n_wrong >= MIN_RUN_SUPPORT
        and cell["nodes"]
    ):
        seed_vec = compute_seed_vector(
            run_id=None,
            nodes=cell["nodes"],
            block_run_sets=sub_block_run_sets,
            run_correctness=run_correctness,
            min_run_support=MIN_RUN_SUPPORT,
            support_shrink_exp=SUPPORT_SHRINK_EXP,
        )
        field = diffuse_reward_field(
            seed_vec, cell["transition_matrix"],
            alpha=PROPAGATION_ALPHA, n_steps=PROPAGATION_STEPS,
        )
        core_mask = make_core_mask(field, CORE_POS_Q)
        components = connected_components_of_mask(
            cell["nodes"], core_mask, cell["adjacency"],
        )
        n_cores = len(components)

    sub_union: Set[int] = set()
    for s in sub_run_block_sets.values():
        sub_union |= s
    full_union = cell["full_union"]
    block_coverage = (
        len(sub_union & full_union) / max(1, len(full_union))
    )
    return n_families, n_cores, float(block_coverage)


def process_cell(
    *, model: str, dataset: str, problem_id: str,
    prob: dict, payload: dict, n_values: Sequence[int], replicates: int,
) -> List[dict]:
    cell = _precompute_cell(prob, payload)
    if cell is None:
        return []
    all_run_ids = sorted(cell["run_block_sets_family"].keys())
    n_total = len(all_run_ids)
    rows: List[dict] = []
    for r in range(replicates):
        rng = random.Random(42 + r)
        for N in n_values:
            if N >= n_total:
                run_subset = set(all_run_ids)
                effective_N = n_total
            else:
                run_subset = set(rng.sample(all_run_ids, N))
                effective_N = N
            n_fam, n_cores, cov = _evaluate_subsample(cell, run_subset, r)
            rows.append({
                "model": model,
                "dataset": dataset,
                "problem_id": problem_id,
                "N": int(N),
                "effective_N": int(effective_N),
                "replicate": int(r),
                "n_runs_total": int(n_total),
                "n_families": int(n_fam),
                "n_cores": int(n_cores),
                "block_coverage": float(cov),
            })
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+",
                        default=["qwen3_4b_inst", "qwen3_4b_think",
                                 "deepseek_r1_8b"])
    parser.add_argument("--max-problems", type=int, default=0)
    parser.add_argument("--sep-up", type=int, default=SEP_UP)
    parser.add_argument("--n-values", type=int, nargs="+",
                        default=[8, 16, 32, 64])
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--date-tag", default="20260504_isomer_discovery_curves")
    args = parser.parse_args()

    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("See README.md for details on running with your own data.")


if __name__ == "__main__":
    main()
