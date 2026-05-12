# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Held-out atlas validation.

Build SliceGraph from 32 train runs, project held-out 32 runs onto the
train-half block scaffold via nearest-neighbour slice matching, then
recompute family assignment on held-out runs and measure stability.

Reports: held-out pairwise isomer rate, family coverage, NMI between
full and held-out partition.
"""
from __future__ import annotations

import os, sys, time, json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set, List, Any, Optional, Tuple
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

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

# CACHE_LISTS: configure with paths to your own model cache lists

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NON_CODE = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
PRIMARY_MODELS = ["deepseek_r1_8b", "qwen3_4b_think", "qwen3_4b_inst"]
N_SPLITS = 5

OUT_DIR = ROOT / "results" / "heldout_atlas" / "20260505_v1"


def pairwise_isomer_rate(correct_only_families: List[dict]) -> float:
    """Fraction of correct-run pairs in different families."""
    if len(correct_only_families) <= 1:
        return 0.0
    run_fam = {}
    for fam in correct_only_families:
        for r in fam["members"]:
            run_fam[r] = fam["family_id"]
    runs = sorted(run_fam.keys())
    if len(runs) < 2:
        return 0.0
    n_pairs = n_diff = 0
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            n_pairs += 1
            if run_fam[runs[i]] != run_fam[runs[j]]:
                n_diff += 1
    return n_diff / n_pairs if n_pairs > 0 else 0.0


def build_train_graph_and_blocks(
    prob: dict,
    train_runs: set,
) -> Optional[Tuple[dict, Dict[int, Set[int]], Dict[int, bool]]]:
    """Build SliceGraph from train-half runs only.

    Filters knn_indices to only include slices from train_runs,
    rebuilds graph and BCC on the train subset.

    NOTE: requires build_full_sequence_payload from internal infrastructure.
    """
    slice_info = prob.get("slice_info", None)
    if slice_info is None:
        return None

    n_slices = slice_info.shape[0]
    slice_runs_col = slice_info[:, 0].astype(int)

    train_mask = np.array([int(sr) in train_runs for sr in slice_runs_col])
    train_indices = np.where(train_mask)[0]

    if len(train_indices) < 10:
        return None

    knn_indices = prob.get("knn_indices", None)
    knn_dists = prob.get("knn_dists", None)
    if knn_indices is None or knn_dists is None:
        return None

    old_to_new = {old: new for new, old in enumerate(train_indices)}
    n_train = len(train_indices)

    new_knn_indices = np.full((n_train, knn_indices.shape[1]), n_train, dtype=int)
    new_knn_dists = np.full((n_train, knn_dists.shape[1]), 999.0, dtype=float)

    for new_i, old_i in enumerate(train_indices):
        col = 0
        for k in range(knn_indices.shape[1]):
            old_j = int(knn_indices[old_i, k])
            if old_j in old_to_new:
                new_knn_indices[new_i, col] = old_to_new[old_j]
                new_knn_dists[new_i, col] = knn_dists[old_i, k]
                col += 1
            if col >= knn_indices.shape[1]:
                break
        for remaining in range(col, knn_indices.shape[1]):
            new_knn_indices[new_i, remaining] = new_i
            new_knn_dists[new_i, remaining] = 999.0

    new_slice_info = slice_info[train_indices]

    responses = prob.get("responses", [])
    train_responses = [r for r in responses
                       if r.get("run_index", r.get("sample_id", -1)) in train_runs]

    train_prob = {
        **prob,
        "knn_indices": new_knn_indices,
        "knn_dists": new_knn_dists,
        "slice_info": new_slice_info,
        "responses": train_responses,
        "n_responses": len(train_responses),
    }

    # NOTE: build_full_sequence_payload requires internal infrastructure
    # try:
    #     payload = build_full_sequence_payload(
    #         train_prob, neighbor_k=6, mutual_knn=True,
    #         dist_scale=0.35, max_nodes=2600,
    #     )
    # except Exception:
    #     return None
    return None  # placeholder -- requires internal infrastructure


def project_test_runs(
    prob: dict,
    train_indices: np.ndarray,
    test_runs: set,
    train_payload: dict,
) -> Dict[int, Set[int]]:
    """Project test-run slices onto train-half blocks."""
    slice_info = prob["slice_info"]
    knn_indices = prob["knn_indices"]

    n_slices = slice_info.shape[0]
    slice_runs_col = slice_info[:, 0].astype(int)

    rtc = train_payload.get("role_threshold_cache", {})
    selected = rtc.get("selected_slices", [])
    node_bcc_map = rtc.get("node_bcc_map", {})
    blocks = train_payload.get("bcc_analysis", {}).get("blocks", [])
    trivial_ids = {b["block_id"] for b in blocks if b.get("is_trivial", False)}

    train_slice_to_block: Dict[int, int] = {}
    for local_idx in range(len(selected)):
        bids = node_bcc_map.get(str(local_idx), node_bcc_map.get(local_idx, []))
        nt_bids = [int(b) for b in bids if int(b) not in trivial_ids]
        if nt_bids:
            train_slice_to_block[local_idx] = nt_bids[0]

    train_set = set(train_indices.tolist())
    orig_to_train_local = {int(train_indices[i]): i for i in range(len(train_indices))}

    test_run_blocks: Dict[int, Set[int]] = defaultdict(set)

    for orig_idx in range(n_slices):
        rid = int(slice_runs_col[orig_idx])
        if rid not in test_runs:
            continue

        assigned_block = None
        for k in range(knn_indices.shape[1]):
            neighbor_orig = int(knn_indices[orig_idx, k])
            if neighbor_orig in train_set:
                train_local = orig_to_train_local.get(neighbor_orig)
                if train_local is not None and train_local in train_slice_to_block:
                    assigned_block = train_slice_to_block[train_local]
                    break

        if assigned_block is not None:
            test_run_blocks[rid].add(assigned_block)

    return dict(test_run_blocks)


def compute_nmi_between_partitions(
    full_families: List[dict],
    heldout_families: List[dict],
    common_runs: set,
) -> float:
    """Compute NMI between full-sample and held-out family assignments."""
    full_labels = {}
    for fam in full_families:
        for r in fam["members"]:
            if r in common_runs:
                full_labels[r] = fam["family_id"]

    held_labels = {}
    for fam in heldout_families:
        for r in fam["members"]:
            if r in common_runs:
                held_labels[r] = fam["family_id"]

    shared = sorted(set(full_labels.keys()) & set(held_labels.keys()))
    if len(shared) < 2:
        return float('nan')

    y_full = [full_labels[r] for r in shared]
    y_held = [held_labels[r] for r in shared]

    return normalized_mutual_info_score(y_full, y_held)


def run_heldout_experiment():
    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("See README.md for details on running with your own data.")


if __name__ == "__main__":
    t0 = time.time()
    print("Held-out atlas validation experiment")
    run_heldout_experiment()
    print(f"\nDone in {time.time() - t0:.1f}s")
