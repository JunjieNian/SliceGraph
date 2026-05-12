# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Compute Definition-1 family-isomer rate and value-layer core increment.

For each reward-evaluable cell with >=2 correct core-visiting runs:
  - family_iso_rate: Definition-1 pairwise process-isomer rate
  - core_increment_rate: core-disjoint but same-family diagnostic
  - family_or_core_rate: union diagnostic, not Definition 1
"""
import sys, time, math
from pathlib import Path
from itertools import combinations
from collections import Counter
from typing import Dict, Set, List, Tuple, Any

import numpy as np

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

# Canonical hyperparameters
MIN_RUN_SUPPORT = 3
PROPAGATION_ALPHA = 0.65
PROPAGATION_STEPS = 24
SUPPORT_SHRINK_EXP = 0.5
CORE_POS_Q = 0.75
JACCARD_THRESHOLD = 0.05
LOUVAIN_RESOLUTION = 1.0
LOUVAIN_SEED = 42


def compute_pairwise_rates(
    correct_families: List[dict],
    components: List[List[int]],
    run_block_sets: Dict[int, Set[int]],
    run_correctness: Dict[int, bool],
) -> dict:
    """Compute pairwise isomer rates on correct runs with core visits."""
    run_to_family: Dict[int, int] = {}
    for fam in correct_families:
        for rid in fam["members"]:
            run_to_family[rid] = fam["family_id"]

    comp_block_sets = [set(comp) for comp in components]

    correct_runs = [rid for rid, c in run_correctness.items() if c]
    run_to_core_comps: Dict[int, Set[int]] = {}
    for rid in correct_runs:
        if rid not in run_to_family:
            continue
        visited = run_block_sets.get(rid, set())
        core_comps = set()
        for ci, cblocks in enumerate(comp_block_sets):
            if visited & cblocks:
                core_comps.add(ci)
        run_to_core_comps[rid] = core_comps

    core_visiting_runs = [rid for rid in correct_runs
                          if rid in run_to_core_comps and run_to_core_comps[rid]]

    if len(core_visiting_runs) < 2:
        return None

    n_pairs = 0
    n_family_iso = 0
    n_core_iso = 0
    n_family_or_core = 0
    n_core_only_increment = 0

    for ri, rj in combinations(core_visiting_runs, 2):
        n_pairs += 1
        diff_family = (run_to_family.get(ri) != run_to_family.get(rj))
        ci = run_to_core_comps[ri]
        cj = run_to_core_comps[rj]
        cores_disjoint = (len(ci & cj) == 0)

        if diff_family:
            n_family_iso += 1
        if cores_disjoint:
            n_core_iso += 1
        if diff_family or cores_disjoint:
            n_family_or_core += 1
        if cores_disjoint and not diff_family:
            n_core_only_increment += 1

    return {
        "n_core_visiting_runs": len(core_visiting_runs),
        "n_pairs": n_pairs,
        "n_family_iso": n_family_iso,
        "n_core_iso": n_core_iso,
        "n_family_or_core": n_family_or_core,
        "n_core_only_increment": n_core_only_increment,
        "family_iso_rate": n_family_iso / n_pairs if n_pairs else math.nan,
        "core_iso_rate": n_core_iso / n_pairs if n_pairs else math.nan,
        "family_or_core_rate": n_family_or_core / n_pairs if n_pairs else math.nan,
        "core_increment_rate": n_core_only_increment / n_pairs if n_pairs else math.nan,
    }


def main():
    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("See README.md for details on running with your own data.")


if __name__ == "__main__":
    main()
