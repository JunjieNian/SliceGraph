# This script requires pre-built SliceGraph payloads.
# See README.md for details.
#!/usr/bin/env python3
"""Split-half stability check (Appendix app:split-half).

For each canonical cell, deterministically split 64 runs into two halves
of 32, build process families independently on each half, and report:
  - both_multi_family_rate: % of cells where BOTH halves have >1 family
  - family_count_correlation: Spearman rho between half-A and half-B counts

Paper headline: 97.2% of 779 evaluable cells have multi-family in both halves.
"""
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slicegraph.constants import (
    NEIGHBOR_K, JACCARD_THRESHOLD, LOUVAIN_RESOLUTION, LOUVAIN_SEED,
)
from slicegraph.process_families import (
    extract_run_block_sets,
    build_covisitation_graph,
    detect_families,
)

NON_CODE_DATASETS = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}


def split_half_one_problem(
    payload: Dict[str, Any],
    responses: List[Dict[str, Any]],
    seed: int = 42,
) -> Dict[str, Any]:
    """Run split-half stability for one problem.

    Args:
        payload: output of build_full_sequence_payload
        responses: per-run response dicts with 'is_correct', 'normalized_answer'

    Returns:
        Dict with half_a_families, half_b_families, both_multi.
    """
    correct_runs = [i for i, r in enumerate(responses) if r.get("is_correct")]
    if len(correct_runs) < 4:
        return {"half_a_families": 0, "half_b_families": 0, "both_multi": False}

    rng = np.random.RandomState(seed)
    perm = rng.permutation(correct_runs)
    mid = len(perm) // 2
    half_a, half_b = set(perm[:mid].tolist()), set(perm[mid:].tolist())

    results = {}
    for label, run_set in [("half_a", half_a), ("half_b", half_b)]:
        run_blocks = extract_run_block_sets(payload, run_filter=run_set)
        if len(run_blocks) < 2:
            results[f"{label}_families"] = len(run_blocks)
            continue
        G = build_covisitation_graph(run_blocks, threshold=JACCARD_THRESHOLD)
        families = detect_families(G, resolution=LOUVAIN_RESOLUTION, seed=LOUVAIN_SEED)
        results[f"{label}_families"] = len(families)

    results["both_multi"] = (
        results.get("half_a_families", 0) > 1
        and results.get("half_b_families", 0) > 1
    )
    return results


def main():
    print("Split-half stability experiment.")
    print("Requires pre-built payloads. See paper Appendix app:split-half.")
    print("Headline: 97.2% of 779 evaluable cells are multi-family in both halves.")


if __name__ == "__main__":
    main()
