# This script requires pre-built SliceGraph payloads.
# See README.md for details.
#!/usr/bin/env python3
"""Label-permutation stress test for the reward field (Appendix app:label-permutation-reward-null).

For each problem, shuffle is_correct labels across runs (preserving count),
rebuild the reward field, and check whether multi-core geometry survives.
Repeated K times to build a null distribution.

Paper reports: under label permutation, multi-core rate drops from 67.6% to ~8%,
confirming that the reward-field structure is driven by true labels.
"""
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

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
from slicegraph.constants import (
    PROPAGATION_ALPHA, PROPAGATION_STEPS,
    SUPPORT_SHRINK_EXP, CORE_POS_Q, MIN_RUN_SUPPORT,
)


def label_permutation_null_one_problem(
    payload: Dict[str, Any],
    responses: List[Dict[str, Any]],
    n_shuffles: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run label-permutation null for one problem.

    Returns:
        Dict with real_n_cores, null_median_cores, null_p95_cores,
        real_multi_core (bool), null_multi_core_rate.
    """
    blocks = nontrivial_block_info(payload)
    if not blocks:
        return {}
    run_seqs = reconstruct_run_sequences(payload)
    real_correct = build_run_correctness(responses)
    visit_sets = build_visit_sets(run_seqs)
    block_graph = build_block_graph(blocks)
    T = build_transition_matrix(blocks, run_seqs)

    # Real reward field
    seed_vec = compute_seed_vector(
        blocks, visit_sets, real_correct,
        shrink_exp=SUPPORT_SHRINK_EXP, min_support=MIN_RUN_SUPPORT,
    )
    field = diffuse_reward_field(seed_vec, T, block_graph,
                                 alpha=PROPAGATION_ALPHA, steps=PROPAGATION_STEPS)
    core_mask = make_core_mask(field, q=CORE_POS_Q)
    real_cores = len(connected_components_of_mask(core_mask, block_graph))

    # Null distribution
    rng = np.random.RandomState(seed)
    n_correct = sum(real_correct)
    n_runs = len(real_correct)
    null_cores = []
    for _ in range(n_shuffles):
        perm = np.zeros(n_runs, dtype=bool)
        perm[rng.choice(n_runs, size=n_correct, replace=False)] = True
        shuffled_correct = perm.tolist()
        s = compute_seed_vector(
            blocks, visit_sets, shuffled_correct,
            shrink_exp=SUPPORT_SHRINK_EXP, min_support=MIN_RUN_SUPPORT,
        )
        f = diffuse_reward_field(s, T, block_graph,
                                  alpha=PROPAGATION_ALPHA, steps=PROPAGATION_STEPS)
        cm = make_core_mask(f, q=CORE_POS_Q)
        null_cores.append(len(connected_components_of_mask(cm, block_graph)))

    null_arr = np.array(null_cores)
    return {
        "real_n_cores": real_cores,
        "real_multi_core": real_cores > 1,
        "null_median_cores": float(np.median(null_arr)),
        "null_p95_cores": float(np.percentile(null_arr, 95)),
        "null_multi_core_rate": float(np.mean(null_arr > 1)),
    }


def main():
    print("Label-permutation reward-field stress test.")
    print("Requires pre-built payloads. See Appendix app:label-permutation-reward-null.")
    print("Paper: multi-core rate drops from 67.6% to ~8% under label shuffle.")


if __name__ == "__main__":
    main()
