# This script requires pre-built SliceGraph payloads.
# See README.md for details.
#!/usr/bin/env python3
"""Family-TV label-shuffle null for typed-state dynamics (Appendix app:dynamics-graph-null).

For each multi-family, core-eligible cell:
  1. Build real per-family typed-state kernels.
  2. Compute pairwise row-averaged TV between family kernels.
  3. Shuffle family labels (preserving sizes), recompute kernels, get null TV.
  4. Report: fraction of cells where real TV > null p95.

Paper headline: 80.9% of 403 cells exceed label-shuffle p95; median z = 3.14.
"""
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slicegraph.typed_state_mdp import (
    encode_typed_states,
    build_family_kernel,
    row_averaged_tv,
)
from slicegraph.constants import ALPHA_SMOOTHING


def family_tv_null_one_problem(
    payload: Dict[str, Any],
    responses: List[Dict[str, Any]],
    family_assignments: Dict[int, int],
    n_shuffles: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute family-TV and its label-shuffle null for one problem.

    Args:
        payload: SliceGraph analysis output
        responses: per-run dicts with is_correct
        family_assignments: {run_id: family_id} for correct runs
        n_shuffles: number of null shuffles

    Returns:
        Dict with real_tv, null_median, null_p95, exceeds_p95, null_z.
    """
    if len(set(family_assignments.values())) < 2:
        return {}

    # Encode typed states for all runs
    typed_states = encode_typed_states(payload, responses)
    if not typed_states:
        return {}

    # Build per-family kernels and compute pairwise TV
    families = sorted(set(family_assignments.values()))
    kernels = {}
    for fam in families:
        runs = [r for r, f in family_assignments.items() if f == fam]
        K = build_family_kernel(typed_states, runs, alpha=ALPHA_SMOOTHING)
        if K is not None:
            kernels[fam] = K

    if len(kernels) < 2:
        return {}

    # Real pairwise TV (mean over all family pairs)
    tvs = []
    fam_list = sorted(kernels.keys())
    for i in range(len(fam_list)):
        for j in range(i + 1, len(fam_list)):
            tv = row_averaged_tv(kernels[fam_list[i]], kernels[fam_list[j]])
            tvs.append(tv)
    real_tv = float(np.mean(tvs))

    # Null: shuffle family labels
    rng = np.random.RandomState(seed)
    run_ids = list(family_assignments.keys())
    fam_labels = [family_assignments[r] for r in run_ids]
    null_tvs = []

    for _ in range(n_shuffles):
        perm = rng.permutation(fam_labels).tolist()
        shuffled = {r: f for r, f in zip(run_ids, perm)}
        null_kernels = {}
        for fam in families:
            runs = [r for r, f in shuffled.items() if f == fam]
            K = build_family_kernel(typed_states, runs, alpha=ALPHA_SMOOTHING)
            if K is not None:
                null_kernels[fam] = K
        if len(null_kernels) >= 2:
            null_tv_pairs = []
            for i in range(len(fam_list)):
                for j in range(i + 1, len(fam_list)):
                    if fam_list[i] in null_kernels and fam_list[j] in null_kernels:
                        null_tv_pairs.append(
                            row_averaged_tv(null_kernels[fam_list[i]], null_kernels[fam_list[j]])
                        )
            if null_tv_pairs:
                null_tvs.append(float(np.mean(null_tv_pairs)))

    if not null_tvs:
        return {"real_tv": real_tv}

    null_arr = np.array(null_tvs)
    null_p95 = float(np.percentile(null_arr, 95))
    null_std = float(np.std(null_arr))

    return {
        "real_tv": round(real_tv, 4),
        "null_median": round(float(np.median(null_arr)), 4),
        "null_p95": round(null_p95, 4),
        "exceeds_p95": real_tv > null_p95,
        "null_z": round((real_tv - float(np.mean(null_arr))) / max(null_std, 1e-9), 2),
    }


def main():
    print("Family-TV label-shuffle null experiment.")
    print("Requires pre-built payloads + family assignments from analyze_process_families.py.")
    print("Paper: 80.9% of 403 cells exceed label-shuffle p95, median z = 3.14.")


if __name__ == "__main__":
    main()
