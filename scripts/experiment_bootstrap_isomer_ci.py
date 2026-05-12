# This script requires pre-built SliceGraph payloads.
# See README.md for details.
#!/usr/bin/env python3
"""Problem-clustered bootstrap CI for pairwise isomer rate (§4.4).

Resamples problems (not run pairs) with replacement and re-computes
the pooled pairwise family-isomer rate on each resample.

Paper headline: 76.6% [75.6, 77.5] (95% CI, B=10,000).
"""
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def bootstrap_isomer_rate(
    per_problem_rates: List[Tuple[float, int]],
    B: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Problem-clustered bootstrap CI.

    Args:
        per_problem_rates: list of (rate, n_pairs) per problem.
        B: number of bootstrap resamples.
        alpha: significance level (0.05 → 95% CI).
        seed: random seed.

    Returns:
        Dict with pooled_rate, ci_lower, ci_upper.
    """
    rates = np.array([r for r, _ in per_problem_rates])
    weights = np.array([w for _, w in per_problem_rates], dtype=float)
    n = len(rates)

    pooled = float(np.average(rates, weights=weights))

    rng = np.random.RandomState(seed)
    boot_rates = np.empty(B)
    for b in range(B):
        idx = rng.randint(0, n, size=n)
        w = weights[idx]
        if w.sum() > 0:
            boot_rates[b] = np.average(rates[idx], weights=w)
        else:
            boot_rates[b] = pooled

    lo = float(np.percentile(boot_rates, 100 * alpha / 2))
    hi = float(np.percentile(boot_rates, 100 * (1 - alpha / 2)))

    return {"pooled_rate": pooled, "ci_lower": lo, "ci_upper": hi, "B": B}


def main():
    print("Bootstrap CI for pairwise isomer rate.")
    print("Requires per-problem isomer rates from compute_full_pairwise_isomer_rate.py.")
    print("Paper headline: 76.6% [75.6, 77.5]%.")


if __name__ == "__main__":
    main()
