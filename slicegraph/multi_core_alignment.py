"""Multi-core alignment and value-landscape geometry (Sections 3.3–3.4).

Analyses the relationship between process families (co-visitation Louvain
communities) and reward-field core components (connected components of the
high-value core mask subgraph).  Key outputs:

- Connected components of the core mask subgraph
- F × K alignment matrix: how each family distributes visits over core components
- Specialization score: 1 − H_norm(row distribution) averaged over families
- Family-conditioned reward fields

**Process isomers** are defined by family divergence alone (Definition 1):
two correct runs are process isomers if they reach the same normalized
answer and belong to different correct-only process families.  High-value
core disconnectedness is a separate value-landscape diagnostic that
refines, but does not define, process isomerism (see §4.5).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .reward_field import (
    compute_seed_vector,
    diffuse_reward_field,
    make_core_mask,
)


# ── Connected components of the core mask ────────────────────────────

def connected_components_of_mask(
    nodes: Sequence[int],
    mask: np.ndarray,
    adjacency: Dict[int, Set[int]],
) -> List[List[int]]:
    """Return connected components (each = sorted list of block_ids)
    within the subgraph induced by blocks with mask=True.

    Components are sorted by size (largest first).
    """
    selected = {int(nodes[i]) for i, m in enumerate(mask) if bool(m)}
    if not selected:
        return []
    seen: Set[int] = set()
    components: List[List[int]] = []
    for start in selected:
        if start in seen:
            continue
        comp: List[int] = []
        stack = [start]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            comp.append(u)
            for v in adjacency.get(u, set()):
                if v in selected and v not in seen:
                    stack.append(v)
        components.append(sorted(comp))
    components.sort(key=len, reverse=True)
    return components


# ── Family block visits ──────────────────────────────────────────────

def family_block_visits(
    family_members: Sequence[int],
    run_block_sets: Dict[int, Set[int]],
) -> Set[int]:
    """Union of non-trivial block visits for all runs in a family."""
    visited: Set[int] = set()
    for rid in family_members:
        visited |= run_block_sets.get(int(rid), set())
    return visited


# ── F × K alignment matrix + specialization (Eq. 4) ─────────────────

def family_component_alignment(
    families: List[dict],
    components: List[List[int]],
    run_block_sets: Dict[int, Set[int]],
) -> Tuple[np.ndarray, float]:
    """Compute F × K alignment matrix and specialization score.

    A_fk = |{blocks visited by family f} ∩ component k| / |component k|

    Specialization = 1 − mean_f  H(normalised row f) / log K

    Returns (alignment_matrix, specialization_score).
    """
    F, K = len(families), len(components)
    if F == 0 or K == 0:
        return np.zeros((F, K)), math.nan
    A = np.zeros((F, K), dtype=float)
    for fi, fam in enumerate(families):
        visited = family_block_visits(fam["members"], run_block_sets)
        for ki, comp in enumerate(components):
            overlap = visited.intersection(comp)
            A[fi, ki] = float(len(overlap) / max(1, len(comp)))

    # Specialization: row → prob dist → normalised entropy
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


# ── Family-conditioned reward field ──────────────────────────────────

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
    """Build a per-family reward field by restricting correctness labels.

    Outside the family, correctness is set to False.  This asks: *what is
    the reward landscape if only this family's successful reasoning counts?*

    Returns (field, core_mask).
    """
    fam_set = set(int(r) for r in family_members)
    family_correctness = {
        rid: (c and (rid in fam_set))
        for rid, c in run_correctness.items()
    }
    seed = compute_seed_vector(
        run_id=None,
        nodes=nodes,
        block_run_sets=block_run_sets,
        run_correctness=family_correctness,
        min_run_support=min_run_support,
        support_shrink_exp=support_shrink_exp,
    )
    field = diffuse_reward_field(
        seed, transition_matrix, alpha=alpha, n_steps=n_steps,
    )
    mask = make_core_mask(field, positive_quantile)
    return field, mask


# ── Pairwise divergence rates ────────────────────────────────────────

def pairwise_divergence_rates(
    correct_families: List[dict],
    run_block_sets: Dict[int, Set[int]],
    components: List[List[int]],
) -> Dict[str, float]:
    """Compute pairwise family-isomer and core-divergence rates.

    Definition 1 (process isomer) uses family divergence only: two
    correct runs are isomers iff they belong to different correct-only
    process families.

    Core-disjointness is reported as a separate value-landscape
    diagnostic (§4.5 reports it adds only ~1.3 pp beyond family
    divergence alone).

    Returns dict with:
      - family_iso_rate:  Definition-1 isomer rate (family divergence)
      - core_divergence_rate: fraction of pairs visiting disjoint cores
      - family_or_core_rate:  union (not Definition-1; for diagnostics)
    """
    # Build run → family, run → core-component-set
    run_to_fam: Dict[int, int] = {}
    all_correct: List[int] = []
    for fam in correct_families:
        for rid in fam["members"]:
            run_to_fam[int(rid)] = fam["family_id"]
            all_correct.append(int(rid))

    comp_sets = [set(c) for c in components]

    def core_components_visited(rid: int) -> Set[int]:
        blocks = run_block_sets.get(rid, set())
        return {ki for ki, cs in enumerate(comp_sets) if blocks & cs}

    n_pairs = 0
    n_fam_diff = 0
    n_core_disjoint = 0
    n_full_iso = 0

    for i in range(len(all_correct)):
        ri = all_correct[i]
        fi = run_to_fam.get(ri, -1)
        ci = core_components_visited(ri)
        for j in range(i + 1, len(all_correct)):
            rj = all_correct[j]
            fj = run_to_fam.get(rj, -1)
            cj = core_components_visited(rj)
            n_pairs += 1
            fam_diff = fi != fj
            core_disj = len(ci & cj) == 0 and len(ci) > 0 and len(cj) > 0
            if fam_diff:
                n_fam_diff += 1
            if core_disj:
                n_core_disjoint += 1
            if fam_diff or core_disj:
                n_full_iso += 1

    if n_pairs == 0:
        return {
            "family_iso_rate": math.nan,
            "core_divergence_rate": math.nan,
            "family_or_core_rate": math.nan,
            "n_pairs": 0,
        }
    return {
        "family_iso_rate": n_fam_diff / n_pairs,          # Definition 1
        "core_divergence_rate": n_core_disjoint / n_pairs, # value-landscape diagnostic
        "family_or_core_rate": n_full_iso / n_pairs,       # union (not Def 1)
        "n_pairs": n_pairs,
    }
