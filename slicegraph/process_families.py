"""Process-family detection via co-visitation graph + community detection (Section 3.3).

A process family is a group of reasoning runs that visit similar subsets
of non-trivial BCC blocks.  Similarity is measured by weighted Jaccard
(blocks weighted by inverse response-coverage), and community detection
(Louvain by default) partitions the run-run graph into families.

All functions take generic Python data structures and do not depend on
internal data-loading infrastructure.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np


# ── 1. Extract per-run block visit sets ─────────────────────────────

def extract_run_block_sets(payload: dict) -> Dict[int, Set[int]]:
    """Return {run_id: set(non_trivial_block_ids)} from a SliceGraph payload.

    Walks node_bcc_map + slice_runs to aggregate the set of BCC blocks
    each run visits, filtering out trivial (K2) blocks.
    """
    rtc = payload.get("role_threshold_cache", {})
    selected = rtc.get("selected_slices", [])
    slice_runs = rtc.get("slice_runs", [])
    node_bcc_map = rtc.get("node_bcc_map", {})

    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    trivial_ids = {b["block_id"] for b in blocks if b.get("is_trivial", False)}

    run_blocks: Dict[int, Set[int]] = defaultdict(set)
    for local_idx in range(len(selected)):
        rid = slice_runs[local_idx] if local_idx < len(slice_runs) else -1
        if rid < 0:
            continue
        bids = node_bcc_map.get(str(local_idx), node_bcc_map.get(local_idx, []))
        for bid in bids:
            bid_int = int(bid)
            if bid_int not in trivial_ids:
                run_blocks[rid].add(bid_int)
    return dict(run_blocks)


# ── 2. Build run-run co-visitation graph (weighted Jaccard) ─────────

def build_covisitation_graph(
    run_block_sets: Dict[int, Set[int]],
    block_info: List[dict],
    jaccard_threshold: float = 0.05,
) -> nx.Graph:
    """Build run-run graph with weighted Jaccard similarity edges.

    Block weights: 1 / response_coverage (rarer blocks count more).
    Jaccard = sum(min weights in intersection) / sum(max weights in union).
    """
    block_weight = {}
    for b in block_info:
        cov = b.get("response_coverage", 1.0)
        block_weight[b["block_id"]] = 1.0 / max(cov, 0.01)

    rids = sorted(run_block_sets.keys())
    G = nx.Graph()
    for rid in rids:
        G.add_node(rid)

    for i in range(len(rids)):
        ri = rids[i]
        si = run_block_sets[ri]
        if not si:
            continue
        for j in range(i + 1, len(rids)):
            rj = rids[j]
            sj = run_block_sets[rj]
            if not sj:
                continue
            union = si | sj
            inter = si & sj
            if not inter:
                continue
            w_inter = sum(block_weight.get(bid, 1.0) for bid in inter)
            w_union = sum(block_weight.get(bid, 1.0) for bid in union)
            jacc = w_inter / w_union if w_union > 0 else 0.0
            if jacc >= jaccard_threshold:
                G.add_edge(ri, rj, weight=jacc)
    return G


# ── 3. Community detection → process families ───────────────────────

def _run_community_detection(
    G: nx.Graph,
    *,
    algo: str,
    resolution: float,
    seed: int,
) -> List[Set[int]]:
    """Dispatch to the requested community-detection algorithm.

    Supported: "louvain", "greedy_modularity", "label_propagation".
    Returns a list of communities, each as a set of node ids.
    """
    if G.number_of_nodes() == 0:
        return []
    try:
        if algo == "louvain":
            comms = nx.community.louvain_communities(
                G, weight="weight", resolution=resolution, seed=seed,
            )
        elif algo == "greedy_modularity":
            comms = nx.community.greedy_modularity_communities(
                G, weight="weight", resolution=resolution,
            )
        elif algo == "label_propagation":
            import random as _random
            _random.seed(seed)
            np.random.seed(seed)
            comms = list(nx.community.label_propagation_communities(G))
        else:
            raise ValueError(f"unknown community_algo: {algo}")
    except Exception:
        comms = [set(G.nodes())]
    return [set(c) for c in comms]


def detect_families(
    G: nx.Graph,
    run_correctness: Dict[int, bool],
    *,
    resolution: float = 1.0,
    seed: int = 42,
    algo: str = "louvain",
) -> Dict[str, Any]:
    """Run community detection on full graph and correct-only subgraph.

    Returns dict with families, correct_only_families, and counts.
    """
    if G.number_of_nodes() < 2:
        return {
            "families": [],
            "correct_only_families": [],
            "n_families": 0,
            "n_correct_only_families": 0,
        }

    comms = _run_community_detection(G, algo=algo, resolution=resolution, seed=seed)

    families = []
    for idx, members in enumerate(comms):
        n_correct = sum(1 for r in members if run_correctness.get(r, False))
        n_incorrect = sum(1 for r in members if not run_correctness.get(r, False))
        families.append({
            "family_id": idx,
            "members": sorted(members),
            "size": len(members),
            "n_correct": n_correct,
            "n_incorrect": n_incorrect,
            "correct_ratio": n_correct / max(1, len(members)),
        })

    # Correct-only subgraph
    correct_rids = {r for r, c in run_correctness.items() if c and r in G}
    correct_only_families: List[dict] = []
    if len(correct_rids) >= 2:
        Gc = G.subgraph(correct_rids).copy()
        comms_c = _run_community_detection(
            Gc, algo=algo, resolution=resolution, seed=seed,
        )
        for idx, members in enumerate(comms_c):
            correct_only_families.append({
                "family_id": idx,
                "members": sorted(members),
                "size": len(members),
            })

    return {
        "families": families,
        "correct_only_families": correct_only_families,
        "n_families": len(families),
        "n_correct_only_families": len(correct_only_families),
    }


# ── 4. Fork analysis ────────────────────────────────────────────────

def analyze_forks(
    families: List[dict],
    run_block_sets: Dict[int, Set[int]],
    block_info: List[dict],
) -> List[dict]:
    """Identify decision-point blocks where families diverge."""
    decision_blocks = [b for b in block_info if b.get("block_type") == "decision_point"]
    if not decision_blocks or not families:
        return []

    run_to_family: Dict[int, int] = {}
    for fam in families:
        for rid in fam["members"]:
            run_to_family[rid] = fam["family_id"]

    fork_rows = []
    for db in decision_blocks:
        bid = db["block_id"]
        families_through: Dict[int, int] = Counter()
        for rid, bset in run_block_sets.items():
            if bid in bset:
                fid = run_to_family.get(rid, -1)
                families_through[fid] += 1
        if len(families_through) < 2:
            continue
        fork_rows.append({
            "block_id": bid,
            "block_type": db.get("block_type", "decision_point"),
            "temporal_span": db.get("temporal_span", 0.0),
            "n_families_through": len(families_through),
            "families_through": dict(families_through),
            "total_runs_through": sum(families_through.values()),
        })
    return fork_rows


# ── 5. Length control ────────────────────────────────────────────────

def check_length_control(
    families: List[dict],
    trajectories: List[dict],
) -> float:
    """Between-family length variance / total variance.

    Returns ratio in [0, 1].  Low → families are NOT just length clusters.
    """
    run_len = {t["run_id"]: t.get("n_steps", 0) for t in trajectories}
    if not families or not run_len:
        return math.nan

    all_lens = []
    family_means = []
    family_sizes = []
    for fam in families:
        fam_lens = [run_len.get(r, 0) for r in fam["members"] if r in run_len]
        if not fam_lens:
            continue
        all_lens.extend(fam_lens)
        family_means.append(np.mean(fam_lens))
        family_sizes.append(len(fam_lens))

    if len(all_lens) < 3 or len(family_means) < 2:
        return math.nan

    total_var = float(np.var(all_lens, ddof=1))
    if total_var < 1e-12:
        return math.nan

    grand_mean = np.mean(all_lens)
    between_var = sum(
        n * (m - grand_mean) ** 2 for n, m in zip(family_sizes, family_means)
    ) / max(1, len(all_lens) - 1)

    return float(between_var / total_var)
