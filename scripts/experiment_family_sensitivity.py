# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Family construction sensitivity sweep.

Sweeps Louvain resolution x edge threshold and reports multi-family rate
and pairwise isomer rate for each configuration.  Also ablates full-cell
vs correct-only block coverage weights.

Output: heatmap CSV + summary table.
"""
from __future__ import annotations

import os, sys, time, json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set, List, Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure

from slicegraph.constants import SEP_UP, LOUVAIN_SEED
from slicegraph.process_families import (
    extract_run_block_sets,
    detect_families,
)

# CACHE_LISTS: configure with paths to your own model cache lists

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
NON_CODE = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
PRIMARY_MODELS = ["deepseek_r1_8b", "qwen3_4b_think", "qwen3_4b_inst"]

RESOLUTIONS = [0.5, 1.0, 1.5, 2.0]
THRESHOLDS = [0.025, 0.05, 0.1]
WEIGHT_MODES = ["full_cell", "correct_only"]

OUT_DIR = ROOT / "results" / "family_sensitivity" / "20260505_v1"


def build_covisitation_graph_custom(
    run_block_sets: Dict[int, Set[int]],
    block_weight: Dict[int, float],
    jaccard_threshold: float,
) -> nx.Graph:
    """Build run-run graph with custom block weights and threshold."""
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
            inter = si & sj
            if not inter:
                continue
            union = si | sj
            w_inter = sum(block_weight.get(bid, 1.0) for bid in inter)
            w_union = sum(block_weight.get(bid, 1.0) for bid in union)
            jacc = w_inter / w_union if w_union > 0 else 0.0
            if jacc >= jaccard_threshold:
                G.add_edge(ri, rj, weight=jacc)
    return G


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


def compute_block_weights(
    run_block_sets: Dict[int, Set[int]],
    run_correctness: Dict[int, bool],
    mode: str,
) -> Dict[int, float]:
    """Compute block coverage weights."""
    if mode == "correct_only":
        relevant_runs = {r for r, c in run_correctness.items() if c}
    else:
        relevant_runs = set(run_block_sets.keys())

    n_total = len(relevant_runs)
    if n_total == 0:
        return {}

    block_visitors: Dict[int, int] = defaultdict(int)
    for rid, blocks in run_block_sets.items():
        if rid not in relevant_runs:
            continue
        for bid in blocks:
            block_visitors[bid] += 1

    return {bid: 1.0 / max(cnt / n_total, 0.01) for bid, cnt in block_visitors.items()}


def run_sensitivity_sweep():
    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("See README.md for details on running with your own data.")


if __name__ == "__main__":
    t0 = time.time()
    print("Family construction sensitivity sweep")
    run_sensitivity_sweep()
    print(f"\nDone in {time.time() - t0:.1f}s")
