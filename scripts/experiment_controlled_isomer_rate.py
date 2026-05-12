# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Correct-run controlled pairwise isomer rate.

For cells with >= m correct runs, subsample m correct runs and recompute
the pairwise family-isomer rate on the SAME block scaffold (full-cell graph).
This controls for the confound that high-accuracy cells have more correct
runs and thus more opportunity to discover multiple families.

Output: CSV with columns [model, m, replicate, n_cells, mean_isomer_rate,
median_isomer_rate, multi_family_pct].
"""
from __future__ import annotations

import os, sys, time, json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
from collections import defaultdict
from itertools import combinations
from typing import Dict, Set, List, Any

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
M_VALUES = [4, 8, 16]
N_REPLICATES = 10
PRIMARY_MODELS = ["deepseek_r1_8b", "qwen3_4b_think", "qwen3_4b_inst"]

OUT_DIR = ROOT / "results" / "controlled_isomer_rate" / "20260505_v1"


def pairwise_isomer_rate(correct_only_families: List[dict]) -> float:
    """Fraction of correct-run pairs that are in different families."""
    if len(correct_only_families) <= 1:
        return 0.0
    run_fam = {}
    for fam in correct_only_families:
        for r in fam["members"]:
            run_fam[r] = fam["family_id"]
    runs = sorted(run_fam.keys())
    if len(runs) < 2:
        return 0.0
    n_pairs = 0
    n_diff = 0
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            n_pairs += 1
            if run_fam[runs[i]] != run_fam[runs[j]]:
                n_diff += 1
    return n_diff / n_pairs if n_pairs > 0 else 0.0


def run_controlled_experiment():
    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("See README.md for details on running with your own data.")


if __name__ == "__main__":
    t0 = time.time()
    print("Controlled isomer rate experiment")
    print(f"M values: {M_VALUES}, replicates: {N_REPLICATES}")
    run_controlled_experiment()
    print(f"\nDone in {time.time() - t0:.1f}s")
