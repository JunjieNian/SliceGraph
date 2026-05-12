# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Representation ablation: compare SliceGraph RQ1 primitives under
different slice representations, holding graph construction fixed.

Pipelines:
  1. canonical       -- cached Jaccard kNN (baseline)
  2. cosine_knn      -- re-scored cosine on raw activation keys (existing variant)
  3. pca_{d}_cosine  -- activation keys -> TruncatedSVD(d) -> cosine kNN
  4. minilm_slice    -- slice text (256 tok) -> MiniLM-L6-v2 -> cosine kNN

All use mutual-kNN k=6, same BCC decomposition, same primitives.

Usage:
  python scripts/analyze_representation_ablation.py [--models deepseek_r1_8b]
  python scripts/analyze_representation_ablation.py --models deepseek_r1_8b --skip-minilm
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure
# from knn_viz_server.backend.raw_graph_variants import extract_selected_slice_keys, build_binary_key_matrix  # requires internal infrastructure

from slicegraph.constants import SEP_UP
from slicegraph.typed_state_mdp import cohens_d

NON_CODE = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
K, DIST_SCALE, MAX_NODES = 6, 0.35, 2600
PCA_DIMS = [2, 10, 50]
PRIMS = ["exploration_ratio", "bccs_per_step", "bcc_switch_rate_proxy"]
CHARS_PER_SLICE = 1024  # ~256 tokens x ~4 chars/token
MINILM_LOCAL = None  # set to local path for sentence-transformers/all-MiniLM-L6-v2 if available
_minilm_model = None

# CACHE_LISTS: configure with paths to your own model cache lists
MODEL_CL = {
    "deepseek_r1_8b": "cache_list_deepseek_r1_distill_qwen3_8b.txt",
    "qwen3_4b_think": "cache_list_qwen3_4b_thinking.txt",
    "qwen3_4b_inst": "cache_list_qwen3_4b_instruct.txt",
}


# -- helpers --

def cosine_knn_edges(dense, slice_run, selected, k, dist_scale):
    """mutual-kNN edges from dense (n, d) matrix via cosine similarity."""
    n = dense.shape[0]
    normed = normalize(dense, norm="l2", axis=1)
    S = (normed @ normed.T)
    np.fill_diagonal(S, -1.0)
    local_runs = np.array([int(slice_run[s]) for s in selected])
    # mask same-run
    for i in range(n):
        S[i, local_runs == local_runs[i]] = -1.0

    # top-k per row
    nbr = []
    for i in range(n):
        order = np.argsort(-S[i])[:k]
        nbr.append(set(int(j) for j in order if S[i, j] > 0))

    # mutual + edge construction
    edges, seen = [], set()
    for i in range(n):
        for j in nbr[i]:
            if i not in nbr[j]: continue
            key = (min(i,j), max(i,j))
            if key in seen: continue
            seen.add(key)
            w = float(np.exp(-max(0, 1-S[i,j]) / max(dist_scale, 1e-6)))
            edges.append((int(selected[i]), int(selected[j]), w))
    return edges


def bcc_primitives_from_edges(edges, slice_run, slice_pos, responses):
    """Given edges [(gi, gj, w)], build BCC decomposition and compute
    the 3 headline exploration primitives per run."""
    if len(edges) < 3:
        return None

    G = nx.Graph()
    node_set = set()
    for gi, gj, w in edges:
        G.add_edge(gi, gj, weight=w)
        node_set.update([gi, gj])

    if G.number_of_nodes() < 5:
        return None

    cc = max(nx.connected_components(G), key=len)
    Gcc = G.subgraph(cc).copy()

    bccs = list(nx.biconnected_components(Gcc))
    if not bccs:
        return None

    node_block = {}
    for bid, bcc_nodes in enumerate(bccs):
        for nd in bcc_nodes:
            if nd not in node_block or len(bccs[node_block[nd]]) < len(bcc_nodes):
                node_block[nd] = bid

    n_runs = len(responses)
    run_results = []
    for r in range(n_runs):
        run_slices = []
        for nd in sorted(cc):
            if int(slice_run[nd]) == r:
                run_slices.append((int(slice_pos[nd]), nd))
        run_slices.sort()
        if len(run_slices) < 2:
            continue

        block_seq = [node_block.get(nd) for _, nd in run_slices]
        block_seq = [b for b in block_seq if b is not None]
        T = len(block_seq)
        if T < 3:
            continue

        n_steps = T - 1
        seen_blocks = {block_seq[0]}
        n_explore, n_reflect = 0, 0
        for t in range(1, T):
            b_cur, b_prev = block_seq[t], block_seq[t - 1]
            if b_cur != b_prev:
                if b_cur not in seen_blocks:
                    n_explore += 1
                    seen_blocks.add(b_cur)
                else:
                    n_reflect += 1

        is_correct = bool(responses[r].get("is_correct", False))
        run_results.append({
            "exploration_ratio": n_explore / max(1, n_steps),
            "bccs_per_step": len(seen_blocks) / max(1, n_steps),
            "bcc_switch_rate_proxy": (n_explore + n_reflect) / max(1, n_steps),
            "is_correct": is_correct,
        })

    return run_results if len(run_results) >= 5 else None


def _get_minilm():
    """Lazy-load MiniLM-L6-v2 (singleton)."""
    global _minilm_model
    if _minilm_model is None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        path = MINILM_LOCAL if (MINILM_LOCAL and os.path.isdir(MINILM_LOCAL)) else "sentence-transformers/all-MiniLM-L6-v2"
        _minilm_model = SentenceTransformer(path, device="cpu")
        print(f"  [minilm loaded] {path}")
    return _minilm_model


def _slice_texts(prob, selected, slice_run, slice_pos):
    """Extract text window for each selected slice, adaptive to run length."""
    responses = prob.get("responses", [])
    run_texts = {}
    for resp in responses:
        rid = int(resp.get("run_index", resp.get("run_id", 0)))
        run_texts[rid] = resp.get("generated_text", "") or ""

    from collections import defaultdict
    run_max_pos = defaultdict(int)
    for gi in selected:
        rid = int(slice_run[gi])
        run_max_pos[rid] = max(run_max_pos[rid], int(slice_pos[gi]))

    texts = []
    for gi in selected:
        rid = int(slice_run[gi])
        pos = int(slice_pos[gi])
        full = run_texts.get(rid, "")
        n_slices_run = run_max_pos[rid] + 1
        window = max(1, len(full) // max(1, n_slices_run))
        start = pos * window
        end = start + window
        chunk = full[start:end].strip()
        if not chunk:
            chunk = "(empty)"
        texts.append(chunk)
    return texts


def extract_from_canonical(payload):
    """Extract per-run primitives from a canonical payload."""
    if payload is None: return None
    topo = payload.get("topological_cot", {})
    if not topo.get("available"): return None
    trajs = topo.get("trajectories", [])
    if not trajs: return None
    out = []
    for t in trajs:
        sd = t.get("step_distribution", {})
        expl = sd.get("exploration")
        refl = sd.get("reflection")
        bps = t.get("bccs_per_step")
        if expl is None or refl is None or bps is None: continue
        out.append({
            "exploration_ratio": expl,
            "bccs_per_step": bps,
            "bcc_switch_rate_proxy": expl + refl,
            "is_correct": bool(t.get("is_correct", False)),
        })
    return out if len(out) >= 5 else None


def pool_d(all_results):
    """Compute pooled Cohen's d from list of per-problem run-result lists."""
    agg = {p: {"corr": [], "incorr": []} for p in PRIMS}
    for res in all_results:
        if res is None: continue
        for r in res:
            bucket = "corr" if r["is_correct"] else "incorr"
            for p in PRIMS:
                agg[p][bucket].append(r[p])
    out = {}
    for p in PRIMS:
        c, i = np.array(agg[p]["corr"]), np.array(agg[p]["incorr"])
        out[p] = cohens_d(c, i)
        out["n_corr"] = len(c)
        out["n_incorr"] = len(i)
    return out


# -- main --

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODEL_CL.keys()))
    ap.add_argument("--max-problems", type=int, default=0)
    ap.add_argument("--skip-minilm", action="store_true")
    args = ap.parse_args()

    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("See README.md for details on running with your own data.")


if __name__ == "__main__":
    main()
