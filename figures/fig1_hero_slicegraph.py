#!/usr/bin/env python3
"""Figure 1 — SliceGraph as a measurement object (hero teaser).

2 rows × 3 columns, TEXT_WIDTH × 3.8 in, no LaTeX dependency.
Row (a): three SliceGraph renderings of three different problems,
each with a different coloring (BCC role / process family / reward field).
Row (b): case-matched analytical curves.

Cases (from results/paper_figures/20260420/candidate_cases_top.csv):
    C1  qwen3_4b_think / hmmt25 / hmmt25-15  → role coloring + trajectory
    C2  qwen3_4b_think / aime25 / 9          → family coloring + fingerprint
    C3  deepseek_r1_8b / gpqa  / gpqa-80     → reward coloring + reward vs τ

All graph positions computed via spring layout (seed=42) and cached under
results/paper_figures/20260424/spring_layouts/<case>.json so re-runs are
deterministic and fast.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "paper_figures"))

from paper_style import (  # noqa: E402
    apply_style, panel_label, TEXT_WIDTH,
    C_CORRECT, C_INCORRECT, C_ACCENT, C_NEUTRAL, C_CORE,
    STAR_GOLD,
)

apply_style()

# --- Case specs -----------------------------------------------------
CASES: List[Dict[str, Any]] = [
    {
        "cid": "C1",
        "model": "qwen3_4b_think",
        "dataset": "hmmt25",
        "problem_id": "hmmt25-15",
        "cache_list": "cache_list_qwen3_4b_thinking.txt",
        "coloring": "role",
        "headline": "C1 HMMT25-15 · shared-trunk anchored",
    },
    {
        "cid": "C2",
        "model": "qwen3_4b_think",
        "dataset": "aime25",
        "problem_id": "9",
        "cache_list": "cache_list_qwen3_4b_thinking.txt",
        "coloring": "family",
        "headline": "C2 AIME25-9 · multi-family",
    },
    {
        "cid": "C3",
        "model": "deepseek_r1_8b",
        "dataset": "gpqa",
        "problem_id": "gpqa-80",
        "cache_list": "cache_list_deepseek_r1_0528_qwen3_8b.txt",
        "coloring": "reward",
        "headline": "C3 GPQA-80 · multi-modal core",
    },
]

# Role palette (matches paper text).
ROLE_COLOR = {
    "shared_trunk": "#2E7D32",     # green
    "answer_basin": "#E6A100",     # gold
    "decision_point": "#E57373",   # coral
    "weak_basin": "#90A4AE",       # blue-grey
    "intermediate": "#CFD8DC",     # light grey
}

# Categorical family palette (up to 8).
FAMILY_PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
    "#ff7f0e", "#17becf", "#8c564b", "#bcbd22",
]

CASE_STUDY_DIR = (ROOT / "results" / "reward_dynamics"
                  / "20260416_reward_dynamics_v1" / "case_studies")
REWARD_PER_BLOCK = {
    "deepseek_r1_8b":
        ROOT / "results/reward_field_regions/20260412_reward_field_regions_v2/"
        "tables/reward_field_regions_per_block_20260412_v3_deepseek.csv",
    "qwen3_4b_think":
        ROOT / "results/reward_field_regions/20260412_reward_field_regions_v2/"
        "tables/reward_field_regions_per_block_20260412_v3_think.csv",
    "qwen3_4b_inst":
        ROOT / "results/reward_field_regions/20260412_reward_field_regions_v2/"
        "tables/reward_field_regions_per_block_20260412_v3_inst.csv",
}

LAYOUT_CACHE_DIR = (ROOT / "results" / "paper_figures" / "20260424"
                    / "spring_layouts")


# --------------------------------------------------------------------
# Payload construction
# --------------------------------------------------------------------
def load_case_payload(case: Dict[str, Any], *,
                      max_vis_nodes: int = 420) -> Dict[str, Any]:
    """Load problem record from cache and build full_sequence payload."""
    from alignment_lite import load_problems
    from batch_export_analysis import dataset_name, parse_cache_list
    from knn_viz_server.backend.graph_payloads import build_full_sequence_payload

    cache_paths = parse_cache_list(str(ROOT / case["cache_list"]))
    target_ds = case["dataset"]
    target_pid = case["problem_id"]
    match_cache = None
    for cp in cache_paths:
        if dataset_name(cp) == target_ds:
            match_cache = cp
            break
    if match_cache is None:
        raise FileNotFoundError(
            f"No cache for dataset={target_ds} in {case['cache_list']}")

    problems = load_problems(Path(match_cache), sep_up=8)
    prob = None
    for p in problems:
        if str(p.get("problem_id")) == target_pid:
            prob = p
            break
    if prob is None:
        raise ValueError(
            f"problem_id={target_pid} not in cache {match_cache}")

    # Full payload (needed for correct block assignment / reward lookup).
    payload = build_full_sequence_payload(
        prob, neighbor_k=6, mutual_knn=True,
        dist_scale=0.35, max_nodes=2600,
    )
    # Downsampled payload purely for visualisation layout (fewer nodes →
    # the spring layout spreads out instead of compressing into a ball).
    vis_payload = build_full_sequence_payload(
        prob, neighbor_k=6, mutual_knn=True,
        dist_scale=0.35, max_nodes=max_vis_nodes,
    )
    return {"prob": prob, "payload": payload, "vis_payload": vis_payload}


def build_graph_nodes_edges(bundle: Dict[str, Any], case: Dict[str, Any]
                            ) -> Dict[str, Any]:
    """Extract node list, edge list, and spring positions.

    Returns dict with:
      nodes: list of {local_idx, global_slice, run_id, pos, bcc_block_id,
                      is_correct}
      edges: list of (i, j, weight)
      positions: {local_idx: (x, y)}
    """
    prob = bundle["prob"]
    # Use the downsampled visualisation payload for layout / graph struct.
    payload = bundle.get("vis_payload", bundle["payload"])
    rtc = payload["role_threshold_cache"]
    selected = rtc["selected_slices"]
    slice_runs_map = rtc["slice_runs"]
    node_bcc_map = rtc["node_bcc_map"]

    responses = prob["responses"]
    run_is_correct = {i: bool(r.get("is_correct"))
                      for i, r in enumerate(responses)}

    slice_info = np.asarray(prob["slice_info"])
    slice_pos_all = slice_info[:, 1].astype(int)
    slice_run_all = slice_info[:, 0].astype(int)

    # Pre-compute block-type priority so nodes that belong to multiple
    # BCCs (articulation points) get classified by the MOST informative
    # role, not by arbitrary list order.
    blocks_info = {int(b["block_id"]): b
                   for b in payload["bcc_analysis"]["blocks"]}
    role_priority = {
        "shared_trunk": 5, "answer_basin": 4, "weak_basin": 3,
        "decision_point": 2, "intermediate": 1,
    }

    def pick_bid(bids: List[int]) -> int:
        if not bids:
            return -1
        best = int(bids[0]); best_pri = -1
        for bid in bids:
            bt = blocks_info.get(int(bid), {}).get("block_type", "intermediate")
            pri = role_priority.get(bt, 0)
            if pri > best_pri:
                best_pri = pri; best = int(bid)
        return best

    # Build nodes
    nodes = []
    for local_idx, gs in enumerate(selected):
        rid = int(slice_runs_map[local_idx])
        bids = node_bcc_map.get(str(local_idx), node_bcc_map.get(local_idx, []))
        nodes.append({
            "local_idx": local_idx,
            "global_slice": int(gs),
            "run_id": rid,
            "pos": int(slice_pos_all[int(gs)]),
            "bcc_block_id": pick_bid(bids),
            "is_correct": run_is_correct.get(rid, False),
        })

    # Build mutual-KNN edges (k=6, matching canonical construction)
    knn_indices = np.asarray(prob["knn_indices"])
    knn_dists = np.asarray(prob["knn_dists"]) if prob.get("knn_dists") is not None else None
    k = min(6, knn_indices.shape[1])
    # For speed build a set-of-neighbors for each involved global slice.
    selected_set = set(int(s) for s in selected)
    local_of_gs = {int(gs): li for li, gs in enumerate(selected)}

    # Mutual check using full matrix is O(N*k); acceptable.
    neighbor_set = {}
    for gs in selected_set:
        neighbor_set[gs] = set(int(j) for j in knn_indices[gs, :k])

    edges_raw = []
    seen = set()
    for gs in selected:
        gs = int(gs)
        li = local_of_gs[gs]
        for kk in range(k):
            jj = int(knn_indices[gs, kk])
            if jj == gs or jj not in selected_set:
                continue
            # mutual check
            if gs not in neighbor_set.get(jj, set()):
                continue
            key = (min(gs, jj), max(gs, jj))
            if key in seen:
                continue
            seen.add(key)
            dist = float(knn_dists[gs, kk]) if knn_dists is not None else 0.5
            # weight ∝ 1/(dist+eps); matches `dist_scale=0.35` convention:
            # sim = exp(-dist/0.35)
            w = float(np.exp(-dist / 0.35))
            lj = local_of_gs[jj]
            edges_raw.append((li, lj, w))

    # Spring layout
    case_key = f"{case['model']}__{case['dataset']}__{case['problem_id']}"
    LAYOUT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = LAYOUT_CACHE_DIR / f"{case_key}.json"
    if cache_file.exists():
        with cache_file.open() as f:
            cached = json.load(f)
        if cached.get("n_nodes") == len(nodes) and cached.get("n_edges") == len(edges_raw):
            positions = {int(k): tuple(v) for k, v in cached["positions"].items()}
        else:
            positions = None
    else:
        positions = None

    if positions is None:
        G = nx.Graph()
        for n in nodes:
            G.add_node(n["local_idx"])
        for u, v, w in edges_raw:
            G.add_edge(u, v, weight=max(w, 1e-3))
        n_nodes = len(nodes)
        # Larger k → more spread (less clumping into a single ball).
        pos = nx.spring_layout(
            G,
            weight="weight",
            seed=42,
            k=max(0.7, 3.5 / max(1.0, np.sqrt(n_nodes))),
            iterations=150,
        )
        positions = {int(k): (float(v[0]), float(v[1])) for k, v in pos.items()}
        with cache_file.open("w") as f:
            json.dump({
                "case": case_key,
                "n_nodes": len(nodes),
                "n_edges": len(edges_raw),
                "positions": {str(k): list(v) for k, v in positions.items()},
            }, f)

    return {"nodes": nodes, "edges": edges_raw, "positions": positions}


# --------------------------------------------------------------------
# Coloring helpers
# --------------------------------------------------------------------
def block_info_by_id(payload: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {int(b["block_id"]): b
            for b in payload["bcc_analysis"]["blocks"]}


def role_colors(nodes, payload) -> List[str]:
    binfo = block_info_by_id(payload)
    out = []
    for n in nodes:
        bid = n["bcc_block_id"]
        bt = binfo.get(bid, {}).get("block_type", "intermediate")
        out.append(ROLE_COLOR.get(bt, ROLE_COLOR["intermediate"]))
    return out


def family_colors(nodes, case) -> Tuple[List[str], Dict[int, int]]:
    """Colour each node by run's family_id (correct-only families coloured,
    incorrect runs / non-family-3 correct runs → light grey)."""
    case_key = f"{case['model']}__{case['dataset']}__{case['problem_id']}"
    fk_path = CASE_STUDY_DIR / f"{case_key}__family_kernels.json"
    run_family: Dict[int, int] = {}
    if fk_path.exists():
        fk = json.load(fk_path.open())
        for f in fk.get("families", []):
            for m in f.get("members", []):
                run_family[int(m)] = int(f["family_id"])
    else:
        # Fallback: compute families from payload's co-visit graph.
        run_family = _compute_families_from_payload_case(case, nodes)

    # Build stable palette
    uniq_fids = sorted(set(run_family.values()))
    fam_color = {fid: FAMILY_PALETTE[i % len(FAMILY_PALETTE)]
                 for i, fid in enumerate(uniq_fids)}

    colors = []
    for n in nodes:
        rid = n["run_id"]
        if rid in run_family and n["is_correct"]:
            colors.append(fam_color[run_family[rid]])
        else:
            colors.append("#D5D5D5")
    return colors, run_family


def _compute_families_from_payload_case(case, nodes) -> Dict[int, int]:
    """Reconstruct families for C2 (no family_kernels.json on disk).

    Build run-run co-visit graph (weighted Jaccard over non-trivial BCCs) and
    run Louvain; matches analyze_process_families default config.
    """
    # This requires the full payload; we reload it.
    bundle = load_case_payload(case)
    payload = bundle["payload"]
    prob = bundle["prob"]
    rtc = payload["role_threshold_cache"]
    blocks = payload["bcc_analysis"]["blocks"]
    trivial = {int(b["block_id"]) for b in blocks
               if b.get("is_trivial", False)}
    selected = rtc["selected_slices"]
    slice_runs = rtc["slice_runs"]
    node_bcc_map = rtc["node_bcc_map"]
    run_blocks: Dict[int, set] = defaultdict(set)
    for li in range(len(selected)):
        rid = int(slice_runs[li])
        bids = node_bcc_map.get(str(li), node_bcc_map.get(li, []))
        for bid in bids:
            bid_int = int(bid)
            if bid_int not in trivial:
                run_blocks[rid].add(bid_int)

    responses = prob["responses"]
    correct_runs = [i for i, r in enumerate(responses) if r.get("is_correct")]

    # Weighted Jaccard on correct runs only
    G = nx.Graph()
    for r in correct_runs:
        G.add_node(r)
    for i, a in enumerate(correct_runs):
        for b in correct_runs[i + 1:]:
            sa = run_blocks[a]
            sb = run_blocks[b]
            if not sa or not sb:
                continue
            jac = len(sa & sb) / max(1, len(sa | sb))
            if jac >= 0.05:
                G.add_edge(a, b, weight=jac)
    try:
        comms = nx.community.louvain_communities(
            G, weight="weight", resolution=1.0, seed=42)
    except Exception:
        comms = [set(G.nodes())]
    run_family: Dict[int, int] = {}
    for fid, c in enumerate(sorted(comms, key=lambda s: -len(s))):
        if len(c) < 3:
            continue
        for r in c:
            run_family[int(r)] = fid
    return run_family


def reward_colors(nodes, payload, case) -> Tuple[List[float], float, float]:
    """Return (values_per_node, vmin, vmax) based on propagated reward."""
    csv_path = REWARD_PER_BLOCK.get(case["model"])
    vals_by_block: Dict[int, float] = {}
    is_core: Dict[int, bool] = {}
    if csv_path and csv_path.exists():
        df = pd.read_csv(csv_path)
        sub = df[(df["dataset"] == case["dataset"])
                 & (df["problem_id"].astype(str) == str(case["problem_id"]))]
        for _, r in sub.iterrows():
            vals_by_block[int(r["block_id"])] = float(r["propagated_reward"])
            is_core[int(r["block_id"])] = bool(r["is_high_value_core"])

    vals = []
    for n in nodes:
        v = vals_by_block.get(n["bcc_block_id"], 0.0)
        vals.append(v)
    if vals:
        vmax = max(abs(np.percentile(vals, 98)),
                   abs(np.percentile(vals, 2)), 1e-3)
        vmin = -vmax
    else:
        vmin, vmax = -1.0, 1.0
    return vals, vmin, vmax, is_core


# --------------------------------------------------------------------
# Panel drawers — row (a)
# --------------------------------------------------------------------
def draw_graph_panel(ax, case, bundle, graph, colors_or_vals,
                     coloring_type, extra=None):
    """Draw the spring-layout graph with circle (correct) / cross
    (incorrect) markers and faint edges.

    To suppress single-run noise we only render nodes that belong to a
    non-trivial BCC block (641/671 in C1 are trivial K2 edges).  Edges
    are likewise filtered to connections between non-trivial nodes.
    """
    payload = bundle["payload"]
    nodes = graph["nodes"]
    edges = graph["edges"]
    pos = graph["positions"]

    trivial_bids = {int(b["block_id"]) for b in payload["bcc_analysis"]["blocks"]
                    if b.get("is_trivial", False)}
    keep_set = {n["local_idx"] for n in nodes
                if n["bcc_block_id"] not in trivial_bids
                and n["bcc_block_id"] >= 0}
    # If filtering would leave < 30 nodes keep everything (graceful fallback).
    if len(keep_set) < 30:
        keep_set = {n["local_idx"] for n in nodes}
    kept_nodes = [n for n in nodes if n["local_idx"] in keep_set]

    # Edges only between kept nodes.
    segs = []
    for (u, v, w) in edges:
        if u in keep_set and v in keep_set and u in pos and v in pos:
            segs.append([pos[u], pos[v]])
    if segs:
        lc = LineCollection(segs, linewidths=0.3, colors="#b0b0b0",
                            alpha=0.35, zorder=1)
        ax.add_collection(lc)

    xs_c = [pos[n["local_idx"]][0] for n in kept_nodes if n["is_correct"]]
    ys_c = [pos[n["local_idx"]][1] for n in kept_nodes if n["is_correct"]]
    xs_i = [pos[n["local_idx"]][0] for n in kept_nodes if not n["is_correct"]]
    ys_i = [pos[n["local_idx"]][1] for n in kept_nodes if not n["is_correct"]]

    nodes = kept_nodes  # shadow so downstream sections use filtered set
    # Also filter parallel color arrays (keep in sync with kept_nodes).
    if coloring_type in ("role", "family") and colors_or_vals is not None:
        orig_nodes = graph["nodes"]
        idx_keep = [i for i, n in enumerate(orig_nodes)
                    if n["local_idx"] in keep_set]
        colors_or_vals = [colors_or_vals[i] for i in idx_keep]
    if coloring_type == "reward" and extra is not None:
        orig_nodes = graph["nodes"]
        idx_keep = [i for i, n in enumerate(orig_nodes)
                    if n["local_idx"] in keep_set]
        extra = dict(extra)
        extra["vals"] = [extra["vals"][i] for i in idx_keep]

    if coloring_type == "role":
        cols = colors_or_vals
        cc = [c for c, n in zip(cols, nodes) if n["is_correct"]]
        ci = [c for c, n in zip(cols, nodes) if not n["is_correct"]]
        ax.scatter(xs_c, ys_c, c=cc, s=14, marker="o",
                   edgecolors="white", linewidths=0.4, alpha=0.95, zorder=3)
        ax.scatter(xs_i, ys_i, c=ci, s=18, marker="x",
                   linewidths=0.75, alpha=0.85, zorder=3)
    elif coloring_type == "family":
        cols = colors_or_vals
        cc = [c for c, n in zip(cols, nodes) if n["is_correct"]]
        ci = [c for c, n in zip(cols, nodes) if not n["is_correct"]]
        ax.scatter(xs_c, ys_c, c=cc, s=14, marker="o",
                   edgecolors="white", linewidths=0.4, alpha=0.95, zorder=3)
        ax.scatter(xs_i, ys_i, c=ci, s=16, marker="x",
                   linewidths=0.65, alpha=0.5, zorder=2)
    elif coloring_type == "reward":
        vals, vmin, vmax, is_core = extra["vals"], extra["vmin"], extra["vmax"], extra["is_core"]
        vc = [v for v, n in zip(vals, nodes) if n["is_correct"]]
        vi = [v for v, n in zip(vals, nodes) if not n["is_correct"]]
        cmap = plt.cm.RdBu_r
        ax.scatter(xs_c, ys_c, c=vc, cmap=cmap, vmin=vmin, vmax=vmax,
                   s=14, marker="o", edgecolors="white",
                   linewidths=0.35, alpha=0.95, zorder=3)
        ax.scatter(xs_i, ys_i, c=vi, cmap=cmap, vmin=vmin, vmax=vmax,
                   s=18, marker="x", linewidths=0.75, alpha=0.85, zorder=3)
        # Overlay star at high-value-core block centroids.
        binfo = block_info_by_id(payload)
        core_bids = [bid for bid, flag in is_core.items() if flag]
        for cb in core_bids:
            # compute centroid of nodes in this block
            xs_b = [pos[n["local_idx"]][0] for n in nodes
                    if n["bcc_block_id"] == cb]
            ys_b = [pos[n["local_idx"]][1] for n in nodes
                    if n["bcc_block_id"] == cb]
            if xs_b:
                ax.scatter([np.mean(xs_b)], [np.mean(ys_b)],
                           marker="*", s=70, c=STAR_GOLD,
                           edgecolors="#6D4C00", linewidths=0.5,
                           zorder=6)

    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)

    ax.set_title(case["headline"], fontsize=5.6, pad=2, loc="left")


# --------------------------------------------------------------------
# Row (b) panels
# --------------------------------------------------------------------
# Ordered block types for trajectory axis.
BLOCK_ORDER = [
    "intermediate", "shared_trunk", "decision_point",
    "weak_basin", "answer_basin",
]
BLOCK_ORDER_LABEL = [
    "interm.", "trunk", "dec.pt", "weak.b.", "ans.basin",
]


def draw_trajectory_panel(ax, bundle, case):
    """b1 — stacked-area block-type distribution over τ for CORRECT runs,
    with a thin overlay of incorrect-run trunk dwell for contrast.

    Matches row-(a1) coloring: reviewers can read the same palette twice
    (static graph in a1, time-resolved in b1).  More informative than a
    collapsed scalar because role structure genuinely is the
    measurement object.
    """
    payload = bundle["payload"]
    rtc = payload["role_threshold_cache"]
    blocks_info = block_info_by_id(payload)
    selected = rtc["selected_slices"]
    slice_runs = rtc["slice_runs"]
    node_bcc_map = rtc["node_bcc_map"]

    prob = bundle["prob"]
    slice_info = np.asarray(prob["slice_info"])
    slice_pos_all = slice_info[:, 1].astype(int)
    responses = prob["responses"]
    run_correct = {i: bool(r.get("is_correct")) for i, r in enumerate(responses)}

    # Per-slice (tau, role) for correct runs.
    per_run_max = {}
    for li in range(len(selected)):
        rid = int(slice_runs[li])
        gs = int(selected[li])
        pos = int(slice_pos_all[gs])
        per_run_max[rid] = max(per_run_max.get(rid, 0), pos)

    pri_map = {"shared_trunk": 5, "answer_basin": 4, "weak_basin": 3,
               "decision_point": 2, "intermediate": 1}
    stack_roles = ["shared_trunk", "answer_basin", "weak_basin",
                   "decision_point", "intermediate"]

    recs_correct = []   # (tau, role)
    recs_wrong = []
    for li in range(len(selected)):
        rid = int(slice_runs[li])
        gs = int(selected[li])
        pos = int(slice_pos_all[gs])
        bids = node_bcc_map.get(str(li), node_bcc_map.get(li, []))
        best_bt = "intermediate"; best_pri = -1
        for bid in bids:
            bt = blocks_info.get(int(bid), {}).get("block_type", "intermediate")
            pri = pri_map.get(bt, 0)
            if pri > best_pri:
                best_pri = pri; best_bt = bt
        tau = pos / max(1.0, per_run_max.get(rid, 1))
        if run_correct.get(rid, False):
            recs_correct.append((tau, best_bt))
        else:
            recs_wrong.append((tau, best_bt))

    n_bins = 12
    tau_bins = np.linspace(0, 1, n_bins + 1)
    centers = 0.5 * (tau_bins[:-1] + tau_bins[1:])

    def frac_matrix(recs):
        out = {bt: np.zeros(n_bins) for bt in stack_roles}
        tot = np.zeros(n_bins)
        for tau, bt in recs:
            b = min(n_bins - 1, int(tau * n_bins))
            out[bt][b] += 1
            tot[b] += 1
        for bt in stack_roles:
            out[bt] = np.where(tot > 0, out[bt] / np.maximum(1, tot), 0)
        return out

    f_corr = frac_matrix(recs_correct)

    # Stacked area with consistent role colours.
    lower = np.zeros(n_bins)
    for bt in stack_roles:
        upper = lower + f_corr[bt]
        ax.fill_between(centers, lower, upper,
                        color=ROLE_COLOR[bt], alpha=0.85,
                        edgecolor="white", linewidth=0.3,
                        zorder=3, label=bt.replace("_", "\u00A0"))
        lower = upper

    # Overlay: incorrect-run dwell in shared_trunk (discriminative axis).
    f_inc = frac_matrix(recs_wrong)
    ax.plot(centers, f_inc["shared_trunk"], "--", color="#AA0000",
            lw=0.9, zorder=5, label="incorrect trunk")

    n_correct = sum(1 for r, ok in run_correct.items() if ok)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.001)
    ax.set_xlabel(r"normalised position $\tau$", fontsize=5.8)
    ax.set_ylabel(f"correct-run dwell fraction\n(n={n_correct})", fontsize=5.5)
    ax.tick_params(labelsize=5.3)
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    ax.legend(fontsize=3.8, frameon=True, loc="center right",
              bbox_to_anchor=(1.005, 0.55), ncol=1,
              handletextpad=0.3, borderpad=0.22, labelspacing=0.15,
              edgecolor="#ddd", framealpha=0.92)


def draw_family_fingerprint_panel(ax, bundle, case):
    """b2 — per-family non-trivial block-type fingerprint.

    We drop ``intermediate`` from the stack (it's the dominant residual
    and carries no structural signal) and renormalise over the
    informative block types.  Family membership uses the authoritative
    ``__family_kernels.json`` when available, otherwise a Louvain
    reconstruction matching the canonical analysis.
    """
    payload = bundle["payload"]
    rtc = payload["role_threshold_cache"]
    blocks_info = block_info_by_id(payload)
    selected = rtc["selected_slices"]
    slice_runs = rtc["slice_runs"]
    node_bcc_map = rtc["node_bcc_map"]

    _, run_family = family_colors_noop_placeholder(bundle, case)

    # Use non-trivial block-type hierarchy assignment per slice.
    def best_bt_of(bids):
        best_bt = "intermediate"; best_pri = -1
        for bid in bids:
            bt = blocks_info.get(int(bid), {}).get("block_type", "intermediate")
            pri = {"shared_trunk": 5, "answer_basin": 4, "weak_basin": 3,
                   "decision_point": 2, "intermediate": 1}.get(bt, 0)
            if pri > best_pri:
                best_pri = pri; best_bt = bt
        return best_bt

    informative = ["shared_trunk", "answer_basin",
                   "weak_basin", "decision_point"]
    fam_counts: Dict[int, Dict[str, int]] = defaultdict(
        lambda: {bt: 0 for bt in informative})
    for li in range(len(selected)):
        rid = int(slice_runs[li])
        if rid not in run_family:
            continue
        fid = run_family[rid]
        bids = node_bcc_map.get(str(li), node_bcc_map.get(li, []))
        bt = best_bt_of(bids)
        if bt in fam_counts[fid]:
            fam_counts[fid][bt] += 1

    fids = sorted(fam_counts.keys())
    pretty_bt = {"shared_trunk": "trunk", "answer_basin": "basin",
                 "weak_basin": "weak.b.", "decision_point": "dec.pt"}
    y_positions = np.arange(len(fids))
    totals = np.array([sum(fam_counts[f].values()) for f in fids], dtype=float)
    totals[totals == 0] = 1.0

    left = np.zeros(len(fids))
    for bt in informative:
        frac = np.array([fam_counts[f][bt] for f in fids], dtype=float) / totals
        ax.barh(y_positions, frac, left=left, height=0.72,
                color=ROLE_COLOR[bt], edgecolor="white", lw=0.4,
                label=pretty_bt[bt])
        left = left + frac

    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"fam {f}\n(n={sum(1 for r,v in run_family.items() if v==f)})"
                        for f in fids], fontsize=4.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("non-trivial block-type visits (fraction)", fontsize=5.5)
    ax.tick_params(axis="x", labelsize=5.3)
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    ax.legend(fontsize=4.0, frameon=True, loc="lower right",
              bbox_to_anchor=(1.005, 0.02), ncol=1,
              handletextpad=0.3, borderpad=0.22, labelspacing=0.15,
              columnspacing=0.5, edgecolor="#ddd", framealpha=0.92)


def family_colors_noop_placeholder(bundle, case):
    """Return (None, run_family_dict) — split from family_colors to reuse
    run_family inside fingerprint without re-doing scatter coloring."""
    fk_path = (CASE_STUDY_DIR
               / f"{case['model']}__{case['dataset']}__{case['problem_id']}"
                 f"__family_kernels.json")
    run_family: Dict[int, int] = {}
    if fk_path.exists():
        fk = json.load(fk_path.open())
        for f in fk.get("families", []):
            for m in f.get("members", []):
                run_family[int(m)] = int(f["family_id"])
    else:
        run_family = _compute_families_from_payload_bundle(bundle)
    return None, run_family


def _compute_families_from_payload_bundle(bundle) -> Dict[int, int]:
    payload = bundle["payload"]
    prob = bundle["prob"]
    rtc = payload["role_threshold_cache"]
    blocks = payload["bcc_analysis"]["blocks"]
    trivial = {int(b["block_id"]) for b in blocks
               if b.get("is_trivial", False)}
    selected = rtc["selected_slices"]
    slice_runs = rtc["slice_runs"]
    node_bcc_map = rtc["node_bcc_map"]
    run_blocks: Dict[int, set] = defaultdict(set)
    for li in range(len(selected)):
        rid = int(slice_runs[li])
        bids = node_bcc_map.get(str(li), node_bcc_map.get(li, []))
        for bid in bids:
            bid_int = int(bid)
            if bid_int not in trivial:
                run_blocks[rid].add(bid_int)

    responses = prob["responses"]
    correct_runs = [i for i, r in enumerate(responses) if r.get("is_correct")]
    G = nx.Graph()
    for r in correct_runs:
        G.add_node(r)
    for i, a in enumerate(correct_runs):
        for b in correct_runs[i + 1:]:
            sa = run_blocks[a]; sb = run_blocks[b]
            if not sa or not sb:
                continue
            jac = len(sa & sb) / max(1, len(sa | sb))
            if jac >= 0.05:
                G.add_edge(a, b, weight=jac)
    try:
        comms = nx.community.louvain_communities(
            G, weight="weight", resolution=1.0, seed=42)
    except Exception:
        comms = [set(G.nodes())]
    run_family: Dict[int, int] = {}
    for fid, c in enumerate(sorted(comms, key=lambda s: -len(s))):
        if len(c) < 3:
            continue
        for r in c:
            run_family[int(r)] = fid
    return run_family


def draw_reward_vs_pos_panel(ax, bundle, case):
    """b3 — per-run diffused-reward-field value vs τ, correct vs incorrect."""
    payload = bundle["payload"]
    rtc = payload["role_threshold_cache"]
    selected = rtc["selected_slices"]
    slice_runs = rtc["slice_runs"]
    node_bcc_map = rtc["node_bcc_map"]

    prob = bundle["prob"]
    slice_info = np.asarray(prob["slice_info"])
    slice_pos_all = slice_info[:, 1].astype(int)
    responses = prob["responses"]
    run_correct = {i: bool(r.get("is_correct")) for i, r in enumerate(responses)}

    csv_path = REWARD_PER_BLOCK.get(case["model"])
    block_reward: Dict[int, float] = {}
    if csv_path and csv_path.exists():
        df = pd.read_csv(csv_path)
        sub = df[(df["dataset"] == case["dataset"])
                 & (df["problem_id"].astype(str) == str(case["problem_id"]))]
        for _, r in sub.iterrows():
            block_reward[int(r["block_id"])] = float(r["propagated_reward"])

    # Percentile-rank the block reward distribution so y-axis ∈ [0,1].
    if block_reward:
        vals = np.array(list(block_reward.values()))
        ranked = {bid: float(np.mean(vals <= v))
                  for bid, v in block_reward.items()}
    else:
        ranked = {}

    per_run = defaultdict(list)
    for li in range(len(selected)):
        rid = int(slice_runs[li])
        gs = int(selected[li])
        pos = int(slice_pos_all[gs])
        bids = node_bcc_map.get(str(li), node_bcc_map.get(li, []))
        # Pick highest-priority bid so we don't always read the
        # arbitrary first articulation bucket.
        best_bid = -1; best_pri = -1
        for bid in bids:
            bt = {int(b["block_id"]): b["block_type"]
                  for b in payload["bcc_analysis"]["blocks"]}.get(int(bid),
                                                                 "intermediate")
            pri = {"shared_trunk": 5, "answer_basin": 4, "weak_basin": 3,
                   "decision_point": 2, "intermediate": 1}.get(bt, 0)
            if pri > best_pri:
                best_pri = pri; best_bid = int(bid)
        r = ranked.get(best_bid)
        if r is None:
            continue
        per_run[rid].append((pos, r))

    # Aggregate into bins, running mean per correctness.
    n_bins = 12
    bin_c = [[] for _ in range(n_bins)]
    bin_i = [[] for _ in range(n_bins)]
    for rid, pts in per_run.items():
        if len(pts) < 2:
            continue
        pts.sort()
        ps = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        tau = ps / max(1.0, ps.max())
        col = C_CORRECT if run_correct.get(rid, False) else C_INCORRECT
        ax.plot(tau, ys, "-", color=col, lw=0.28, alpha=0.13, zorder=2)
        for t, y in zip(tau, ys):
            b = min(n_bins - 1, int(t * n_bins))
            if run_correct.get(rid, False):
                bin_c[b].append(y)
            else:
                bin_i[b].append(y)

    centers = np.linspace(0.5 / n_bins, 1.0 - 0.5 / n_bins, n_bins)
    # Use mean rather than median — percentile-rank values at mid-range
    # have lots of ties and look "sticky" under median.
    mean_c = [np.mean(v) if v else np.nan for v in bin_c]
    mean_i = [np.mean(v) if v else np.nan for v in bin_i]
    ax.plot(centers, mean_c, "-o", color=C_CORRECT, lw=1.0, ms=2.6,
            mec="white", mew=0.3, zorder=5, label="correct (mean)")
    ax.plot(centers, mean_i, "-o", color=C_INCORRECT, lw=1.0, ms=2.6,
            mec="white", mew=0.3, zorder=5, alpha=0.9,
            label="incorrect (mean)")

    ax.axhline(0.75, ls=":", lw=0.4, color="#888", zorder=1)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"normalised position $\tau$", fontsize=5.8)
    ax.set_ylabel("reward-field percentile", fontsize=5.5)
    ax.tick_params(labelsize=5.3)
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    ax.legend(fontsize=4.2, frameon=True, loc="lower right",
              handletextpad=0.3, borderpad=0.22, labelspacing=0.15,
              edgecolor="#ddd")


# --------------------------------------------------------------------
# Legend / annotations helpers
# --------------------------------------------------------------------
def add_role_legend(fig, ax):
    handles = [
        Line2D([], [], marker="o", linestyle="", color=ROLE_COLOR["shared_trunk"],
               markersize=3.5, label="shared_trunk"),
        Line2D([], [], marker="o", linestyle="", color=ROLE_COLOR["answer_basin"],
               markersize=3.5, label="answer_basin"),
        Line2D([], [], marker="o", linestyle="", color=ROLE_COLOR["decision_point"],
               markersize=3.5, label="decision_point"),
        Line2D([], [], marker="o", linestyle="", color=ROLE_COLOR["intermediate"],
               markersize=3.5, label="intermediate"),
    ]
    ax.legend(handles=handles, fontsize=3.8, loc="lower left",
              frameon=True, handletextpad=0.3, borderpad=0.18,
              labelspacing=0.15, edgecolor="#ddd")


# --------------------------------------------------------------------
# Main
# --------------------------------------------------------------------
def file_sha(p: Path) -> str:
    try:
        h = hashlib.sha1()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "n/a"


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "neurips_2026" / "figures"))
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)

    # Load all 3 cases
    bundles = {}
    graphs = {}
    print("[FIG1] loading cases …")
    for c in CASES:
        key = c["cid"]
        print(f"  → {key} ({c['model']} / {c['dataset']} / {c['problem_id']})")
        b = load_case_payload(c)
        bundles[key] = b
        g = build_graph_nodes_edges(b, c)
        graphs[key] = g
        print(f"    nodes={len(g['nodes'])}  edges={len(g['edges'])}")

    fig = plt.figure(figsize=(TEXT_WIDTH, 3.10))
    gs = fig.add_gridspec(
        2, 3, hspace=0.42, wspace=0.42,
        left=0.085, right=0.985, top=0.945, bottom=0.10,
        height_ratios=[1.15, 0.90],
    )

    # Row (a)
    for col, c in enumerate(CASES):
        ax = fig.add_subplot(gs[0, col])
        b = bundles[c["cid"]]; g = graphs[c["cid"]]
        if c["coloring"] == "role":
            colors = role_colors(g["nodes"], b["payload"])
            draw_graph_panel(ax, c, b, g, colors, "role")
            add_role_legend(fig, ax)
        elif c["coloring"] == "family":
            colors, _ = family_colors(g["nodes"], c)
            draw_graph_panel(ax, c, b, g, colors, "family")
        elif c["coloring"] == "reward":
            vals, vmin, vmax, is_core = reward_colors(g["nodes"], b["payload"], c)
            extra = {"vals": vals, "vmin": vmin, "vmax": vmax, "is_core": is_core}
            draw_graph_panel(ax, c, b, g, None, "reward", extra=extra)
        # corner label
        label_map = {"role": "(a1) role", "family": "(a2) family",
                     "reward": "(a3) reward"}
        ax.text(0.98, 0.02, label_map[c["coloring"]], transform=ax.transAxes,
                fontsize=4.8, style="italic", va="bottom", ha="right",
                color="#333")

    # Row (b)
    ax_b1 = fig.add_subplot(gs[1, 0])
    draw_trajectory_panel(ax_b1, bundles["C1"], CASES[0])
    ax_b1.text(0.02, 1.02, "(b1) trajectory", transform=ax_b1.transAxes,
               fontsize=5.2, style="italic", va="bottom", ha="left",
               color="#333")

    ax_b2 = fig.add_subplot(gs[1, 1])
    draw_family_fingerprint_panel(ax_b2, bundles["C2"], CASES[1])
    ax_b2.text(0.02, 1.02, "(b2) fingerprint", transform=ax_b2.transAxes,
               fontsize=5.2, style="italic", va="bottom", ha="left",
               color="#333")

    ax_b3 = fig.add_subplot(gs[1, 2])
    draw_reward_vs_pos_panel(ax_b3, bundles["C3"], CASES[2])
    ax_b3.text(0.02, 1.02, r"(b3) reward vs $\tau$", transform=ax_b3.transAxes,
               fontsize=5.2, style="italic", va="bottom", ha="left",
               color="#333")

    out_pdf = out / "fig_pipeline.pdf"
    out_png = out / "fig_pipeline.png"
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[FIG1] saved {out_pdf}")

    manifest = {
        "git_sha": git_sha(),
        "cases": [{k: c[k] for k in ("cid", "model", "dataset", "problem_id")}
                  for c in CASES],
        "graph_stats": {k: {"n_nodes": len(g["nodes"]),
                            "n_edges": len(g["edges"])}
                        for k, g in graphs.items()},
        "seeds": {"spring_layout": 42, "trajectory_jitter": 7,
                  "louvain": 42},
    }
    (out / "manifest_fig1.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
