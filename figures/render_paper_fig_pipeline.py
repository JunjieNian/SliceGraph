#!/usr/bin/env python3
"""Render `fig:pipeline` for the NeurIPS paper.

Two panels:
  Left:  Annotated schematic showing the pipeline stages
         (N runs → sparse slices → mutual-kNN graph → BCC decomposition
          → block roles → process families).
  Right: A representative problem's actual slice graph colored by
         block_type, with block boundaries visible.

Usage:
    python3 scripts/render_paper_fig_pipeline.py
    python3 scripts/render_paper_fig_pipeline.py --hero-case qwen3_4b_think/hmmt25/hmmt25-15

Outputs:
    results/paper_figures/<date>/fig_pipeline.pdf
    results/paper_figures/<date>/fig_pipeline.png
    results/paper_figures/<date>/fig_pipeline_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TIMESTAMP = time.strftime("%Y%m%d")

from alignment_lite import load_problems
from batch_export_analysis import dataset_name, parse_cache_list
from knn_viz_server.backend.graph_payloads import build_full_sequence_payload
from scripts.analyze_process_families import (
    CACHE_LISTS, SEP_UP,
    extract_run_block_sets,
    build_covisitation_graph,
    detect_families,
)
from scripts.analyze_reward_field_regions import (
    build_run_correctness,
)

DEFAULT_HERO_CASE = "qwen3_4b_think/hmmt25/hmmt25-15"

BLOCK_TYPE_COLORS = {
    "shared_trunk": "#999999",
    "answer_basin": "#e45756",
    "decision_point": "#f58518",
    "weak_basin": "#72b7b2",
    "intermediate": "#4c78a8",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _git_sha() -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        return res.stdout.strip()
    except Exception:
        return None


def _file_sha(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_hero_payload(case: str) -> Tuple[dict, dict, str, str, str]:
    """Load the hero case payload."""
    model, ds_target, pid_target = case.split("/")
    if model not in CACHE_LISTS:
        raise ValueError(f"Unknown model: {model}. Known: {list(CACHE_LISTS)}")
    cache_list_path = ROOT / CACHE_LISTS[model]
    cache_paths = parse_cache_list(str(cache_list_path))
    for cache_path in cache_paths:
        ds = dataset_name(cache_path)
        if ds != ds_target:
            continue
        problems = load_problems(cache_path, sep_up=SEP_UP)
        for prob in problems:
            if str(prob["problem_id"]) == pid_target:
                payload = build_full_sequence_payload(
                    prob, neighbor_k=6, mutual_knn=True,
                    dist_scale=0.35, max_nodes=2600,
                )
                return prob, payload, model, ds, pid_target
    raise FileNotFoundError(f"Hero case not found: {case}")


# ---------------------------------------------------------------------------
# Left panel: pipeline schematic
# ---------------------------------------------------------------------------
def _draw_pipeline_schematic(ax: plt.Axes) -> None:
    """Draw annotated boxes + arrows for the pipeline stages."""
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 7.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Pipeline stages (name, subtitle, y-position, color)
    stages = [
        ("N CoT Runs", "64 responses per problem", 6.5, "#e8e8e8"),
        ("Sparse Slices", "neuron activation overlaps", 5.3, "#d4e6f1"),
        ("Mutual-kNN Graph", "Jaccard top-k=6, mutual rule", 4.1, "#d5f5e3"),
        ("BCC Decomposition", "biconnected components", 2.9, "#fdebd0"),
        ("Block Roles", "answer_basin · decision_point\nshared_trunk · weak_basin", 1.5, "#fadbd8"),
        ("Process Families", "Louvain on run co-visitation", 0.0, "#e8daef"),
    ]

    box_w, box_h = 6.0, 0.75
    x_center = 5.0

    for i, (name, subtitle, y, color) in enumerate(stages):
        # draw box
        rect = FancyBboxPatch(
            (x_center - box_w / 2, y - box_h / 2),
            box_w, box_h,
            boxstyle="round,pad=0.08",
            facecolor=color, edgecolor="#333333", linewidth=0.8,
        )
        ax.add_patch(rect)
        ax.text(x_center, y + 0.08, name, ha="center", va="center",
                fontsize=9, fontweight="bold", color="#222222")
        ax.text(x_center, y - 0.25, subtitle, ha="center", va="center",
                fontsize=6.5, color="#555555", style="italic")

        # draw arrow to next stage
        if i < len(stages) - 1:
            next_y = stages[i + 1][2]
            ax.annotate(
                "", xy=(x_center, next_y + box_h / 2 + 0.03),
                xytext=(x_center, y - box_h / 2 - 0.03),
                arrowprops=dict(
                    arrowstyle="-|>", color="#333333",
                    lw=1.2, connectionstyle="arc3,rad=0",
                ),
            )

    # decorative: add stage numbers
    for i, (_, _, y, _) in enumerate(stages):
        ax.text(x_center - box_w / 2 - 0.3, y, f"{i + 1}",
                ha="center", va="center", fontsize=8,
                fontweight="bold", color="#888888",
                bbox=dict(boxstyle="circle", facecolor="white",
                          edgecolor="#aaaaaa", linewidth=0.5, pad=0.15))

    ax.set_title("Pipeline Stages", fontsize=10, pad=10)


# ---------------------------------------------------------------------------
# Right panel: real slice graph
# ---------------------------------------------------------------------------
def _draw_slice_graph(
    ax: plt.Axes,
    prob: dict,
    payload: dict,
    model: str,
    ds: str,
    pid: str,
) -> Dict[str, int]:
    """Draw the slice graph with nodes colored by block_type.

    Reconstructs mutual-kNN edges from prob['knn_indices'] + selected
    subset, matching build_full_sequence_payload logic.
    """
    rtc = payload.get("role_threshold_cache", {})
    selected = list(rtc.get("selected_slices", []))
    node_bcc_map = rtc.get("node_bcc_map", {})

    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    block_type_map = {b["block_id"]: b.get("block_type", "intermediate") for b in blocks}
    trivial_ids = {b["block_id"] for b in blocks if b.get("is_trivial", False)}

    # Reconstruct mutual-kNN edges from knn_indices
    knn_indices = np.asarray(prob["knn_indices"])
    k = min(6, knn_indices.shape[1])
    n_slices = knn_indices.shape[0]
    local_set = set(int(s) for s in selected)
    local_index = {int(s): i for i, s in enumerate(selected)}
    n_local = len(selected)

    # Build forward neighbor sets
    fwd = [set() for _ in range(n_slices)]
    for i in range(n_slices):
        for j in knn_indices[i, :k]:
            jj = int(j)
            if 0 <= jj < n_slices and jj != i:
                fwd[i].add(jj)

    edge_set = set()
    for i in selected:
        ii = int(i)
        for jj in fwd[ii]:
            if jj not in local_set:
                continue
            if ii not in fwd[jj]:
                continue  # mutual rule
            edge_set.add(tuple(sorted((local_index[ii], local_index[jj]))))

    G = nx.Graph()
    G.add_nodes_from(range(n_local))
    G.add_edges_from(edge_set)

    # Assign color by block_type (primary non-trivial block)
    node_colors = []
    for i in range(len(selected)):
        bids = node_bcc_map.get(str(i), node_bcc_map.get(i, []))
        non_trivial_bids = [int(b) for b in bids if int(b) not in trivial_ids]
        if non_trivial_bids:
            btype = block_type_map.get(non_trivial_bids[0], "intermediate")
        else:
            btype = "intermediate"
        node_colors.append(BLOCK_TYPE_COLORS.get(btype, "#4c78a8"))

    # Layout
    n_nodes = G.number_of_nodes()
    if n_nodes > 500:
        # subsample for readability
        keep = sorted(G.nodes())[:500]
        G = G.subgraph(keep).copy()
        node_colors = [node_colors[i] for i in keep]

    pos = nx.spring_layout(G, seed=42, k=1.5 / math.sqrt(max(1, G.number_of_nodes())),
                           iterations=30)

    # Draw edges (very thin, transparent)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.08, width=0.3, edge_color="#888888")
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=8, alpha=0.75, linewidths=0.1,
                           edgecolors="black")

    ax.set_title(f"Slice Graph: {model} / {ds} / {pid}\n({G.number_of_nodes()} nodes, "
                 f"{G.number_of_edges()} edges, {len(blocks)} BCCs)", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#aaaaaa")
        spine.set_linewidth(0.5)

    return {"n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(), "n_bccs": len(blocks)}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def render(hero_case: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] loading hero case {hero_case} ...")
    prob, payload, model, ds, pid = _load_hero_payload(hero_case)

    fig = plt.figure(figsize=(12.5, 7.5))
    gs = fig.add_gridspec(1, 2, wspace=0.05, width_ratios=[0.45, 0.55])
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])

    _draw_pipeline_schematic(ax_left)
    graph_stats = _draw_slice_graph(ax_right, prob, payload, model, ds, pid)

    # Legend for block types
    legend_patches = [mpatches.Patch(color=c, label=bt) for bt, c in BLOCK_TYPE_COLORS.items()]
    fig.legend(handles=legend_patches, loc="lower center", ncol=5, fontsize=8,
               framealpha=0.9, edgecolor="#cccccc")

    fig.suptitle(
        "SliceGraph construction pipeline and resulting measurement object",
        fontsize=10, y=0.98,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])

    pdf_path = out_dir / "fig_pipeline.pdf"
    png_path = out_dir / "fig_pipeline.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "pdf": str(pdf_path),
        "png": str(png_path),
        "verification": {
            "hero_case": hero_case,
            **graph_stats,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hero-case", default=DEFAULT_HERO_CASE,
        help="model/dataset/problem_id for the slice graph",
    )
    parser.add_argument(
        "--out-dir", default=f"results/paper_figures/{TIMESTAMP}",
        help="Output directory (relative to repo root)",
    )
    args = parser.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    result = render(args.hero_case, out_dir)

    manifest = {
        "script": os.path.relpath(__file__, ROOT),
        "timestamp": TIMESTAMP,
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "networkx": nx.__version__,
        **result,
    }
    manifest_path = out_dir / "fig_pipeline_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"[done] wrote {result['pdf']}")
    print(f"[done] wrote {result['png']}")
    print(f"[done] wrote {manifest_path}")
    print("\nverification:")
    for k, v in result["verification"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
