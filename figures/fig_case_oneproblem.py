#!/usr/bin/env python3
r"""Three independent single-panel figures, ALL on the same problem.

Replaces the previous 3-different-problem fig 2 layout
(fig_case_a/b/c each used a different problem) with three lenses on a
single shared problem (default: BRUMO25-10 / Qwen3-4B-Instruct).
Node positions are identical across panels, so reviewers see "same
SliceGraph object, three readings".

Outputs (sized to ``\linewidth/3``):
    fig_case_a_role.pdf / .png    -- coloured by BCC role
    fig_case_b_family.pdf / .png  -- coloured by correct-only Louvain family
    fig_case_c_reward.pdf / .png  -- coloured by propagated reward field
                                    with star at high-value-core centroids

This script intentionally overwrites the existing fig_case_*.pdf in
``neurips_2026/figures`` so no LaTeX path edits are required.
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "paper_figures"))

from paper_style import apply_style, TEXT_WIDTH, STAR_GOLD  # noqa: E402
from fig1_hero_slicegraph import (  # noqa: E402
    ROLE_COLOR, FAMILY_PALETTE,
    load_case_payload, build_graph_nodes_edges,
    family_colors,
)

apply_style()


CACHE_LISTS = {
    "deepseek_r1_8b": "cache_list_deepseek_r1_0528_qwen3_8b.txt",
    "qwen3_4b_think": "cache_list_qwen3_4b_thinking.txt",
    "qwen3_4b_inst":  "cache_list_qwen3_4b_instruct.txt",
}


PANEL_W = TEXT_WIDTH / 3.0
PANEL_H = 2.0


# =====================================================================
# Helpers
# =====================================================================
def _filter_nontrivial(graph, vis_payload):
    """Filter graph nodes to only those in non-trivial BCC blocks,
    using the vis_payload's own BCC analysis (not the full payload)."""
    trivial_bids = {int(b["block_id"])
                    for b in vis_payload["bcc_analysis"]["blocks"]
                    if b.get("is_trivial", False)}
    keep = {n["local_idx"] for n in graph["nodes"]
            if n["bcc_block_id"] not in trivial_bids
            and n["bcc_block_id"] >= 0}
    if len(keep) < 30:
        keep = {n["local_idx"] for n in graph["nodes"]}
    nodes = [n for n in graph["nodes"] if n["local_idx"] in keep]
    edges = [(u, v, w) for (u, v, w) in graph["edges"]
             if u in keep and v in keep]
    return nodes, edges, keep


def _role_colors_vis(nodes, vis_payload):
    """Colour nodes by BCC role using the vis_payload's block metadata."""
    binfo = {int(b["block_id"]): b
             for b in vis_payload["bcc_analysis"]["blocks"]}
    out = []
    for n in nodes:
        bid = n["bcc_block_id"]
        bt = binfo.get(bid, {}).get("block_type", "intermediate")
        out.append(ROLE_COLOR.get(bt, ROLE_COLOR["intermediate"]))
    return out


def _reward_colors_vis(nodes, prob, vis_payload):
    """Compute reward field directly on the vis_payload's BCC structure.

    Uses the same algorithm as analyze_reward_field_regions: seed from
    per-block correctness deviation, diffuse on the block adjacency graph,
    then threshold for high-value cores.
    """
    from scripts.analyze_reward_field_regions import (
        nontrivial_block_info,
        reconstruct_run_sequences,
        build_visit_sets,
        build_block_graph,
        build_transition_matrix,
        compute_seed_vector,
        diffuse_reward_field,
        make_core_mask,
    )

    block_meta = nontrivial_block_info(vis_payload)
    if not block_meta:
        vals = [0.0] * len(nodes)
        return vals, -1.0, 1.0, {}

    run_sequences = reconstruct_run_sequences(prob, vis_payload)
    _, block_run_sets = build_visit_sets(run_sequences)

    # Run correctness from vis_payload
    topo = vis_payload.get("topological_cot", {})
    run_correctness = {}
    for traj in topo.get("trajectories", []):
        rid = traj.get("run_id")
        if rid is not None:
            run_correctness[int(rid)] = bool(traj.get("is_correct", False))
    # Fallback to prob responses if vis_payload lacks topological_cot
    if not run_correctness:
        for i, r in enumerate(prob.get("responses", [])):
            run_correctness[i] = bool(r.get("is_correct", False))

    block_nodes = sorted(block_meta.keys())
    adj = build_block_graph(vis_payload, run_sequences)
    T, node_to_idx = build_transition_matrix(block_nodes, adj)

    seed = compute_seed_vector(
        run_id=None,
        nodes=block_nodes,
        block_run_sets=block_run_sets,
        run_correctness=run_correctness,
        min_run_support=3,
        support_shrink_exp=0.5,
    )
    field = diffuse_reward_field(seed, T, alpha=0.65, n_steps=24)
    core_mask = make_core_mask(field, positive_quantile=0.75)

    # Map block-level field values back to graph nodes
    bid_to_val = {bid: float(field[node_to_idx[bid]])
                  for bid in block_nodes if bid in node_to_idx}
    is_core = {bid: bool(core_mask[node_to_idx[bid]])
               for bid in block_nodes if bid in node_to_idx}

    vals = []
    for n in nodes:
        vals.append(bid_to_val.get(n["bcc_block_id"], 0.0))

    if vals:
        vmax = max(abs(np.percentile(vals, 98)),
                   abs(np.percentile(vals, 2)), 1e-3)
        vmin = -vmax
    else:
        vmin, vmax = -1.0, 1.0

    return vals, vmin, vmax, is_core


def _draw_edges(ax, edges, pos):
    segs = [[pos[u], pos[v]] for (u, v, _) in edges if u in pos and v in pos]
    if segs:
        lc = LineCollection(segs, linewidths=0.30, colors="#c8c8c8",
                            alpha=0.40, zorder=1)
        ax.add_collection(lc)


def _equal_box(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor("#FAFAFA")


def _scatter_lens(ax, nodes, pos, color_by_local, *,
                  cmap=None, vmin=None, vmax=None,
                  s_correct=20, s_wrong=12):
    xs_c, ys_c, cc = [], [], []
    xs_i, ys_i, ci = [], [], []
    for n in nodes:
        x, y = pos[n["local_idx"]]
        col = color_by_local[n["local_idx"]]
        if n["is_correct"]:
            xs_c.append(x); ys_c.append(y); cc.append(col)
        else:
            xs_i.append(x); ys_i.append(y); ci.append(col)
    if cmap is None:
        ax.scatter(xs_c, ys_c, c=cc, s=s_correct, marker="o",
                   edgecolors="white", linewidths=0.45, alpha=0.95, zorder=3)
        ax.scatter(xs_i, ys_i, c=ci, s=s_wrong, marker="x",
                   linewidths=0.6, alpha=0.55, zorder=2)
        return None
    sc = ax.scatter(xs_c, ys_c, c=cc, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=s_correct, marker="o", edgecolors="white",
                    linewidths=0.4, alpha=0.95, zorder=3)
    ax.scatter(xs_i, ys_i, c=ci, cmap=cmap, vmin=vmin, vmax=vmax,
               s=s_wrong, marker="x", linewidths=0.6, alpha=0.65, zorder=3)
    return sc


def _save(out: Path, name: str, fig):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=400)
    plt.close(fig)


# =====================================================================
# Per-panel renderers
# =====================================================================
def render_role(out, nodes, edges, pos, role_by_local, problem_label):
    fig = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.92, bottom=0.18)
    _draw_edges(ax, edges, pos)
    _scatter_lens(ax, nodes, pos, role_by_local)
    _equal_box(ax)
    ax.set_title(f"{problem_label} — BCC role", fontsize=6.4, pad=3, loc="left")
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=4.5,
               color=ROLE_COLOR[k], label=lab)
        for k, lab in [
            ("shared_trunk", "trunk"),
            ("answer_basin", "basin"),
            ("decision_point", "decision"),
            ("weak_basin", "weak"),
            ("intermediate", "other"),
        ]
    ]
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=5,
              fontsize=4.4, frameon=False,
              handletextpad=0.22, columnspacing=0.55)
    _save(out, "fig_case_a_role", fig)


def render_family(out, nodes, edges, pos, fam_by_local, n_fam,
                  problem_label):
    fig = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.92, bottom=0.18)
    _draw_edges(ax, edges, pos)
    _scatter_lens(ax, nodes, pos, fam_by_local)
    _equal_box(ax)
    ax.set_title(f"{problem_label} — process family ($k{{=}}{n_fam}$)",
                 fontsize=6.4, pad=3, loc="left")
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=4.5,
               color=FAMILY_PALETTE[i],
               label=f"family {i + 1}")
        for i in range(min(n_fam, 4))
    ]
    handles.append(
        Line2D([], [], marker="x", linestyle="", markersize=4.5,
               color="#C8C8C8", label="incorrect"))
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.02),
              ncol=min(len(handles), 5),
              fontsize=4.6, frameon=False,
              handletextpad=0.25, columnspacing=0.7)
    _save(out, "fig_case_b_family", fig)


def render_reward(out, nodes, edges, pos, rwd_by_local, vmin, vmax,
                  is_core, problem_label):
    fig = plt.figure(figsize=(PANEL_W, PANEL_H))
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.04, right=0.86, top=0.92, bottom=0.18)
    _draw_edges(ax, edges, pos)
    sc = _scatter_lens(ax, nodes, pos, rwd_by_local,
                       cmap=plt.cm.RdBu_r, vmin=vmin, vmax=vmax)
    core_bids = [bid for bid, flag in is_core.items() if flag]
    for cb in core_bids:
        xs_b = [pos[n["local_idx"]][0] for n in nodes
                if n["bcc_block_id"] == cb]
        ys_b = [pos[n["local_idx"]][1] for n in nodes
                if n["bcc_block_id"] == cb]
        if xs_b:
            ax.scatter([np.mean(xs_b)], [np.mean(ys_b)],
                       marker="*", s=42, c=STAR_GOLD,
                       edgecolors="#6D4C00", linewidths=0.45, zorder=6)
    _equal_box(ax)
    ax.set_title(f"{problem_label} — reward field", fontsize=6.4,
                 pad=3, loc="left")
    handles = [
        Line2D([], [], marker="*", linestyle="", markersize=6,
               markerfacecolor=STAR_GOLD,
               markeredgecolor="#6D4C00",
               label=f"high-value core ({len(core_bids)})"),
        Line2D([], [], marker="x", linestyle="", markersize=4.5,
               color="#888", label="incorrect run"),
    ]
    ax.legend(handles=handles, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=2,
              fontsize=4.6, frameon=False,
              handletextpad=0.25, columnspacing=0.9)
    bbox = ax.get_position()
    cax = fig.add_axes([bbox.x1 + 0.005, bbox.y0 + 0.10,
                        0.012, bbox.height * 0.46])
    cb = fig.colorbar(sc, cax=cax)
    cb.outline.set_linewidth(0.3)
    cb.ax.tick_params(labelsize=4.4, length=1.6, width=0.3, pad=1.5)
    cb.set_label("reward", fontsize=4.6, labelpad=2)
    _save(out, "fig_case_c_reward", fig)
    return len(core_bids)


# =====================================================================
# Main
# =====================================================================
def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT
        ).decode().strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3_4b_inst")
    ap.add_argument("--dataset", default="brumo25")
    ap.add_argument("--problem", default="brumo25-10")
    ap.add_argument("--label", default="BRUMO25-10",
                    help="Short label used in panel titles")
    ap.add_argument("--max-vis-nodes", type=int, default=800,
                    help="Max nodes for vis payload (default 800)")
    ap.add_argument("--outdir",
                    default=str(ROOT / "neurips_2026" / "figures"))
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    case = {
        "cid": "FIG_CASE_OP",
        "model": args.model,
        "dataset": args.dataset,
        "problem_id": args.problem,
        "cache_list": CACHE_LISTS[args.model],
        "coloring": "role",
    }
    print(f"[fig_case] loading {args.model}/{args.dataset}/{args.problem}"
          f" (max_vis_nodes={args.max_vis_nodes})")
    bundle = load_case_payload(case, max_vis_nodes=args.max_vis_nodes)
    graph = build_graph_nodes_edges(bundle, case)
    vis_payload = bundle["vis_payload"]
    prob = bundle["prob"]
    nodes, edges, _keep = _filter_nontrivial(graph, vis_payload)
    pos = graph["positions"]
    print(f"[fig_case] graph: {len(graph['nodes'])} nodes, "
          f"{len(graph['edges'])} edges, {len(nodes)} non-trivial")

    # All colorings use the vis_payload consistently.
    role_arr = _role_colors_vis(graph["nodes"], vis_payload)
    fam_arr, run_family = family_colors(graph["nodes"], case)
    rwd_vals, vmin, vmax, is_core = _reward_colors_vis(
        graph["nodes"], prob, vis_payload)

    role_by_local = {n["local_idx"]: c
                     for n, c in zip(graph["nodes"], role_arr)}
    fam_by_local = {n["local_idx"]: c
                    for n, c in zip(graph["nodes"], fam_arr)}
    rwd_by_local = {n["local_idx"]: v
                    for n, v in zip(graph["nodes"], rwd_vals)}
    n_fam = len(set(run_family.values())) if run_family else 0

    # Render the three independent files (filenames overwrite the
    # existing fig_case_*.pdf so 04_experiments.tex paths still work).
    render_role(out, nodes, edges, pos, role_by_local, args.label)
    render_family(out, nodes, edges, pos, fam_by_local, n_fam, args.label)
    n_core = render_reward(out, nodes, edges, pos, rwd_by_local,
                           vmin, vmax, is_core, args.label)

    n_runs = len(prob.get("responses", []))
    manifest = {
        "git_sha": git_sha(),
        "case": {
            "model": args.model,
            "dataset": args.dataset,
            "problem_id": args.problem,
            "label": args.label,
        },
        "graph_stats": {
            "n_runs": n_runs,
            "max_vis_nodes": args.max_vis_nodes,
            "n_total_nodes": len(graph["nodes"]),
            "n_kept_nodes": len(nodes),
            "n_edges": len(edges),
            "n_correct_only_families": n_fam,
            "n_high_value_cores": n_core,
        },
        "design_note": ("All three lenses on a single shared problem; "
                        "node positions identical across panels.  "
                        "Role and reward computed from vis_payload directly."),
        "outputs": ["fig_case_a_role", "fig_case_b_family",
                    "fig_case_c_reward"],
    }
    (out / "manifest_fig_case_oneproblem.json").write_text(
        json.dumps(manifest, indent=2))
    print(f"[fig_case] saved 3 panels to {out}")
    print(f"[fig_case] stats: {len(nodes)} nodes, {n_fam} families, "
          f"{n_core} high-value cores")


if __name__ == "__main__":
    main()
