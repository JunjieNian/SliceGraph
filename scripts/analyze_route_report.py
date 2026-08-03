# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Route report: per-family medoid + coverage_loss for one (model, problem).

This is the worked example backing Appendix `app:route-report` in the
NeurIPS 2026 paper.  It compresses one problem-model cell into a small
route set: for each correct-only process family we report

  * the medoid run (under the same rare-block weighted Jaccard used by
    family construction),
  * the dominant high-value-core component (highest family visit mass),
  * marginal block coverage and coverage_loss when that family is
    removed.

The script reuses canonical helpers from
`scripts.analyze_process_families` and `scripts.analyze_reward_field_regions`
to ensure full consistency with the §4.3 / §4.4 pipeline.

Usage:
    python scripts/analyze_route_report.py \\
        --model qwen3_4b_think --dataset hmmt25 --problem-id hmmt25-15
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure
from scripts.analyze_process_families import (
    SEP_UP,
    extract_run_block_sets,
    build_covisitation_graph,
    detect_families,
)
# CACHE_LISTS: configure with paths to your own model cache lists
from scripts.analyze_reward_field_regions import (
    nontrivial_block_info,
    reconstruct_run_sequences,
    build_run_correctness,
    build_visit_sets,
    build_block_graph,
    build_transition_matrix,
    compute_seed_vector,
    diffuse_reward_field,
    make_core_mask,
)
from scripts.analyze_multi_modal_reward import (
    connected_components_of_mask,
    family_block_visits,
)


# Canonical hyperparameters (per MEMORY.md).
NEIGHBOR_K = 6
DIST_SCALE = 0.35
MAX_NODES = 2600
MIN_RUN_SUPPORT = 3
PROPAGATION_ALPHA = 0.65
PROPAGATION_STEPS = 24
SUPPORT_SHRINK_EXP = 0.5
CORE_POS_Q = 0.75
JACCARD_THRESHOLD = 0.05
LOUVAIN_RESOLUTION = 1.0
LOUVAIN_SEED = 42


# ---------------------------------------------------------------------------
# Provenance helpers (pattern from analyze_reward_field_regions)
# ---------------------------------------------------------------------------
def _git_sha() -> Optional[str]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
        return sha or None
    except Exception:
        return None


def _file_sha(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Rare-block weighted Jaccard distance
# ---------------------------------------------------------------------------
def _block_weights(block_info: List[dict]) -> Dict[int, float]:
    """Same rarity weighting used by build_covisitation_graph."""
    w: Dict[int, float] = {}
    for b in block_info:
        cov = b.get("response_coverage", 1.0)
        w[b["block_id"]] = 1.0 / max(cov, 0.01)
    return w


def weighted_jaccard_distance(
    a: Set[int], b: Set[int], block_weight: Dict[int, float],
) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    inter = a & b
    w_inter = sum(block_weight.get(bid, 1.0) for bid in inter)
    w_union = sum(block_weight.get(bid, 1.0) for bid in union)
    sim = (w_inter / w_union) if w_union > 0 else 0.0
    return 1.0 - sim


def find_medoid(
    members: Sequence[int],
    run_block_sets: Dict[int, Set[int]],
    block_weight: Dict[int, float],
) -> Tuple[Optional[int], float]:
    """Return (medoid_run_id, mean_pairwise_distance).  Tie break: lowest
    run id (deterministic)."""
    members_sorted = sorted(int(r) for r in members)
    if not members_sorted:
        return None, float("nan")
    if len(members_sorted) == 1:
        return members_sorted[0], 0.0
    best_rid: Optional[int] = None
    best_total = float("inf")
    for ri in members_sorted:
        si = run_block_sets.get(ri, set())
        total = 0.0
        for rj in members_sorted:
            if rj == ri:
                continue
            sj = run_block_sets.get(rj, set())
            total += weighted_jaccard_distance(si, sj, block_weight)
        if total < best_total - 1e-12:
            best_total = total
            best_rid = ri
    mean_d = best_total / max(1, len(members_sorted) - 1)
    return best_rid, float(mean_d)


# ---------------------------------------------------------------------------
# Load one specific problem
# ---------------------------------------------------------------------------
def load_one_problem(
    model: str, dataset: str, problem_id: str, *, sep_up: int,
) -> Tuple[dict, dict, str]:
    cache_list_path = ROOT / CACHE_LISTS[model]
    cache_paths = parse_cache_list(str(cache_list_path))
    target_cache: Optional[str] = None
    for cp in cache_paths:
        if dataset_name(cp) == dataset:
            target_cache = cp
            break
    if target_cache is None:
        raise RuntimeError(f"no cache found for model={model} dataset={dataset}")

    problems = load_problems(target_cache, sep_up=sep_up, max_problems=None)
    chosen: Optional[dict] = None
    for prob in problems:
        if str(prob.get("problem_id")) == str(problem_id):
            chosen = prob
            break
    if chosen is None:
        raise RuntimeError(
            f"problem_id={problem_id!r} not found in cache {target_cache}"
        )
    payload = build_full_sequence_payload(
        chosen,
        neighbor_k=NEIGHBOR_K,
        mutual_knn=True,
        dist_scale=DIST_SCALE,
        max_nodes=MAX_NODES,
    )
    return chosen, payload, target_cache


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def build_route_report(
    *, model: str, dataset: str, problem_id: str, sep_up: int = SEP_UP,
) -> Dict[str, Any]:
    prob, payload, cache_path = load_one_problem(
        model, dataset, problem_id, sep_up=sep_up,
    )

    # Family side (covisitation + Louvain).
    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    block_info_full = [b for b in blocks if not b.get("is_trivial", False)]
    block_weight = _block_weights(block_info_full)

    run_block_sets_family = extract_run_block_sets(payload)
    run_correctness = build_run_correctness(payload)
    G = build_covisitation_graph(
        run_block_sets_family, block_info_full,
        jaccard_threshold=JACCARD_THRESHOLD,
    )
    fam_result = detect_families(
        G, run_correctness,
        resolution=LOUVAIN_RESOLUTION,
        seed=LOUVAIN_SEED,
        algo="louvain",
    )
    correct_families = fam_result["correct_only_families"]
    if not correct_families:
        raise RuntimeError(
            f"no correct-only families for {model}/{dataset}/{problem_id}"
        )

    # Reward-field side.
    run_sequences = reconstruct_run_sequences(prob, payload)
    block_meta = nontrivial_block_info(payload)
    nodes: List[int] = sorted(block_meta.keys())
    if not nodes:
        raise RuntimeError("no non-trivial blocks for this cell")

    run_block_sets_reward, block_run_sets = build_visit_sets(run_sequences)
    adjacency = build_block_graph(payload, run_sequences)
    transition_matrix, _ = build_transition_matrix(nodes, adjacency)

    seed_global = compute_seed_vector(
        run_id=None,
        nodes=nodes,
        block_run_sets=block_run_sets,
        run_correctness=run_correctness,
        min_run_support=MIN_RUN_SUPPORT,
        support_shrink_exp=SUPPORT_SHRINK_EXP,
    )
    field_global = diffuse_reward_field(
        seed_global, transition_matrix,
        alpha=PROPAGATION_ALPHA, n_steps=PROPAGATION_STEPS,
    )
    core_mask = make_core_mask(field_global, CORE_POS_Q)
    components = connected_components_of_mask(nodes, core_mask, adjacency)

    # Per-family rows.
    fam_unions: List[Set[int]] = []
    for fam in correct_families:
        fam_unions.append(
            family_block_visits(fam["members"], run_block_sets_family)
        )
    total_union: Set[int] = set()
    for u in fam_unions:
        total_union |= u
    total_union_size = max(1, len(total_union))

    rows: List[dict] = []
    for fam, fam_visit in zip(correct_families, fam_unions):
        medoid_rid, medoid_mean_d = find_medoid(
            fam["members"], run_block_sets_family, block_weight,
        )
        # Dominant core component: highest family visit mass.
        dominant_core_id: Optional[int] = None
        dominant_overlap: int = 0
        for ki, comp in enumerate(components):
            comp_set = set(comp)
            overlap = len(fam_visit & comp_set)
            if overlap > dominant_overlap:
                dominant_overlap = overlap
                dominant_core_id = ki
        # Coverage and coverage loss.
        block_coverage = len(fam_visit) / total_union_size
        # Marginal coverage: blocks visited only by this family.
        others = set()
        for j, u in enumerate(fam_unions):
            if u is fam_visit:
                continue
            others |= u
        marginal = len(fam_visit - others) / total_union_size
        # Coverage loss if removed: |union of others| drops by exactly `marginal`.
        coverage_loss_if_removed = marginal
        rows.append({
            "model": model,
            "dataset": dataset,
            "problem_id": problem_id,
            "family_id": int(fam["family_id"]),
            "family_size": int(len(fam["members"])),
            "members": ",".join(str(m) for m in sorted(fam["members"])),
            "medoid_run_id": int(medoid_rid) if medoid_rid is not None else -1,
            "medoid_mean_pairwise_dist": float(medoid_mean_d),
            "dominant_core_id": (
                int(dominant_core_id) if dominant_core_id is not None else -1
            ),
            "dominant_core_overlap_blocks": int(dominant_overlap),
            "block_coverage": float(block_coverage),
            "marginal_coverage": float(marginal),
            "coverage_loss_if_removed": float(coverage_loss_if_removed),
            "n_blocks_visited": int(len(fam_visit)),
        })

    # Full family × core overlap (long-form rows).
    overlap_rows: List[dict] = []
    for fam, fam_visit in zip(correct_families, fam_unions):
        for ki, comp in enumerate(components):
            comp_set = set(comp)
            ov = len(fam_visit & comp_set)
            overlap_rows.append({
                "model": model,
                "dataset": dataset,
                "problem_id": problem_id,
                "family_id": int(fam["family_id"]),
                "family_size": int(len(fam["members"])),
                "core_id": int(ki),
                "core_size": int(len(comp)),
                "overlap_blocks": int(ov),
            })

    # Family x family rare-block weighted Jaccard distance between union
    # block sets.  Diagonal is 0 by construction; off-diagonal values
    # quantify how disjoint two routes are in the graph metric Louvain
    # actually clusters on.
    family_distance_rows: List[dict] = []
    for fa, va in zip(correct_families, fam_unions):
        for fb, vb in zip(correct_families, fam_unions):
            d = weighted_jaccard_distance(va, vb, block_weight)
            inter = len(va & vb)
            union = len(va | vb)
            jaccard_unweighted = (inter / union) if union > 0 else 0.0
            family_distance_rows.append({
                "model": model,
                "dataset": dataset,
                "problem_id": problem_id,
                "family_id_a": int(fa["family_id"]),
                "family_id_b": int(fb["family_id"]),
                "family_size_a": int(len(fa["members"])),
                "family_size_b": int(len(fb["members"])),
                "distance": float(d),
                "jaccard_unweighted": float(jaccard_unweighted),
                "shared_blocks": int(inter),
                "union_blocks": int(union),
                "blocks_a": int(len(va)),
                "blocks_b": int(len(vb)),
            })

    # Auxiliary outputs that the figure also needs.
    aux = {
        "n_correct_only_families": len(correct_families),
        "n_core_components": len(components),
        "core_component_sizes": [len(c) for c in components],
        "n_nontrivial_blocks": len(nodes),
        "total_union_blocks": int(len(total_union)),
        "cache_path": cache_path,
    }
    return {
        "rows": rows,
        "overlap_rows": overlap_rows,
        "family_distance_rows": family_distance_rows,
        "aux": aux,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3_4b_think")
    parser.add_argument("--dataset", default="hmmt25")
    parser.add_argument("--problem-id", default="hmmt25-15")
    parser.add_argument("--sep-up", type=int, default=SEP_UP)
    parser.add_argument(
        "--output-root", default=None,
        help="defaults to results/route_report/<date_tag>",
    )
    parser.add_argument("--date-tag", default="20260504_route_report")
    args = parser.parse_args()

    out_root = Path(args.output_root) if args.output_root else (
        ROOT / "results" / "route_report" / args.date_tag
    )
    (out_root / "tables").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    result = build_route_report(
        model=args.model, dataset=args.dataset,
        problem_id=args.problem_id, sep_up=args.sep_up,
    )
    elapsed = time.time() - t0

    df = pd.DataFrame(result["rows"])
    if df.empty:
        raise RuntimeError("no route report rows produced")
    csv_name = f"{args.dataset}_{args.problem_id.replace('-', '_')}_route_report.csv"
    csv_path = out_root / "tables" / csv_name
    df.to_csv(csv_path, index=False)

    overlap_df = pd.DataFrame(result["overlap_rows"])
    overlap_csv_name = (
        f"{args.dataset}_{args.problem_id.replace('-', '_')}"
        f"_family_core_overlap.csv"
    )
    overlap_csv_path = out_root / "tables" / overlap_csv_name
    overlap_df.to_csv(overlap_csv_path, index=False)

    fdist_df = pd.DataFrame(result["family_distance_rows"])
    fdist_csv_name = (
        f"{args.dataset}_{args.problem_id.replace('-', '_')}"
        f"_family_distance.csv"
    )
    fdist_csv_path = out_root / "tables" / fdist_csv_name
    fdist_df.to_csv(fdist_csv_path, index=False)

    cache_list_path = ROOT / CACHE_LISTS[args.model]
    manifest = {
        "git_sha": _git_sha(),
        "cache_list_sha": _file_sha(cache_list_path),
        "elapsed_seconds": round(elapsed, 2),
        "config": {
            "model": args.model,
            "dataset": args.dataset,
            "problem_id": args.problem_id,
            "sep_up": args.sep_up,
            "neighbor_k": NEIGHBOR_K,
            "dist_scale": DIST_SCALE,
            "max_nodes": MAX_NODES,
            "min_run_support": MIN_RUN_SUPPORT,
            "propagation_alpha": PROPAGATION_ALPHA,
            "propagation_steps": PROPAGATION_STEPS,
            "support_shrink_exp": SUPPORT_SHRINK_EXP,
            "core_pos_q": CORE_POS_Q,
            "jaccard_threshold": JACCARD_THRESHOLD,
            "louvain_resolution": LOUVAIN_RESOLUTION,
            "louvain_seed": LOUVAIN_SEED,
        },
        "aux": result["aux"],
        "n_rows": int(len(df)),
        "csv_path": str(csv_path),
        "overlap_csv_path": str(overlap_csv_path),
        "n_overlap_rows": int(len(overlap_df)),
        "family_distance_csv_path": str(fdist_csv_path),
        "n_family_distance_rows": int(len(fdist_df)),
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    summary = {
        "n_correct_only_families": result["aux"]["n_correct_only_families"],
        "n_core_components": result["aux"]["n_core_components"],
        "total_union_blocks": result["aux"]["total_union_blocks"],
        "sum_marginal_coverage": float(df["marginal_coverage"].sum()),
        "max_coverage_loss_if_removed": float(df["coverage_loss_if_removed"].max()),
        "mean_family_size": float(df["family_size"].mean()),
    }
    (out_root / "stats.json").write_text(json.dumps(summary, indent=2))

    print(f"[saved] {csv_path}")
    print(f"[saved] {out_root / 'manifest.json'}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
