# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Compare process-family conclusions with vs without trivial BCC filtering.

This script keeps the graph-construction and community-detection pipeline
fixed, and changes only the run→block-set extraction policy:

  - `non_trivial_only`: drop K2 blocks (current paper/mainline policy)
  - `include_trivial`: keep all BCC blocks

Outputs:
  results/process_families_trivial_policy/<date>_compare/
    tables/problem_level_comparison.csv
    tables/aggregate_comparison.csv
    report.md
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

import sys

sys.path.insert(0, str(ROOT))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure
from scripts.analyze_process_families import (
    SEP_UP,
    build_covisitation_graph,
    check_length_control,
    detect_families,
)
# CACHE_LISTS: configure with paths to your own model cache lists


POLICIES = ["non_trivial_only", "include_trivial"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def extract_run_block_sets(payload: dict, *, include_trivial: bool) -> Dict[int, Set[int]]:
    rtc = payload.get("role_threshold_cache", {})
    selected = rtc.get("selected_slices", [])
    slice_runs = rtc.get("slice_runs", [])
    node_bcc_map = rtc.get("node_bcc_map", {})

    trivial_ids = set()
    if not include_trivial:
        blocks = payload.get("bcc_analysis", {}).get("blocks", [])
        trivial_ids = {int(b["block_id"]) for b in blocks if b.get("is_trivial", False)}

    run_blocks: Dict[int, Set[int]] = defaultdict(set)
    for local_idx in range(len(selected)):
        rid = slice_runs[local_idx] if local_idx < len(slice_runs) else -1
        if rid < 0:
            continue
        bids = node_bcc_map.get(str(local_idx), node_bcc_map.get(local_idx, []))
        for bid in bids:
            bid = int(bid)
            if bid not in trivial_ids:
                run_blocks[int(rid)].add(bid)
    return dict(run_blocks)


def process_one_problem(
    *,
    model: str,
    dataset: str,
    problem_id: str,
    payload: dict,
    include_trivial: bool,
) -> dict | None:
    topo = payload.get("topological_cot", {})
    trajectories = topo.get("trajectories", [])
    if not trajectories:
        return None

    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    run_block_sets = extract_run_block_sets(payload, include_trivial=include_trivial)
    if len(run_block_sets) < 2:
        return None

    run_correctness: Dict[int, bool] = {}
    for t in trajectories:
        rid = t.get("run_id")
        if rid is not None:
            run_correctness[int(rid)] = bool(t.get("is_correct", False))

    G = build_covisitation_graph(run_block_sets, blocks, jaccard_threshold=0.05)
    fam_result = detect_families(G, run_correctness, resolution=1.0, seed=42, algo="louvain")
    families = fam_result["families"]
    correct_only_families = fam_result["correct_only_families"]
    length_explains_ratio = check_length_control(families, trajectories)

    modularity = math.nan
    if families and G.number_of_edges() > 0:
        partition = [set(f["members"]) for f in families]
        try:
            import networkx as nx
            modularity = float(nx.community.modularity(G, partition, weight="weight"))
        except Exception:
            pass

    return {
        "policy": "include_trivial" if include_trivial else "non_trivial_only",
        "model": model,
        "dataset": dataset,
        "problem_id": str(problem_id),
        "n_runs": len(run_correctness),
        "n_families": fam_result["n_families"],
        "n_correct_only_families": fam_result["n_correct_only_families"],
        "modularity": modularity,
        "length_explains_ratio": length_explains_ratio,
        "mean_family_size": float(np.mean([f["size"] for f in families])) if families else math.nan,
        "mean_correct_family_size": float(np.mean([f["size"] for f in correct_only_families])) if correct_only_families else math.nan,
    }


def collect_all() -> pd.DataFrame:
    rows: List[dict] = []
    t0 = time.time()
    for model, cache_list_path in CACHE_LISTS.items():
        full_path = ROOT / cache_list_path
        cache_paths = parse_cache_list(str(full_path))
        print(f"[model={model}] caches={len(cache_paths)} sep={SEP_UP}")
        for ci, cache_path in enumerate(cache_paths, 1):
            ds = dataset_name(cache_path)
            if ds == "livecodebench_v5":
                continue
            problems = load_problems(cache_path, sep_up=SEP_UP)
            print(f"  [cache {ci}/{len(cache_paths)}] dataset={ds} problems={len(problems)}")
            for prob in problems:
                try:
                    payload = build_full_sequence_payload(
                        prob,
                        neighbor_k=6,
                        mutual_knn=True,
                        dist_scale=0.35,
                        max_nodes=2600,
                    )
                except Exception as e:
                    print(f"    [skip] problem={prob['problem_id']} error={e}")
                    continue
                for include_trivial in (False, True):
                    row = process_one_problem(
                        model=model,
                        dataset=ds,
                        problem_id=str(prob["problem_id"]),
                        payload=payload,
                        include_trivial=include_trivial,
                    )
                    if row is not None:
                        rows.append(row)
    print(f"[done] elapsed={time.time()-t0:.1f}s rows={len(rows)}")
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = ROOT / "results" / "process_families_trivial_policy" / f"{time.strftime('%Y%m%d')}_compare"
    tables_dir = out_dir / "tables"
    ensure_dir(tables_dir)

    df = collect_all()
    df.to_csv(tables_dir / "problem_level_comparison.csv", index=False)

    agg_rows: List[dict] = []
    for policy, sub in df.groupby("policy"):
        for (model, dataset), grp in sub.groupby(["model", "dataset"]):
            agg_rows.append(
                {
                    "policy": policy,
                    "model": model,
                    "dataset": dataset,
                    "n_problems": len(grp),
                    "mean_n_families": float(grp["n_families"].mean()),
                    "mean_n_correct_families": float(grp["n_correct_only_families"].mean()),
                    "pct_multi_correct_families": float((grp["n_correct_only_families"] > 1).mean()) * 100.0,
                    "mean_modularity": float(grp["modularity"].mean()),
                    "mean_length_explains": float(grp["length_explains_ratio"].mean()),
                }
            )
        agg_rows.append(
            {
                "policy": policy,
                "model": "ALL",
                "dataset": "ALL",
                "n_problems": len(sub),
                "mean_n_families": float(sub["n_families"].mean()),
                "mean_n_correct_families": float(sub["n_correct_only_families"].mean()),
                "pct_multi_correct_families": float((sub["n_correct_only_families"] > 1).mean()) * 100.0,
                "mean_modularity": float(sub["modularity"].mean()),
                "mean_length_explains": float(sub["length_explains_ratio"].mean()),
            }
        )
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(tables_dir / "aggregate_comparison.csv", index=False)

    pivot = (
        df.pivot_table(
            index=["model", "dataset", "problem_id"],
            columns="policy",
            values=["n_correct_only_families", "n_families", "modularity", "length_explains_ratio"],
        )
        .reset_index()
    )
    pivot.columns = ["__".join([str(x) for x in col if str(x) != ""]) for col in pivot.columns.to_flat_index()]
    if "n_correct_only_families__include_trivial" in pivot.columns:
        pivot["delta_n_correct_only_families"] = (
            pivot["n_correct_only_families__include_trivial"] - pivot["n_correct_only_families__non_trivial_only"]
        )
        pivot["delta_modularity"] = pivot["modularity__include_trivial"] - pivot["modularity__non_trivial_only"]
        pivot["delta_length_explains"] = (
            pivot["length_explains_ratio__include_trivial"] - pivot["length_explains_ratio__non_trivial_only"]
        )
    pivot.to_csv(tables_dir / "problem_level_deltas.csv", index=False)

    lines = [
        "# Process Family Trivial-Policy Comparison",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "- Policies compared: non_trivial_only vs include_trivial",
        f"- Problems compared: {df[['model','dataset','problem_id']].drop_duplicates().shape[0]}",
        "",
        "## Aggregate comparison (see CSV)",
        agg.to_csv(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:5]))


if __name__ == "__main__":
    main()
