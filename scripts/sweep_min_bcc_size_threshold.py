# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Sweep minimum BCC size retained in run-level traversal.

Goal:
  quantify how the canonical non-code primary-corpus results change when
  run-level primitives are computed using only blocks with
  `n_nodes >= min_bcc_size`.

Notes:
  - threshold 2 approximates the current mainline (all BCCs)
  - threshold 3 excludes only K2 blocks
  - larger thresholds progressively retain only denser regions
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

import sys

sys.path.insert(0, str(ROOT))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload, _compute_topological_cot  # requires internal infrastructure


PRIMARY_CACHE_LISTS = {
    "deepseek_r1_8b": ROOT / "cache_list_deepseek_r1_distill_qwen3_8b.txt",
    "qwen3_4b_think": ROOT / "cache_list_qwen3_4b_thinking.txt",
    "qwen3_4b_inst": ROOT / "cache_list_qwen3_4b_instruct.txt",
}

NON_CODE = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
THRESHOLDS = [2, 3, 4, 5, 6, 8]
CORE_METRICS = [
    "exploration_ratio",
    "bcc_switch_rate_proxy",
    "bccs_per_step",
    "long_range_backtrack_ratio",
    "late_basin_visit_ratio",
    "late_basin_entry_ratio",
    "lr_cross_basin_ratio",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def cohens_d(correct: np.ndarray, incorrect: np.ndarray) -> float:
    if len(correct) < 2 or len(incorrect) < 2:
        return math.nan
    vc = float(np.var(correct, ddof=1))
    vi = float(np.var(incorrect, ddof=1))
    pooled = (((len(correct) - 1) * vc) + ((len(incorrect) - 1) * vi)) / (len(correct) + len(incorrect) - 2)
    if not math.isfinite(pooled) or pooled <= 1e-18:
        return math.nan
    return (float(np.mean(correct)) - float(np.mean(incorrect))) / math.sqrt(pooled)


def parse_aps_local(block_cut_tree: Dict[str, object]) -> set[int]:
    aps = set()
    for node in block_cut_tree.get("nodes", []):
        if node.get("type") == "cut" and "local_idx" in node:
            aps.add(int(node["local_idx"]))
    return aps


def extract_rows(model: str, dataset: str, problem_id: str, trajectories: Sequence[dict], min_bcc_size: int) -> List[Dict[str, object]]:
    rows = []
    for t in trajectories:
        step_distribution = t.get("step_distribution", {}) or {}
        reflection = float(step_distribution.get("reflection", 0.0) or 0.0)
        exploration = float(step_distribution.get("exploration", 0.0) or 0.0)
        rows.append(
            {
                "min_bcc_size": min_bcc_size,
                "model": model,
                "dataset": dataset,
                "problem_id": str(problem_id),
                "run_id": int(t.get("run_id", -1)),
                "is_correct": int(bool(t.get("is_correct", False))),
                "n_unique_bccs_visited": float(t.get("n_unique_bccs_visited", math.nan)),
                "exploration_ratio": exploration,
                "bcc_switch_rate_proxy": reflection + exploration,
                "bccs_per_step": float(t.get("bccs_per_step", math.nan)),
                "long_range_backtrack_ratio": float(t.get("long_range_backtrack_ratio", math.nan)),
                "late_basin_visit_ratio": float(t.get("late_basin_visit_ratio", math.nan)),
                "late_basin_entry_ratio": float(t.get("late_basin_entry_ratio", math.nan)),
                "lr_cross_basin_ratio": float(t.get("lr_cross_basin_ratio", math.nan)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-problems-per-cache", type=int, default=0)
    args = parser.parse_args()

    date_tag = time.strftime("%Y%m%d")
    out_dir = ROOT / "results" / "min_bcc_size_sweep" / f"{date_tag}_primary_noncode"
    tables_dir = out_dir / "tables"
    ensure_dir(tables_dir)

    rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    t0 = time.time()
    for model, cache_list in PRIMARY_CACHE_LISTS.items():
        for cache_path in parse_cache_list(str(cache_list)):
            dataset = dataset_name(cache_path)
            if dataset not in NON_CODE:
                continue
            problems = load_problems(
                cache_path,
                sep_up=8,
                max_problems=args.max_problems_per_cache if args.max_problems_per_cache > 0 else None,
            )
            print(f"[collect] model={model} dataset={dataset} problems={len(problems)}")
            for problem in problems:
                payload = build_full_sequence_payload(
                    problem,
                    neighbor_k=6,
                    mutual_knn=True,
                    dist_scale=0.35,
                    max_nodes=2600,
                )
                bcc_blocks = payload["bcc_analysis"]["blocks"]
                node_bcc_map = payload["role_threshold_cache"]["node_bcc_map"]
                selected = payload["role_threshold_cache"]["selected_slices"]
                block_cut_tree = payload["bcc_analysis"]["block_cut_tree"]
                aps_local = parse_aps_local(block_cut_tree)
                slice_info = np.asarray(problem["slice_info"])
                slice_run = slice_info[:, 0].astype(np.int32)
                slice_pos = slice_info[:, 1].astype(np.int32)
                responses = list(problem.get("responses", []))

                for threshold in THRESHOLDS:
                    kept_blocks = [b for b in bcc_blocks if int(b.get("n_nodes", 0)) >= threshold]
                    kept_ids = {int(b["block_id"]) for b in kept_blocks}
                    filtered_node_bcc_map = {
                        int(local_idx): [int(bid) for bid in bids if int(bid) in kept_ids]
                        for local_idx, bids in node_bcc_map.items()
                    }
                    basin_ids = {int(b["block_id"]) for b in kept_blocks if b.get("block_type") == "answer_basin"}
                    topo = _compute_topological_cot(
                        kept_blocks,
                        filtered_node_bcc_map,
                        selected,
                        slice_run,
                        slice_pos,
                        responses,
                        aps_local,
                        set(),
                        basin_block_ids=basin_ids,
                    )
                    trajectories = topo.get("trajectories", [])
                    rows.extend(extract_rows(model, dataset, str(problem["problem_id"]), trajectories, threshold))

                    zero_runs = sum(1 for t in trajectories if int(t.get("n_unique_bccs_visited", 0) or 0) == 0)
                    summary_rows.append(
                        {
                            "min_bcc_size": threshold,
                            "model": model,
                            "dataset": dataset,
                            "problem_id": str(problem["problem_id"]),
                            "n_blocks_total": len(bcc_blocks),
                            "n_blocks_kept": len(kept_blocks),
                            "retained_block_fraction": len(kept_blocks) / max(1, len(bcc_blocks)),
                            "n_runs": len(trajectories),
                            "n_zero_block_runs": zero_runs,
                            "zero_block_run_fraction": zero_runs / max(1, len(trajectories)),
                        }
                    )

    rows_df = pd.DataFrame(rows)
    summary_df = pd.DataFrame(summary_rows)
    rows_df.to_csv(tables_dir / "rows.csv", index=False)
    summary_df.to_csv(tables_dir / "problem_summary.csv", index=False)

    metric_rows = []
    for threshold in THRESHOLDS:
        sub = rows_df[rows_df["min_bcc_size"] == threshold]
        for metric in CORE_METRICS:
            c = sub.loc[sub["is_correct"] == 1, metric].dropna().to_numpy(dtype=float)
            i = sub.loc[sub["is_correct"] == 0, metric].dropna().to_numpy(dtype=float)
            metric_rows.append(
                {
                    "min_bcc_size": threshold,
                    "metric": metric,
                    "cohens_d": cohens_d(c, i),
                    "correct_mean": float(np.mean(c)) if len(c) else math.nan,
                    "incorrect_mean": float(np.mean(i)) if len(i) else math.nan,
                    "n_correct": len(c),
                    "n_incorrect": len(i),
                }
            )
    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(tables_dir / "metric_summary.csv", index=False)

    aggregate_df = (
        summary_df.groupby("min_bcc_size", as_index=False)
        .agg(
            mean_blocks_total=("n_blocks_total", "mean"),
            mean_blocks_kept=("n_blocks_kept", "mean"),
            mean_retained_block_fraction=("retained_block_fraction", "mean"),
            mean_zero_block_run_fraction=("zero_block_run_fraction", "mean"),
        )
    )
    aggregate_df.to_csv(tables_dir / "aggregate_summary.csv", index=False)

    lines = [
        "# Minimum BCC Size Sweep",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Thresholds: {THRESHOLDS}",
        f"- Problems: {summary_df[['model','dataset','problem_id']].drop_duplicates().shape[0]}",
        f"- Runtime: {time.time() - t0:.1f}s",
        "",
        "## Aggregate retention",
        aggregate_df.to_csv(index=False),
        "",
        "## Core metric summary",
        metric_df.to_csv(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
