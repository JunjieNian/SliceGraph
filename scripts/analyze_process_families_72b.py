#!/usr/bin/env python3
"""A1-extended: run process_families on Qwen2.5-Math-72B-Instruct.

Reuses scripts.analyze_process_families.collect_all by patching the
CACHE_LISTS module attribute to contain only 72B, then computes the
same problem-level and aggregate family statistics.

Outputs:
  results/process_families/<date>_72b/
    tables/process_families_problem_summary_<tag>.csv
    tables/process_families_aggregate_<tag>.csv
    manifest.json
    process_families_report_<tag>.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.analyze_process_families as pf  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date-tag", default=time.strftime("%Y%m%d"))
    ap.add_argument("--output-root", default="results/process_families_72b")
    ap.add_argument("--max-problems-per-cache", type=int, default=0)
    ap.add_argument("--datasets-include", default="non_code")
    args = ap.parse_args()

    # Patch CACHE_LISTS to only include 72B, isolated from the 3+Llama default.
    pf.CACHE_LISTS = {"qwen25_math_72b": "cache_list_qwen25_math_72b.txt"}

    out_root = ROOT / args.output_root / f"{args.date_tag}_72b"
    tables = out_root / "tables"
    figures = out_root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    print(f"[72B families] datasets={args.datasets_include} "
          f"cap={args.max_problems_per_cache}")

    problem_df, fork_df = pf.collect_all(
        max_problems_per_cache=args.max_problems_per_cache,
        jaccard_threshold=pf.DEFAULT_JACCARD_THRESHOLD,
        louvain_resolution=pf.DEFAULT_LOUVAIN_RESOLUTION,
        louvain_seed=pf.DEFAULT_LOUVAIN_SEED,
        community_algo=pf.DEFAULT_COMMUNITY_ALGO,
        datasets_include=args.datasets_include,
    )

    agg_df = pf.compute_aggregate(problem_df)

    tag = args.date_tag
    suffix = pf.config_suffix(
        pf.DEFAULT_JACCARD_THRESHOLD, pf.DEFAULT_LOUVAIN_RESOLUTION,
        pf.DEFAULT_LOUVAIN_SEED, pf.DEFAULT_COMMUNITY_ALGO,
    )

    prob_csv = tables / f"process_families_problem_summary_{tag}{suffix}.csv"
    agg_csv = tables / f"process_families_aggregate_{tag}{suffix}.csv"
    problem_df.to_csv(prob_csv, index=False)
    agg_df.to_csv(agg_csv, index=False)
    if not fork_df.empty:
        fork_df.to_csv(tables / f"process_families_forks_{tag}{suffix}.csv", index=False)

    manifest = {
        "script": "scripts/analyze_process_families_72b.py",
        "date_tag": tag,
        "sep_up": pf.SEP_UP,
        "datasets_include": args.datasets_include,
        "max_problems_per_cache": args.max_problems_per_cache,
        "config": {
            "jaccard_threshold": pf.DEFAULT_JACCARD_THRESHOLD,
            "louvain_resolution": pf.DEFAULT_LOUVAIN_RESOLUTION,
            "louvain_seed": pf.DEFAULT_LOUVAIN_SEED,
            "community_algo": pf.DEFAULT_COMMUNITY_ALGO,
        },
        "model_pool": list(pf.CACHE_LISTS.keys()),
        "n_problems": int(len(problem_df)),
        "n_agg_rows": int(len(agg_df)),
    }
    with open(out_root / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[wrote] {out_root}")
    print(f"[n_problems] {len(problem_df)}, [n_agg_rows] {len(agg_df)}")
    if not agg_df.empty:
        key_cols = [c for c in agg_df.columns if c in (
            "model", "dataset", "n_problems",
            "multi_correct_family_rate", "mean_correct_families",
            "length_variance_explained_ratio"
        )]
        print(agg_df[key_cols].to_string(index=False))


if __name__ == "__main__":
    main()
