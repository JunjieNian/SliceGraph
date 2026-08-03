# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Analyze role-threshold sensitivity from cached block / event tables."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slicegraph.graph_construction import RoleThresholdConfig, assign_block_roles


OAT_SWEEP_VALUES: Dict[str, List[float | int]] = {
    "trunk_min_coverage": [0.25, 0.40, 0.55, 0.70],
    "trunk_min_size": [4, 6, 8, 10],
    "trunk_pos_quantile": [0.40, 0.50, 0.60],
    "basin_min_purity": [0.50, 0.60, 0.75, 0.90],
    "basin_min_size": [4, 6, 8, 10],
    "basin_min_unique_runs": [2, 3, 4, 5],
    "basin_pos_quantile": [0.40, 0.50, 0.60],
    "decision_max_size": [3, 5, 7],
}

HEATMAP_TRUNK_MIN_COVERAGE = [0.25, 0.40, 0.55, 0.70]
HEATMAP_BASIN_MIN_PURITY = [0.50, 0.60, 0.75, 0.90]

METRIC_SPECS = {
    "delta_lr_cross_basin_ratio": {
        "run_metric": "lr_cross_basin_ratio",
        "expected_sign": -1,
        "positive_label": "error",
        "label": "cross-basin",
    },
    "delta_lr_trunk_ratio": {
        "run_metric": "lr_trunk_ratio",
        "expected_sign": 1,
        "positive_label": "correct",
        "label": "trunk",
    },
}

DEGENERATE_THRESHOLDS = {
    "problem_with_trunk_rate": 0.50,
    "problem_with_basin_rate": 0.50,
    "mean_basin_count_per_problem": 0.50,
    "intermediate_block_rate": 0.80,
    "trunk_block_rate": 0.50,
}


def problem_key(record: Dict[str, Any] | pd.Series) -> Tuple[str, str, str, int]:
    return (
        str(record["dataset"]),
        str(record["model"]),
        str(record["problem_id"]),
        int(record["viz_idx"]),
    )


def config_fingerprint(config: Dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def generate_config_definitions(default_cfg: RoleThresholdConfig) -> pd.DataFrame:
    default_dict = asdict(default_cfg)
    rows: List[Dict[str, Any]] = [
        {
            "definition_id": "default",
            "definition_type": "default",
            "definition_group": "default",
            "sweep_param": "default",
            "sweep_value": np.nan,
            "heatmap_x": np.nan,
            "heatmap_y": np.nan,
            "config_fingerprint": config_fingerprint(default_dict),
            **default_dict,
        }
    ]

    for param_name, values in OAT_SWEEP_VALUES.items():
        for value in values:
            cfg = dict(default_dict)
            cfg[param_name] = value
            rows.append(
                {
                    "definition_id": f"oat__{param_name}__{value}",
                    "definition_type": "oat",
                    "definition_group": "oat",
                    "sweep_param": param_name,
                    "sweep_value": value,
                    "heatmap_x": np.nan,
                    "heatmap_y": np.nan,
                    "config_fingerprint": config_fingerprint(cfg),
                    **cfg,
                }
            )

    for trunk_cov in HEATMAP_TRUNK_MIN_COVERAGE:
        for basin_purity in HEATMAP_BASIN_MIN_PURITY:
            cfg = dict(default_dict)
            cfg["trunk_min_coverage"] = trunk_cov
            cfg["basin_min_purity"] = basin_purity
            rows.append(
                {
                    "definition_id": f"heatmap__cov_{trunk_cov}__pur_{basin_purity}",
                    "definition_type": "heatmap",
                    "definition_group": "heatmap",
                    "sweep_param": "trunk_min_coverage__basin_min_purity",
                    "sweep_value": np.nan,
                    "heatmap_x": basin_purity,
                    "heatmap_y": trunk_cov,
                    "config_fingerprint": config_fingerprint(cfg),
                    **cfg,
                }
            )

    out = pd.DataFrame(rows)
    return out


def auc_binary(labels: Sequence[int], scores: Sequence[float]) -> float:
    labels_arr = np.asarray(labels, dtype=int)
    scores_arr = np.asarray(scores, dtype=float)
    mask = np.isfinite(scores_arr)
    labels_arr = labels_arr[mask]
    scores_arr = scores_arr[mask]
    if labels_arr.size == 0:
        return math.nan
    pos_mask = labels_arr == 1
    neg_mask = labels_arr == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    ranks = scipy_stats.rankdata(scores_arr)
    sum_pos = float(ranks[pos_mask].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def wilcoxon_pvalue(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 5 or np.allclose(arr, 0.0):
        return math.nan
    try:
        return float(
            scipy_stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue
        )
    except ValueError:
        return math.nan


def classify_event(
    reentered_block_ids: Sequence[int],
    run_answer: str,
    block_type_map: Dict[int, str],
    dominant_answer_map: Dict[int, str],
) -> str:
    block_ids = [int(block_id) for block_id in reentered_block_ids]
    if any(block_type_map.get(block_id) == "shared_trunk" for block_id in block_ids):
        return "return_to_trunk"
    basin_hits = [block_id for block_id in block_ids if block_type_map.get(block_id) == "answer_basin"]
    if any(dominant_answer_map.get(block_id, "unknown") == run_answer for block_id in basin_hits):
        return "return_to_same_basin"
    return "cross_basin_backtrack"


def recompute_run_metrics(
    run_records: Sequence[Dict[str, Any]],
    event_records: Sequence[Dict[str, Any]],
    block_type_map: Dict[int, str],
    dominant_answer_map: Dict[int, str],
) -> List[Dict[str, Any]]:
    events_by_run: Dict[int, List[Dict[str, Any]]] = {}
    for event in event_records:
        events_by_run.setdefault(int(event["run_id"]), []).append(event)

    rows: List[Dict[str, Any]] = []
    for record in run_records:
        run_id = int(record["run_id"])
        n_steps = max(1, int(record["n_steps"]))
        run_answer = str(record["run_answer"])
        counts = {
            "return_to_trunk": 0,
            "return_to_same_basin": 0,
            "cross_basin_backtrack": 0,
        }
        for event in events_by_run.get(run_id, []):
            subtype = classify_event(
                event["reentered_block_ids"],
                run_answer,
                block_type_map,
                dominant_answer_map,
            )
            counts[subtype] += 1
        rows.append(
            {
                "dataset": record["dataset"],
                "model": record["model"],
                "problem_id": record["problem_id"],
                "viz_idx": int(record["viz_idx"]),
                "run_id": run_id,
                "is_correct": bool(record["is_correct"]),
                "run_answer": run_answer,
                "n_steps": int(record["n_steps"]),
                "lr_trunk_ratio": counts["return_to_trunk"] / n_steps,
                "lr_same_basin_ratio": counts["return_to_same_basin"] / n_steps,
                "lr_cross_basin_ratio": counts["cross_basin_backtrack"] / n_steps,
            }
        )
    return rows


def evaluate_degenerate(validity_row: Dict[str, Any]) -> bool:
    return bool(
        validity_row["problem_with_trunk_rate"] < DEGENERATE_THRESHOLDS["problem_with_trunk_rate"]
        or validity_row["problem_with_basin_rate"] < DEGENERATE_THRESHOLDS["problem_with_basin_rate"]
        or validity_row["mean_basin_count_per_problem"] < DEGENERATE_THRESHOLDS["mean_basin_count_per_problem"]
        or validity_row["intermediate_block_rate"] > DEGENERATE_THRESHOLDS["intermediate_block_rate"]
        or validity_row["trunk_block_rate"] > DEGENERATE_THRESHOLDS["trunk_block_rate"]
    )


def load_grouped_tables(campaign_root: Path) -> Tuple[Dict[Tuple[str, str, str, int], Dict[str, Any]], Dict, Dict, Dict]:
    tables_dir = campaign_root / "tables"
    problem_df = pd.read_csv(tables_dir / "problem_table.csv.gz", low_memory=False)
    block_df = pd.read_csv(tables_dir / "block_table.csv.gz", low_memory=False)
    run_df = pd.read_csv(tables_dir / "run_table.csv.gz", low_memory=False)
    event_df = pd.read_csv(tables_dir / "lr_event_table.csv.gz", low_memory=False)

    problem_lookup: Dict[Tuple[str, str, str, int], Dict[str, Any]] = {}
    for _, row in problem_df.iterrows():
        record = row.to_dict()
        record["selected_positions"] = json.loads(record["selected_positions_json"])
        problem_lookup[problem_key(record)] = record

    block_groups = {
        key: group.to_dict("records")
        for key, group in block_df.groupby(["dataset", "model", "problem_id", "viz_idx"], sort=False)
    }
    run_groups = {
        key: group.to_dict("records")
        for key, group in run_df.groupby(["dataset", "model", "problem_id", "viz_idx"], sort=False)
    }

    event_groups: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]] = {}
    if len(event_df) > 0:
        event_df = event_df.copy()
        event_df["reentered_block_ids"] = event_df["reentered_block_ids_json"].map(json.loads)
        for key, group in event_df.groupby(["dataset", "model", "problem_id", "viz_idx"], sort=False):
            event_groups[key] = group.to_dict("records")

    return problem_lookup, block_groups, run_groups, event_groups


def compute_unique_config_results(
    *,
    problem_lookup: Dict[Tuple[str, str, str, int], Dict[str, Any]],
    block_groups: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]],
    run_groups: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]],
    event_groups: Dict[Tuple[str, str, str, int], List[Dict[str, Any]]],
    unique_configs: Dict[str, Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config_metric_rows: List[Dict[str, Any]] = []
    config_validity_rows: List[Dict[str, Any]] = []
    problem_metric_rows: List[Dict[str, Any]] = []

    for config_idx, (fingerprint, config_dict) in enumerate(unique_configs.items(), start=1):
        cfg = RoleThresholdConfig.from_mapping(config_dict)
        run_metric_rows_all: List[Dict[str, Any]] = []
        block_counts = {
            "shared_trunk": 0,
            "answer_basin": 0,
            "weak_basin": 0,
            "decision_point": 0,
            "intermediate": 0,
        }
        per_problem_counts: List[Dict[str, Any]] = []

        for key, problem_record in problem_lookup.items():
            positions = problem_record["selected_positions"]
            blocks = block_groups.get(key, [])
            runs = run_groups.get(key, [])
            events = event_groups.get(key, [])

            role_result = assign_block_roles(blocks, positions, role_config=cfg)
            typed_blocks = role_result["blocks"]
            type_map = {int(block["block_id"]): str(block["block_type"]) for block in typed_blocks}
            answer_map = {
                int(block["block_id"]): str(block.get("dominant_answer", "unknown"))
                for block in typed_blocks
            }

            n_trunk = sum(1 for block in typed_blocks if block.get("block_type") == "shared_trunk")
            n_basin = sum(1 for block in typed_blocks if block.get("block_type") == "answer_basin")
            n_weak = sum(1 for block in typed_blocks if block.get("block_type") == "weak_basin")
            n_decision = sum(1 for block in typed_blocks if block.get("block_type") == "decision_point")
            n_intermediate = sum(1 for block in typed_blocks if block.get("block_type") == "intermediate")

            block_counts["shared_trunk"] += n_trunk
            block_counts["answer_basin"] += n_basin
            block_counts["weak_basin"] += n_weak
            block_counts["decision_point"] += n_decision
            block_counts["intermediate"] += n_intermediate

            per_problem_counts.append(
                {
                    "has_trunk": int(n_trunk > 0),
                    "has_basin": int(n_basin > 0),
                    "has_both_roles": int(n_trunk > 0 and n_basin > 0),
                    "n_basin": int(n_basin),
                    "n_blocks": int(len(typed_blocks)),
                }
            )

            recomputed_runs = recompute_run_metrics(runs, events, type_map, answer_map)
            run_metric_rows_all.extend(recomputed_runs)

            correct_runs = [row for row in recomputed_runs if row["is_correct"]]
            incorrect_runs = [row for row in recomputed_runs if not row["is_correct"]]
            if not correct_runs or not incorrect_runs:
                continue

            for metric_name, spec in METRIC_SPECS.items():
                run_metric = str(spec["run_metric"])
                correct_vals = [float(row[run_metric]) for row in correct_runs]
                incorrect_vals = [float(row[run_metric]) for row in incorrect_runs]
                delta_value = float(np.mean(correct_vals) - np.mean(incorrect_vals))
                problem_metric_rows.append(
                    {
                        "config_fingerprint": fingerprint,
                        "dataset": key[0],
                        "model": key[1],
                        "problem_id": key[2],
                        "viz_idx": int(key[3]),
                        "metric": metric_name,
                        "value": delta_value,
                    }
                )

        total_blocks = max(1, sum(count["n_blocks"] for count in per_problem_counts))
        validity_row = {
            "config_fingerprint": fingerprint,
            "n_problems": int(len(per_problem_counts)),
            "problem_with_trunk_rate": float(np.mean([count["has_trunk"] for count in per_problem_counts])) if per_problem_counts else math.nan,
            "problem_with_basin_rate": float(np.mean([count["has_basin"] for count in per_problem_counts])) if per_problem_counts else math.nan,
            "problem_with_both_roles_rate": float(np.mean([count["has_both_roles"] for count in per_problem_counts])) if per_problem_counts else math.nan,
            "mean_basin_count_per_problem": float(np.mean([count["n_basin"] for count in per_problem_counts])) if per_problem_counts else math.nan,
            "trunk_block_rate": block_counts["shared_trunk"] / total_blocks,
            "answer_basin_block_rate": block_counts["answer_basin"] / total_blocks,
            "weak_basin_block_rate": block_counts["weak_basin"] / total_blocks,
            "decision_block_rate": block_counts["decision_point"] / total_blocks,
            "intermediate_block_rate": block_counts["intermediate"] / total_blocks,
        }
        validity_row["degenerate_config"] = evaluate_degenerate(validity_row)
        config_validity_rows.append(validity_row)

        config_problem_rows = [row for row in problem_metric_rows if row["config_fingerprint"] == fingerprint]
        config_problem_metric_df = pd.DataFrame(
            config_problem_rows,
            columns=["config_fingerprint", "dataset", "model", "problem_id", "viz_idx", "metric", "value"],
        )
        run_metric_df = pd.DataFrame(
            run_metric_rows_all,
            columns=[
                "dataset",
                "model",
                "problem_id",
                "viz_idx",
                "run_id",
                "is_correct",
                "run_answer",
                "n_steps",
                "lr_trunk_ratio",
                "lr_same_basin_ratio",
                "lr_cross_basin_ratio",
            ],
        )
        for metric_name, spec in METRIC_SPECS.items():
            metric_problem_df = config_problem_metric_df[config_problem_metric_df["metric"] == metric_name]
            values = metric_problem_df["value"].to_numpy(dtype=float) if len(metric_problem_df) else np.asarray([], dtype=float)
            expected_sign = int(spec["expected_sign"])
            run_metric = str(spec["run_metric"])

            if len(run_metric_df) > 0:
                score_values = run_metric_df[run_metric].to_numpy(dtype=float)
                if spec["positive_label"] == "error":
                    labels = (~run_metric_df["is_correct"].astype(bool)).astype(int).to_numpy(dtype=int)
                else:
                    labels = run_metric_df["is_correct"].astype(bool).astype(int).to_numpy(dtype=int)
                run_auc = auc_binary(labels, score_values)
            else:
                run_auc = math.nan

            direction_match_rate = math.nan
            if values.size > 0:
                if expected_sign > 0:
                    direction_match_rate = float(np.mean(values > 0.0))
                else:
                    direction_match_rate = float(np.mean(values < 0.0))

            config_metric_rows.append(
                {
                    "config_fingerprint": fingerprint,
                    "metric": metric_name,
                    "n_problems": int(values.size),
                    "mean_problem_diff": float(np.mean(values)) if values.size else math.nan,
                    "median_problem_diff": float(np.median(values)) if values.size else math.nan,
                    "mean_abs_problem_diff": float(np.mean(np.abs(values))) if values.size else math.nan,
                    "signed_rank_p": wilcoxon_pvalue(values),
                    "expected_direction": "positive" if expected_sign > 0 else "negative",
                    "direction_match_rate": direction_match_rate,
                    "run_auc_expected_direction": run_auc,
                    "degenerate_config": bool(validity_row["degenerate_config"]),
                }
            )

        if config_idx % 10 == 0:
            print(f"[progress] analyzed {config_idx}/{len(unique_configs)} unique configs")

    return (
        pd.DataFrame(config_metric_rows),
        pd.DataFrame(config_validity_rows),
        pd.DataFrame(problem_metric_rows),
    )


def expand_with_definitions(
    definitions_df: pd.DataFrame,
    config_metric_df: pd.DataFrame,
    config_validity_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metric_expanded = definitions_df.merge(config_metric_df, on="config_fingerprint", how="left")
    validity_expanded = definitions_df.merge(config_validity_df, on="config_fingerprint", how="left")
    return metric_expanded, validity_expanded


def build_robustness_summary(
    definitions_df: pd.DataFrame,
    config_metric_df: pd.DataFrame,
    config_validity_df: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "metric",
        "n_nondegenerate_configs",
        "default_mean_problem_diff",
        "default_run_auc_expected_direction",
        "sign_stability_rate",
        "significant_rate_p_lt_0_05",
        "run_auc_ge_0_55_rate",
        "median_mean_problem_diff",
        "iqr_mean_problem_diff",
        "median_run_auc_expected_direction",
    ]
    default_fp = definitions_df.loc[definitions_df["definition_type"] == "default", "config_fingerprint"].iloc[0]
    metric_unique = config_metric_df.drop_duplicates(subset=["config_fingerprint", "metric"]).copy()
    if "degenerate_config" not in metric_unique.columns:
        validity_unique = config_validity_df.drop_duplicates(subset=["config_fingerprint"]).copy()
        metric_unique = metric_unique.merge(
            validity_unique[["config_fingerprint", "degenerate_config"]],
            on="config_fingerprint",
            how="left",
        )
    merged = metric_unique[metric_unique["degenerate_config"] == False].copy()  # noqa: E712

    rows: List[Dict[str, Any]] = []
    for metric_name, spec in METRIC_SPECS.items():
        metric_df = merged[merged["metric"] == metric_name].copy()
        if metric_df.empty:
            continue
        default_row = config_metric_df[
            (config_metric_df["config_fingerprint"] == default_fp)
            & (config_metric_df["metric"] == metric_name)
        ].iloc[0]
        expected_sign = int(spec["expected_sign"])
        score_arr = metric_df["mean_problem_diff"].to_numpy(dtype=float)
        p_arr = metric_df["signed_rank_p"].to_numpy(dtype=float)
        auc_arr = metric_df["run_auc_expected_direction"].to_numpy(dtype=float)

        if expected_sign > 0:
            sign_stable = np.mean(score_arr > 0.0)
        else:
            sign_stable = np.mean(score_arr < 0.0)

        rows.append(
            {
                "metric": metric_name,
                "n_nondegenerate_configs": int(len(metric_df)),
                "default_mean_problem_diff": float(default_row["mean_problem_diff"]),
                "default_run_auc_expected_direction": float(default_row["run_auc_expected_direction"]),
                "sign_stability_rate": float(sign_stable),
                "significant_rate_p_lt_0_05": float(np.mean(p_arr < 0.05)) if len(p_arr) else math.nan,
                "run_auc_ge_0_55_rate": float(np.mean(auc_arr >= 0.55)) if len(auc_arr) else math.nan,
                "median_mean_problem_diff": float(np.nanmedian(score_arr)) if len(score_arr) else math.nan,
                "iqr_mean_problem_diff": float(np.nanpercentile(score_arr, 75) - np.nanpercentile(score_arr, 25)) if len(score_arr) else math.nan,
                "median_run_auc_expected_direction": float(np.nanmedian(auc_arr)) if len(auc_arr) else math.nan,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze role-threshold sensitivity campaign")
    parser.add_argument("--campaign-root", required=True, help="Campaign root under results/role_threshold_sensitivity/")
    args = parser.parse_args()

    campaign_root = Path(args.campaign_root)
    analysis_dir = campaign_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((campaign_root / "manifest.json").read_text(encoding="utf-8"))
    default_cfg = RoleThresholdConfig.from_mapping(manifest.get("default_role_thresholds", {}))

    definitions_df = generate_config_definitions(default_cfg)
    unique_configs = {
        fingerprint: row.iloc[0][list(asdict(default_cfg).keys())].to_dict()
        for fingerprint, row in definitions_df.groupby("config_fingerprint", sort=False)
    }

    problem_lookup, block_groups, run_groups, event_groups = load_grouped_tables(campaign_root)
    unique_metric_df, unique_validity_df, problem_metric_df = compute_unique_config_results(
        problem_lookup=problem_lookup,
        block_groups=block_groups,
        run_groups=run_groups,
        event_groups=event_groups,
        unique_configs=unique_configs,
    )
    if problem_metric_df.empty:
        problem_metric_df = pd.DataFrame(
            columns=["config_fingerprint", "dataset", "model", "problem_id", "viz_idx", "metric", "value"]
        )
    metric_df, validity_df = expand_with_definitions(definitions_df, unique_metric_df, unique_validity_df)
    robustness_df = build_robustness_summary(definitions_df, unique_metric_df, unique_validity_df)

    definitions_df.to_csv(analysis_dir / "config_definitions.csv", index=False)
    unique_metric_df.to_csv(analysis_dir / "unique_config_metric_scores.csv", index=False)
    unique_validity_df.to_csv(analysis_dir / "unique_config_validity.csv", index=False)
    metric_df.to_csv(analysis_dir / "config_metric_scores.csv", index=False)
    validity_df.to_csv(analysis_dir / "config_validity.csv", index=False)
    problem_metric_df.to_csv(analysis_dir / "problem_metric_scores.csv", index=False)
    robustness_df.to_csv(analysis_dir / "robustness_summary.csv", index=False)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "campaign_root": str(campaign_root),
        "n_unique_configs": int(len(unique_configs)),
        "n_definition_rows": int(len(definitions_df)),
        "n_problem_metric_rows": int(len(problem_metric_df)),
    }
    (analysis_dir / "analysis_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[done] analysis written to {analysis_dir}")


if __name__ == "__main__":
    main()
