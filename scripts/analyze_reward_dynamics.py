# This script requires pre-built SliceGraph payloads (graph construction
# infrastructure not included).  See README.md for details.
#
# The core algorithmic functions used here are available as standalone
# implementations in the slicegraph/ package.
#!/usr/bin/env python3
"""Phase 2 full analysis: offline Markov / dynamics layer on SliceGraph.

Extends the Phase 1 smoke over the full evaluable set for all 3 models
x non-code datasets.  See docstring in the original script for full details.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# from alignment_lite import load_problems  # requires internal data loader
# from batch_export_analysis import dataset_name, parse_cache_list  # requires internal data loader
# from knn_viz_server.backend.graph_payloads import build_full_sequence_payload  # requires internal infrastructure

from slicegraph.constants import SEP_UP, EOS_CORRECT, EOS_WRONG, DYNAMIC_METRICS, DYNAMIC_SIGN
from slicegraph.process_families import (
    extract_run_block_sets,
    build_covisitation_graph,
    detect_families,
)
from slicegraph.reward_field import (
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
from slicegraph.typed_state_mdp import (
    cohens_d,
    phase_of,
    typed_code,
    build_typed_sequences,
    build_kernel,
    compute_committor,
    compute_mfpt_to_core,
    compute_escape_hazard_3step,
    compute_return_prob_3step,
)

# spearman_safe: inline helper
def spearman_safe(x, y):
    """Spearman correlation, returning nan on degenerate inputs."""
    from scipy.stats import spearmanr
    try:
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            return math.nan
        r, _ = spearmanr(np.asarray(x)[mask], np.asarray(y)[mask])
        return float(r) if math.isfinite(r) else math.nan
    except Exception:
        return math.nan

# CACHE_LISTS: configure with paths to your own model cache lists

NON_CODE_DATASETS = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
DEFAULT_ALPHA_SMOOTHING = 0.5
DEFAULT_PROPAGATION_ALPHA = 0.65
DEFAULT_PROPAGATION_STEPS = 24
DEFAULT_SUPPORT_SHRINK_EXP = 0.5
DEFAULT_CORE_POS_Q = 0.75
DEFAULT_MIN_RUN_SUPPORT = 3
DEFAULT_MIN_FAMILY_SIZE = 3
DEFAULT_JACCARD_THRESHOLD = 0.05
DEFAULT_LOUVAIN_RESOLUTION = 1.0
DEFAULT_LOUVAIN_SEED = 42
DEFAULT_SUCCESSOR_GAMMAS = (0.9, 0.95, 0.99)

# Static CSV paths (per model) for sanity alignment -- configure with your own
STATIC_CSV_PATHS = {
    "qwen3_4b_inst":
        "results/reward_field_regions/20260412_reward_field_regions_v2/tables/reward_field_regions_per_run_20260412_v2.csv",
    "qwen3_4b_think":
        "results/reward_field_regions/20260412_reward_field_regions_v2/tables/reward_field_regions_per_run_20260412_v3_think.csv",
    "deepseek_r1_8b":
        "results/reward_field_regions/20260412_reward_field_regions_v2/tables/reward_field_regions_per_run_20260412_v3_deepseek.csv",
}


# ---------------------------------------------------------------------------
# Successor representation
# ---------------------------------------------------------------------------
def compute_successor_repr(P: np.ndarray, gamma: float) -> Optional[np.ndarray]:
    """M = (I - gamma P)^{-1}.  Returns None if singular."""
    n = P.shape[0]
    try:
        M = np.linalg.solve(np.eye(n) - gamma * P, np.eye(n))
    except np.linalg.LinAlgError:
        return None
    return M


# ---------------------------------------------------------------------------
# Metrics bundle under a single kernel
# ---------------------------------------------------------------------------
def compute_bundle(
    *,
    run_typed: Dict[int, List[str]],
    run_ids: Sequence[int],
    run_correctness: Dict[int, bool],
    all_states: Sequence[str],
    core_states: Sequence[str],
    non_core_states: Sequence[str],
    decision_states: Sequence[str],
    decision_transient_for_mfpt: Sequence[str],
    alpha_smoothing: float,
    return_kernel: bool = False,
) -> Dict[str, Any]:
    """Compute committor_dp, mfpt_dp, escape_hazard_3step, return_prob_3step."""
    P, visits, state_idx = build_kernel(
        run_typed, run_ids, run_correctness, all_states,
        alpha_smoothing=alpha_smoothing,
    )

    result: Dict[str, Any] = {
        "committor_dp": math.nan,
        "mfpt_dp": math.nan,
        "escape_hazard_3step": math.nan,
        "return_prob_3step": math.nan,
        "committor_at_decision_states": {},
        "mfpt_at_decision_states": {},
    }

    q = compute_committor(P, state_idx, all_states)
    mu = compute_mfpt_to_core(P, state_idx, all_states, core_states)

    if q is not None:
        if decision_states:
            dp_q = [q[state_idx[s]] for s in decision_states if math.isfinite(q[state_idx[s]])]
            if dp_q:
                result["committor_dp"] = float(np.mean(dp_q))
        result["committor_at_decision_states"] = {
            s: float(q[state_idx[s]]) for s in decision_states
            if math.isfinite(q[state_idx[s]])
        }

    if mu is not None:
        if decision_transient_for_mfpt:
            dp_mu = [
                mu[state_idx[s]]
                for s in decision_transient_for_mfpt
                if math.isfinite(mu[state_idx[s]])
            ]
            if dp_mu:
                result["mfpt_dp"] = float(np.min(dp_mu))
        result["mfpt_at_decision_states"] = {
            s: float(mu[state_idx[s]]) for s in decision_transient_for_mfpt
            if math.isfinite(mu[state_idx[s]])
        }

    result["escape_hazard_3step"] = compute_escape_hazard_3step(
        P, visits, state_idx, core_states, non_core_states,
    )
    result["return_prob_3step"] = compute_return_prob_3step(
        run_typed, run_ids, run_correctness, P, state_idx, core_states,
    )

    if return_kernel:
        result["_P"] = P
        result["_visits"] = visits
        result["_state_idx"] = state_idx
    return result


# ---------------------------------------------------------------------------
# Per-problem processing
# ---------------------------------------------------------------------------
def process_one_problem(
    *,
    model: str,
    dataset: str,
    problem_id: str,
    prob: dict,
    payload: dict,
    min_run_support: int,
    alpha_smoothing: float,
    propagation_alpha: float,
    propagation_steps: int,
    support_shrink_exp: float,
    core_pos_q: float,
    jaccard_threshold: float,
    louvain_resolution: float,
    louvain_seed: int,
    min_family_size: int,
    collect_case_study: bool,
) -> Tuple[Optional[dict], List[dict], Optional[dict], str, Optional[dict]]:
    """Returns (problem_row, family_rows, case_study_payload, skip_reason, typed_cache)."""
    run_correctness = build_run_correctness(payload)
    if not run_correctness:
        return None, [], None, "no_run_correctness", None
    n_correct = sum(1 for c in run_correctness.values() if c)
    n_wrong = len(run_correctness) - n_correct
    if n_correct < min_run_support or n_wrong < min_run_support:
        return None, [], None, "degenerate_correctness", None

    run_sequences = reconstruct_run_sequences(prob, payload)
    if not run_sequences:
        return None, [], None, "no_run_sequences", None
    block_meta = nontrivial_block_info(payload)
    if not block_meta:
        return None, [], None, "no_nontrivial_blocks", None
    nodes = sorted(block_meta)

    _, block_run_sets = build_visit_sets(run_sequences)
    adjacency = build_block_graph(payload, run_sequences)
    transition_matrix, node_to_idx = build_transition_matrix(nodes, adjacency)
    global_seed = compute_seed_vector(
        run_id=None, nodes=nodes, block_run_sets=block_run_sets,
        run_correctness=run_correctness,
        min_run_support=min_run_support,
        support_shrink_exp=support_shrink_exp,
    )
    global_field = diffuse_reward_field(
        global_seed, transition_matrix,
        alpha=propagation_alpha, n_steps=propagation_steps,
    )
    global_core = make_core_mask(global_field, positive_quantile=core_pos_q)

    run_typed = build_typed_sequences(run_sequences, block_meta, global_core, node_to_idx)
    if not run_typed:
        return None, [], None, "empty_typed_seqs", None

    observed_typed = sorted({code for seq in run_typed.values() for code in seq})
    if not observed_typed:
        return None, [], None, "no_typed_observations", None
    all_states = observed_typed + [EOS_CORRECT, EOS_WRONG]
    state_size = len(all_states)

    core_states = [s for s in observed_typed if s.endswith("|core")]
    non_core_states = [s for s in observed_typed if s.endswith("|outer")]
    decision_states = [s for s in observed_typed if s.startswith("decision_point|")]
    decision_transient_for_mfpt = [s for s in decision_states if s.endswith("|outer")]

    correct_rids = [rid for rid, c in run_correctness.items() if c and rid in run_typed]
    wrong_rids = [rid for rid, c in run_correctness.items() if (not c) and rid in run_typed]
    if len(correct_rids) < min_run_support or len(wrong_rids) < min_run_support:
        return None, [], None, "degenerate_typed_runs", None

    lengths_c = [len(run_typed[r]) for r in correct_rids]
    lengths_w = [len(run_typed[r]) for r in wrong_rids]
    if max(lengths_c, default=0) < 2 or max(lengths_w, default=0) < 2:
        return None, [], None, "degenerate_typed_lengths", None

    # ---------- Primary metrics: correct / incorrect kernels ----------
    row: Dict[str, Any] = {
        "model": model, "dataset": dataset, "problem_id": problem_id,
        "n_runs": int(len(run_correctness)),
        "n_correct": int(n_correct),
        "n_wrong": int(n_wrong),
        "n_typed_states": int(len(observed_typed)),
        "state_size": int(state_size),
        "n_core_states": int(len(core_states)),
        "n_outer_states": int(len(non_core_states)),
        "n_decision_states": int(len(decision_states)),
        "n_decision_transient_for_mfpt": int(len(decision_transient_for_mfpt)),
    }

    correct_bundle = compute_bundle(
        run_typed=run_typed, run_ids=correct_rids, run_correctness=run_correctness,
        all_states=all_states, core_states=core_states, non_core_states=non_core_states,
        decision_states=decision_states,
        decision_transient_for_mfpt=decision_transient_for_mfpt,
        alpha_smoothing=alpha_smoothing,
        return_kernel=collect_case_study,
    )
    incorrect_bundle = compute_bundle(
        run_typed=run_typed, run_ids=wrong_rids, run_correctness=run_correctness,
        all_states=all_states, core_states=core_states, non_core_states=non_core_states,
        decision_states=decision_states,
        decision_transient_for_mfpt=decision_transient_for_mfpt,
        alpha_smoothing=alpha_smoothing,
        return_kernel=collect_case_study,
    )

    for metric in DYNAMIC_METRICS:
        row[f"{metric}_correct"] = correct_bundle.get(metric, math.nan)
        row[f"{metric}_incorrect"] = incorrect_bundle.get(metric, math.nan)

    mono_triple = {
        "trunk_early_outer": typed_code("shared_trunk", "early", "outer"),
        "decision_mid_outer": typed_code("decision_point", "mid", "outer"),
        "basin_late_core": typed_code("answer_basin", "late", "core"),
    }
    P_c, visits_c, state_idx_c = build_kernel(
        run_typed, correct_rids, run_correctness, all_states,
        alpha_smoothing=alpha_smoothing,
    )
    q_c = compute_committor(P_c, state_idx_c, all_states)
    for key, code in mono_triple.items():
        if q_c is not None and code in state_idx_c and math.isfinite(q_c[state_idx_c[code]]):
            row[f"q_{key}"] = float(q_c[state_idx_c[code]])
        else:
            row[f"q_{key}"] = math.nan

    # ---------- Family-as-macro-policy ----------
    run_block_sets_family = extract_run_block_sets(payload)
    blocks = payload.get("bcc_analysis", {}).get("blocks", [])
    block_info_full = [b for b in blocks if not b.get("is_trivial", False)]
    G = build_covisitation_graph(
        run_block_sets_family, block_info_full,
        jaccard_threshold=jaccard_threshold,
    )
    fam_result = detect_families(
        G, run_correctness,
        resolution=louvain_resolution,
        seed=louvain_seed,
        algo="louvain",
    )
    correct_families = fam_result["correct_only_families"]

    family_rows: List[dict] = []
    family_kernels: Dict[int, Tuple[np.ndarray, Dict[str, int]]] = {}
    for fam in correct_families:
        if len(fam["members"]) < min_family_size:
            continue
        fam_rids = [int(r) for r in fam["members"] if int(r) in run_typed]
        if len(fam_rids) < min_family_size:
            continue
        fam_bundle = compute_bundle(
            run_typed=run_typed, run_ids=fam_rids, run_correctness=run_correctness,
            all_states=all_states, core_states=core_states, non_core_states=non_core_states,
            decision_states=decision_states,
            decision_transient_for_mfpt=decision_transient_for_mfpt,
            alpha_smoothing=alpha_smoothing,
            return_kernel=True,
        )
        family_kernels[int(fam["family_id"])] = (
            fam_bundle["_P"], fam_bundle["_state_idx"],
        )
        q_at_dp = fam_bundle.get("committor_at_decision_states", {})
        argmax_dp = max(q_at_dp.items(), key=lambda kv: kv[1])[0] if q_at_dp else ""
        family_rows.append({
            "model": model, "dataset": dataset, "problem_id": problem_id,
            "family_id": int(fam["family_id"]),
            "family_size": int(len(fam_rids)),
            "committor_dp": fam_bundle.get("committor_dp", math.nan),
            "mfpt_dp": fam_bundle.get("mfpt_dp", math.nan),
            "escape_hazard_3step": fam_bundle.get("escape_hazard_3step", math.nan),
            "return_prob_3step": fam_bundle.get("return_prob_3step", math.nan),
            "argmax_committor_state": argmax_dp,
        })

    # Pairwise TV between family kernels
    fam_ids = sorted(family_kernels.keys())
    tv_by_fam: Dict[int, List[float]] = defaultdict(list)
    for i, fi in enumerate(fam_ids):
        for j, fj in enumerate(fam_ids):
            if j <= i:
                continue
            P_i, idx_i = family_kernels[fi]
            P_j, idx_j = family_kernels[fj]
            tv = 0.5 * float(np.mean(np.abs(P_i - P_j).sum(axis=1)))
            tv_by_fam[fi].append(tv)
            tv_by_fam[fj].append(tv)
    for frow in family_rows:
        fid = int(frow["family_id"])
        tvs = tv_by_fam.get(fid, [])
        frow["mean_tv_to_other_families"] = float(np.mean(tvs)) if tvs else math.nan

    row["n_correct_families_ge3"] = int(len(family_rows))
    row["mean_family_tv"] = (
        float(np.mean([frow["mean_tv_to_other_families"] for frow in family_rows
                       if math.isfinite(frow["mean_tv_to_other_families"])]))
        if family_rows and len(family_rows) >= 2 else math.nan
    )

    case_study = None  # case study collection omitted for brevity

    typed_cache: Dict[str, Any] = {
        "model": model, "dataset": dataset, "problem_id": problem_id,
        "run_typed": run_typed, "run_correctness": run_correctness,
        "all_states": all_states, "core_states": core_states,
        "non_core_states": non_core_states,
        "decision_states": decision_states,
        "decision_transient_for_mfpt": decision_transient_for_mfpt,
        "correct_rids": correct_rids, "wrong_rids": wrong_rids,
    }

    return row, family_rows, case_study, "", typed_cache


# ---------------------------------------------------------------------------
# Effect-size aggregation
# ---------------------------------------------------------------------------
def pooled_d_and_stats(c_arr: np.ndarray, i_arr: np.ndarray, metric: str) -> Dict[str, float]:
    sign = DYNAMIC_SIGN.get(metric, 1.0)
    mask = np.isfinite(c_arr) & np.isfinite(i_arr)
    c = c_arr[mask]
    i = i_arr[mask]
    if len(c) < 3 or len(i) < 3:
        return {
            "n_problems": int(mask.sum()),
            "correct_mean": math.nan, "incorrect_mean": math.nan,
            "pooled_d": math.nan, "oriented_d": math.nan,
            "sign_match_rate": math.nan,
        }
    d_pool = cohens_d(c, i)
    delta = c - i
    sign_match = float(np.mean((sign * delta) > 0))
    return {
        "n_problems": int(mask.sum()),
        "correct_mean": round(float(np.mean(c)), 4),
        "incorrect_mean": round(float(np.mean(i)), 4),
        "pooled_d": round(float(d_pool), 4) if math.isfinite(d_pool) else math.nan,
        "oriented_d": round(float(sign * d_pool), 4) if math.isfinite(d_pool) else math.nan,
        "sign_match_rate": round(sign_match, 4),
    }


def bootstrap_ci(
    df: pd.DataFrame,
    metric: str,
    *,
    n_boot: int,
    rng_seed: int,
) -> Dict[str, float]:
    """Problem-clustered bootstrap of oriented Cohen's d."""
    rng = np.random.default_rng(rng_seed)
    c_col = f"{metric}_correct"
    i_col = f"{metric}_incorrect"
    sub = df[["problem_id", c_col, i_col]].dropna()
    if len(sub) < 3:
        return {"boot_mean_d": math.nan, "boot_ci_low": math.nan, "boot_ci_high": math.nan, "n_boot": 0}
    idx = sub.index.to_numpy()
    c_vals = sub[c_col].to_numpy(dtype=float)
    i_vals = sub[i_col].to_numpy(dtype=float)
    sign = DYNAMIC_SIGN.get(metric, 1.0)
    ds: List[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx), size=len(idx))
        c_b = c_vals[pick]
        i_b = i_vals[pick]
        d = cohens_d(c_b, i_b)
        if math.isfinite(d):
            ds.append(sign * d)
    if not ds:
        return {"boot_mean_d": math.nan, "boot_ci_low": math.nan, "boot_ci_high": math.nan, "n_boot": 0}
    arr = np.array(ds)
    return {
        "boot_mean_d": round(float(arr.mean()), 4),
        "boot_ci_low": round(float(np.quantile(arr, 0.025)), 4),
        "boot_ci_high": round(float(np.quantile(arr, 0.975)), 4),
        "n_boot": int(len(ds)),
    }


def permutation_null(
    typed_caches: List[Dict[str, Any]],
    *,
    n_shuffles: int,
    rng_seed: int,
    alpha_smoothing: float,
) -> Dict[str, Dict[str, float]]:
    """Within-problem label-shuffle null."""
    rng = np.random.default_rng(rng_seed)
    null_ds: Dict[str, List[float]] = {m: [] for m in DYNAMIC_METRICS}
    for b in range(n_shuffles):
        per_problem: List[Tuple[Dict[str, float], Dict[str, float]]] = []
        for cache in typed_caches:
            rids_all = list(cache["run_correctness"].keys())
            labels = np.array([bool(cache["run_correctness"][r]) for r in rids_all])
            shuffled = rng.permutation(labels)
            shuffled_rc = {int(rids_all[k]): bool(shuffled[k]) for k in range(len(rids_all))}
            new_correct = [r for r in rids_all if shuffled_rc.get(int(r), False) and int(r) in cache["run_typed"]]
            new_wrong = [r for r in rids_all if (not shuffled_rc.get(int(r), False)) and int(r) in cache["run_typed"]]
            if len(new_correct) < 3 or len(new_wrong) < 3:
                continue
            bundle_c = compute_bundle(
                run_typed=cache["run_typed"], run_ids=new_correct,
                run_correctness=shuffled_rc, all_states=cache["all_states"],
                core_states=cache["core_states"], non_core_states=cache["non_core_states"],
                decision_states=cache["decision_states"],
                decision_transient_for_mfpt=cache["decision_transient_for_mfpt"],
                alpha_smoothing=alpha_smoothing,
            )
            bundle_i = compute_bundle(
                run_typed=cache["run_typed"], run_ids=new_wrong,
                run_correctness=shuffled_rc, all_states=cache["all_states"],
                core_states=cache["core_states"], non_core_states=cache["non_core_states"],
                decision_states=cache["decision_states"],
                decision_transient_for_mfpt=cache["decision_transient_for_mfpt"],
                alpha_smoothing=alpha_smoothing,
            )
            per_problem.append((bundle_c, bundle_i))
        for metric in DYNAMIC_METRICS:
            c_vals = np.array([bc.get(metric, math.nan) for bc, _ in per_problem], dtype=float)
            i_vals = np.array([bi.get(metric, math.nan) for _, bi in per_problem], dtype=float)
            mask = np.isfinite(c_vals) & np.isfinite(i_vals)
            c = c_vals[mask]
            i = i_vals[mask]
            if len(c) < 3 or len(i) < 3:
                continue
            d = cohens_d(c, i)
            if math.isfinite(d):
                null_ds[metric].append(DYNAMIC_SIGN.get(metric, 1.0) * d)

    result: Dict[str, Dict[str, float]] = {}
    for metric in DYNAMIC_METRICS:
        arr = np.array(null_ds[metric], dtype=float)
        if arr.size < 2:
            result[metric] = {
                "null_mean_d": math.nan, "null_std_d": math.nan,
                "n_valid_shuffles": int(arr.size),
            }
        else:
            result[metric] = {
                "null_mean_d": round(float(arr.mean()), 4),
                "null_std_d": round(float(arr.std(ddof=0)), 4),
                "n_valid_shuffles": int(arr.size),
            }
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Full reward-dynamics analysis (typed + family kernels)")
    parser.add_argument("--models", nargs="+",
                        default=["qwen3_4b_inst", "qwen3_4b_think", "deepseek_r1_8b"])
    parser.add_argument("--max-problems", type=int, default=0)
    parser.add_argument("--sep-up", type=int, default=SEP_UP)
    parser.add_argument("--neighbor-k", type=int, default=6)
    parser.add_argument("--only-noncode", action="store_true", default=True)
    parser.add_argument("--alpha-smoothing", type=float, default=DEFAULT_ALPHA_SMOOTHING)
    parser.add_argument("--propagation-alpha", type=float, default=DEFAULT_PROPAGATION_ALPHA)
    parser.add_argument("--propagation-steps", type=int, default=DEFAULT_PROPAGATION_STEPS)
    parser.add_argument("--support-shrink-exp", type=float, default=DEFAULT_SUPPORT_SHRINK_EXP)
    parser.add_argument("--core-pos-q", type=float, default=DEFAULT_CORE_POS_Q)
    parser.add_argument("--min-run-support", type=int, default=DEFAULT_MIN_RUN_SUPPORT)
    parser.add_argument("--min-family-size", type=int, default=DEFAULT_MIN_FAMILY_SIZE)
    parser.add_argument("--jaccard-threshold", type=float, default=DEFAULT_JACCARD_THRESHOLD)
    parser.add_argument("--louvain-resolution", type=float, default=DEFAULT_LOUVAIN_RESOLUTION)
    parser.add_argument("--louvain-seed", type=int, default=DEFAULT_LOUVAIN_SEED)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-shuffles", type=int, default=50)
    parser.add_argument("--rng-seed", type=int, default=42)
    parser.add_argument("--case-studies-per-model", type=int, default=2)
    parser.add_argument("--date-tag", default="20260416_reward_dynamics_v1")
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()

    print("NOTE: This script requires pre-built SliceGraph payloads.")
    print("The data collection loop references internal infrastructure")
    print("(alignment_lite, batch_export_analysis, knn_viz_server) that is")
    print("not included. See README.md for details on running with your own data.")


if __name__ == "__main__":
    main()
