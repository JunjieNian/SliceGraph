#!/usr/bin/env python3
"""Verify that pre-computed CSVs reproduce the paper's headline numbers.

Run from the supplementary_code/ directory:

    python verify_paper_numbers.py

Each check prints the expected value (from the paper), the computed value
(from the CSV), and PASS/FAIL.  The script exits with code 0 if all
checks pass, 1 otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

TOLERANCE = 0.15  # allow rounding margin

passed = 0
failed = 0


def check(label: str, expected: float, actual: float, tol: float = TOLERANCE):
    global passed, failed
    ok = abs(actual - expected) <= tol
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"  [{status}] {label}: expected={expected}, got={actual:.4f}")


def section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ── RQ2 (§4.3): Representation ablation (Table 1) ────────────────────

section("RQ2 (§4.3) — Representation Ablation (Table 1)")

try:
    ra = pd.read_csv(RESULTS / "representation_ablation" / "repr_ablation_family_geometry.csv")

    # Table 1 values: multi-fam rate / mean correct families per model × representation
    TABLE1 = {
        # (model, pipeline): (pct_multi, mean_fam)
        ("deepseek_r1_8b", "canonical_jaccard"): (89.3, 5.14),
        ("qwen3_4b_think", "canonical_jaccard"): (86.2, 4.61),
        ("qwen3_4b_inst",  "canonical_jaccard"): (81.1, 4.21),
        ("deepseek_r1_8b", "cosine_knn"):        (88.1, 4.80),
        ("qwen3_4b_think", "cosine_knn"):        (85.5, 4.36),
        ("qwen3_4b_inst",  "cosine_knn"):        (79.6, 3.87),
        ("deepseek_r1_8b", "pca_50"):            (81.4, 3.38),
        ("qwen3_4b_think", "pca_50"):            (81.4, 3.33),
        ("qwen3_4b_inst",  "pca_50"):            (73.8, 3.00),
    }
    for (model, pipeline), (exp_pct, exp_fam) in TABLE1.items():
        row = ra[(ra["model"] == model) & (ra["pipeline"] == pipeline)]
        assert len(row) == 1, f"Missing {model}/{pipeline}"
        r = row.iloc[0]
        short = f"{model.split('_')[-1]}/{pipeline}"
        check(f"Table1 multi-fam {short}", exp_pct, r["pct_multi"], tol=0.15)
        check(f"Table1 mean-fam {short}", exp_fam, r["mean_fam"], tol=0.02)

    # MiniLM collapsed: 21 total valid cells, <=11 per model
    minilm = ra[ra["pipeline"] == "minilm_slice"]
    n_minilm_total = int(minilm["n"].sum())
    max_minilm_per_model = int(minilm["n"].max())
    check("MiniLM total valid cells", 21, n_minilm_total)
    print(f"  MiniLM max per model: {max_minilm_per_model} (should be <=11)")
    if max_minilm_per_model <= 11:
        passed += 1
        print(f"  [PASS] MiniLM max per model <= 11")
    else:
        failed += 1
        print(f"  [FAIL] MiniLM max per model <= 11")

except FileNotFoundError:
    print("  [SKIP] repr_ablation_family_geometry.csv not found")


# ── RQ3 (§4.4): Process families (pre-reward, Table 2) ───────────────

section("RQ3 (§4.4) — Process Families (pre-reward geometry, Table 2)")

pf_agg = pd.read_csv(RESULTS / "process_families" / "process_families_aggregate.csv")
overall = pf_agg[(pf_agg["model"] == "ALL") & (pf_agg["dataset"] == "ALL")]
assert len(overall) == 1, "Missing ALL/ALL row in process_families_aggregate"
o = overall.iloc[0]

# "85.5% of the 954 evaluable cells have >1 correct-only family"
# The paper's 85.5% / 954-cell headline is computed on the 3 primary
# models x non-code datasets only.
pf_prob = pd.read_csv(RESULTS / "process_families" / "process_families_problem_summary.csv")
primary_models = {"deepseek_r1_8b", "qwen3_4b_think", "qwen3_4b_inst"}
non_code = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
pf_primary = pf_prob[
    pf_prob["model"].isin(primary_models) & pf_prob["dataset"].isin(non_code)
]
multi_correct_pct = float((pf_primary["n_correct_only_families"] > 1).mean()) * 100
check("Multi-correct-family rate (3 primary, non-code)", 85.5, multi_correct_pct)

# Total evaluable cells for 3 primary models x non-code
n_evaluable = len(pf_primary)
check("N evaluable cells (3 primary, non-code)", 954, n_evaluable, tol=5)

# Aggregate-level stats (3 primary models, non-code only in released CSV)
check("Aggregate pct_multi_correct_families (ALL)", 85.5, o["pct_multi_correct_families"])
check("Mean correct families / cell (headline)", 4.66, o["mean_n_correct_families"], tol=0.02)
check("Mean all families / cell (diagnostic, not headline)", 6.49, o["mean_n_families"], tol=0.05)
check("Pct length_explains < 0.5 (ALL)", 55.3, o["pct_length_below_50"])


# ── RQ4 (§4.5): Multi-modal reward geometry ──────────────────────────

section("RQ4 (§4.5) — Multi-Modal Reward Geometry")

mm_prob = pd.read_csv(RESULTS / "multi_modal_reward" / "multi_modal_reward_per_problem.csv")

n_reward_evaluable = len(mm_prob)
check("N reward-evaluable cells", 479, n_reward_evaluable)

multi_core_pct = float(mm_prob["multi_core"].mean()) * 100
check("Multi-core rate (67.6%)", 67.6, multi_core_pct)

n_multi_core = int(mm_prob["multi_core"].sum())
check("N multi-core cells (324)", 324, n_multi_core)

multi_family_pct = float(mm_prob["multi_family"].mean()) * 100
check("Multi-family rate on reward-evaluable", 97.9, multi_family_pct)

# Specialization on multi-core cells
mc_cells = mm_prob[mm_prob["multi_core"] == 1]
spec_on_mc = float(mc_cells["specialization_score"].mean())
check("Specialization on multi-core cells (0.59)", 0.59, spec_on_mc, tol=0.02)

mean_n_comp = float(mm_prob["n_core_components"].mean())
check("Mean core components", 2.61, mean_n_comp, tol=0.05)


# ── RQ5 (§4.6): Family TV (headline dynamics claim) ──────────────────

section("RQ5 (§4.6) — Family TV")

rd_prob = pd.read_csv(RESULTS / "reward_dynamics" / "reward_dynamics_per_problem.csv")
tv = rd_prob["mean_family_tv"].dropna()
check("N cells with family TV (403)", 403, len(tv), tol=5)


# ── Validation: common-support TV ────────────────────────────────────

section("Validation — Common-Support TV (Appendix)")

try:
    cs = pd.read_csv(RESULTS / "validation" / "common_support_tv.csv")
    cs_ok = cs[cs["status"] == "ok"]
    full_above = float(cs_ok["family_tv_full_above_p95"].mean()) * 100
    common_above = float(cs_ok["family_tv_common_above_p95"].mean()) * 100
    check("Full TV > null p95 rate (80.9%)", 80.9, full_above)
    check("Common-support TV > null p95 rate (77.4%)", 77.4, common_above)
    cs_z_med = float(cs_ok["family_tv_common_null_z"].median())
    check("Common-support TV median null z (3.45)", 3.45, cs_z_med, tol=0.05)
    cs_shared = float(cs_ok["mean_shared_support_states"].median())
    check("Median shared typed states (7)", 7.0, cs_shared, tol=0.5)
except FileNotFoundError:
    print("  [SKIP] common_support_tv.csv not found")


# ── Validation: split-half fixed scaffold ────────────────────────────

section("Validation — Split-Half Fixed Scaffold (Appendix)")

try:
    sh = pd.read_csv(RESULTS / "validation" / "split_half_fixed_scaffold.csv")
    # The paper reports on the split-valid subset: cells where both
    # halves have >= 2 correct runs (n=779, 97.2% both-halves multi).
    sh_valid = sh[(sh["n_correct_a"] >= 2) & (sh["n_correct_b"] >= 2)]
    n_split_valid = len(sh_valid)
    check("N split-valid cells (779)", 779, n_split_valid, tol=5)
    both_multi = float(
        ((sh_valid["multi_a"] == 1) & (sh_valid["multi_b"] == 1)).mean()
    ) * 100
    check("Split-half both-halves multi-family (97.2%)", 97.2, both_multi)
except FileNotFoundError:
    print("  [SKIP] split_half_fixed_scaffold.csv not found")


# ── Validation: label-permutation reward null ────────────────────────

section("Validation — Label-Permutation Reward Null (Appendix)")

try:
    lp = pd.read_csv(RESULTS / "validation" / "label_permutation_reward_null.csv")
    real = lp[lp["kind"] == "real"]
    null = lp[lp["kind"] == "label_permutation"]
    real_mc = float(real["multi_core"].mean()) * 100
    null_mc = float(null["multi_core"].mean()) * 100
    check("Real multi-core rate", 67.6, real_mc)
    # Under label shuffle, multi-core should be HIGHER (noisier field)
    higher = null_mc > real_mc
    print(f"  Null multi-core rate: {null_mc:.1f}% "
          f"(should be > real {real_mc:.1f}%)")
    print(f"  [{'PASS' if higher else 'FAIL'}] "
          f"Null multi-core > real: {higher}")
    if higher:
        passed += 1
    else:
        failed += 1
except FileNotFoundError:
    print("  [SKIP] label_permutation_reward_null.csv not found")


# ── Representation ablation — coverage loss ──────────────────────────

section("Representation Ablation — Coverage Loss (§4.5)")

try:
    fa = pd.read_csv(RESULTS / "representation_ablation" / "family_ablation.csv")
    mean_max_loss = float(fa["max_coverage_loss"].mean())
    check("Mean max coverage loss", 0.283, mean_max_loss, tol=0.01)
    print(f"  N problems with >=2 correct families: {len(fa)}")
except FileNotFoundError:
    print("  [SKIP] family_ablation.csv not found")


# ── Appendix-only diagnostics (not main-text headline claims) ────────

section("Appendix Diagnostics — Dynamics Effect Sizes (non-headline)")

es = pd.read_csv(RESULTS / "reward_dynamics" / "reward_dynamics_effect_sizes.csv")
print("  NOTE: These are case-level atlas readouts reported in the appendix,")
print("  not standalone population claims (see appendix text).")
for _, row in es.iterrows():
    metric = row["metric"]
    d = row["oriented_d"]
    n = row["n_problems"]
    lo = row["boot_ci_low"]
    hi = row["boot_ci_high"]
    print(f"  {metric}: oriented_d={d:.4f}, n={int(n)}, "
          f"95% CI=[{lo:.4f}, {hi:.4f}]")

# Sanity: all four CIs should exclude zero
all_sig = all(es["boot_ci_low"] > 0)
print(f"  [{'PASS' if all_sig else 'FAIL'}] All 95% CIs exclude zero: {all_sig}")
if all_sig:
    passed += 1
else:
    failed += 1


# ── Summary ──────────────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f"  SUMMARY: {passed} passed, {failed} failed")
print(f"{'='*60}")

sys.exit(0 if failed == 0 else 1)
