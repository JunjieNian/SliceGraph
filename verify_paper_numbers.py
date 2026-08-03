#!/usr/bin/env python3
"""Verify that the pre-computed CSVs reproduce the paper's reported numbers.

Run from the repository root:

    python verify_paper_numbers.py            # all checks
    python verify_paper_numbers.py --section rq3

Each check prints the expected value (from the paper), the computed value
(from the CSV), and PASS/FAIL.  The script exits with code 0 if all checks
pass, 1 otherwise.

Coverage is documented claim-by-claim in REPRODUCIBILITY.md, including the
numbers that need the activation caches (not redistributable).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

TOLERANCE = 0.15  # allow rounding margin on percentages

NON_CODE = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
PRIMARY_MODELS = {"deepseek_r1_8b", "qwen3_4b_think", "qwen3_4b_inst"}

passed = 0
failed = 0
skipped = 0
_current_section = ""


def check(label: str, expected: float, actual: float, tol: float = TOLERANCE):
    global passed, failed
    ok = abs(actual - expected) <= tol
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"  [{status}] {label}: expected={expected}, got={actual:.4f}")


def check_bool(label: str, ok: bool):
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def note(msg: str):
    print(f"  [note] {msg}")


def skip(msg: str):
    global skipped
    skipped += 1
    print(f"  [SKIP] {msg}")


def section(title: str):
    print(f"\n{'='*68}")
    print(f"  {title}")
    print(f"{'='*68}")


def load(*parts: str) -> pd.DataFrame | None:
    path = RESULTS.joinpath(*parts)
    if not path.exists():
        skip(f"{path.relative_to(HERE)} not found")
        return None
    return pd.read_csv(path)


def pairwise_isomer_rate(correct_family_sizes_json: str) -> float | None:
    """Definition-1 pairwise rate from a cell's correct-only family sizes."""
    try:
        sizes = json.loads(correct_family_sizes_json)
    except (json.JSONDecodeError, TypeError):
        return None
    sizes = [s for s in sizes if s > 0]
    n = sum(sizes)
    if n < 2:
        return None
    same = sum(s * (s - 1) for s in sizes)
    return 1.0 - same / (n * (n - 1))


# ═════════════════════════════════════════════════════════════════════
# §4.1 / Appendix A.1  Corpus and count ledger
# ═════════════════════════════════════════════════════════════════════
def sec_setup():
    section("§4.1 + App. A.1 — Corpus and count ledger")
    pf = load("process_families", "process_families_problem_summary.csv")
    if pf is None:
        return
    primary = pf[pf["model"].isin(PRIMARY_MODELS) & pf["dataset"].isin(NON_CODE)]
    check("Problem-model cells (954)", 954, len(primary), tol=0)
    check("Unique benchmark problems (318)", 318,
          primary.groupby(["dataset", "problem_id"]).ngroups, tol=0)
    check("Primary models (3)", 3, primary["model"].nunique(), tol=0)
    check("Non-code datasets (5)", 5, primary["dataset"].nunique(), tol=0)
    check("Graph-valid analysed rows (60,622)", 60622,
          int(primary["n_runs"].sum()), tol=0)
    note("61,052 sampled runs / 4 dropped cache records are properties of the "
         "generation caches, not of these tables (see REPRODUCIBILITY.md).")


# ═════════════════════════════════════════════════════════════════════
# §4.3  RQ2 — representation ablation (Table 1, Table 6)
# ═════════════════════════════════════════════════════════════════════
def sec_rq2():
    section("§4.3 — RQ2 Representation Ablation (Table 1 / App. Table 6)")
    ra = load("representation_ablation", "repr_ablation_family_geometry.csv")
    if ra is None:
        return

    TABLE = {
        # (model, pipeline): (pct_multi, mean_fam)
        ("deepseek_r1_8b", "canonical_jaccard"): (89.3, 5.14),
        ("qwen3_4b_think", "canonical_jaccard"): (86.2, 4.61),
        ("qwen3_4b_inst",  "canonical_jaccard"): (81.1, 4.21),
        ("deepseek_r1_8b", "cosine_knn"):        (88.1, 4.80),
        ("qwen3_4b_think", "cosine_knn"):        (85.5, 4.36),
        ("qwen3_4b_inst",  "cosine_knn"):        (79.6, 3.87),
        ("deepseek_r1_8b", "overlap_knn"):       (87.7, 4.77),
        ("qwen3_4b_think", "overlap_knn"):       (85.5, 4.36),
        ("qwen3_4b_inst",  "overlap_knn"):       (79.6, 3.87),
        ("deepseek_r1_8b", "pca_50"):            (81.4, 3.38),
        ("qwen3_4b_think", "pca_50"):            (81.4, 3.33),
        ("qwen3_4b_inst",  "pca_50"):            (73.8, 3.00),
        ("deepseek_r1_8b", "pca_10"):            (84.9, 3.45),
        ("qwen3_4b_think", "pca_10"):            (81.6, 3.40),
        ("qwen3_4b_inst",  "pca_10"):            (73.5, 2.96),
        ("deepseek_r1_8b", "pca_2"):             (83.3, 3.65),
        ("qwen3_4b_think", "pca_2"):             (82.1, 3.76),
        ("qwen3_4b_inst",  "pca_2"):             (74.1, 3.52),
    }
    for (model, pipeline), (exp_pct, exp_fam) in TABLE.items():
        row = ra[(ra["model"] == model) & (ra["pipeline"] == pipeline)]
        if len(row) != 1:
            check_bool(f"Table1 row present {model}/{pipeline}", False)
            continue
        r = row.iloc[0]
        short = f"{model.split('_')[-1]}/{pipeline}"
        check(f"multi-fam {short}", exp_pct, r["pct_multi"], tol=0.15)
        check(f"mean-fam {short}", exp_fam, r["mean_fam"], tol=0.02)

    minilm = ra[ra["pipeline"] == "minilm_slice"]
    check("MiniLM total valid cells (21)", 21, int(minilm["n"].sum()), tol=0)
    check_bool("MiniLM <= 11 valid cells per model",
               int(minilm["n"].max()) <= 11)


# ═════════════════════════════════════════════════════════════════════
# §4.4  RQ3 — process families and route isomerism
# ═════════════════════════════════════════════════════════════════════
def sec_rq3():
    section("§4.4 — RQ3 Route Multiplicity (Table 2, Fig. 4a)")
    pf = load("process_families", "process_families_problem_summary.csv")
    agg = load("process_families", "process_families_aggregate.csv")
    if pf is None or agg is None:
        return
    primary = pf[pf["model"].isin(PRIMARY_MODELS)
                 & pf["dataset"].isin(NON_CODE)].copy()

    check("Multi-correct-family rate (85.5%)", 85.5,
          float((primary["n_correct_only_families"] > 1).mean()) * 100)
    check("N evaluable cells (954)", 954, len(primary), tol=0)

    o = agg[(agg["model"] == "ALL") & (agg["dataset"] == "ALL")].iloc[0]
    check("Aggregate pct_multi_correct_families", 85.5,
          o["pct_multi_correct_families"])
    check("Mean correct families / cell (4.66)", 4.66,
          o["mean_n_correct_families"], tol=0.02)
    check("Mean all families / cell (6.49, diagnostic)", 6.49,
          o["mean_n_families"], tol=0.05)
    check("Pct length_explains < 0.5 (55.3)", 55.3, o["pct_length_below_50"])
    check("Length-variance ratio (0.460)", 0.460,
          o["mean_length_explains"], tol=0.005)
    check("Mean modularity (0.335)", 0.335, o["mean_modularity"], tol=0.005)

    # ── Pairwise isomer rate: the 76.6% headline ────────────────────
    primary["isomer_rate"] = primary["correct_family_sizes"].apply(
        pairwise_isomer_rate)
    rates = primary["isomer_rate"].dropna()
    check("Isomer-eligible cells (834)", 834, len(rates), tol=0)
    check("Pairwise isomer rate (76.6%)", 76.6, float(rates.mean()) * 100)
    check("Median pairwise isomer rate (79.6%)", 79.6,
          float(rates.median()) * 100, tol=0.2)

    # Problem-clustered bootstrap CI (B=1000, seed 0) -> [75.6, 77.5]
    rng = np.random.RandomState(0)
    clusters = primary.dropna(subset=["isomer_rate"]).groupby(
        ["dataset", "problem_id"])["isomer_rate"].apply(list)
    cluster_vals = list(clusters.values)
    boot = []
    for _ in range(1000):
        idx = rng.randint(0, len(cluster_vals), len(cluster_vals))
        pool = [v for i in idx for v in cluster_vals[i]]
        boot.append(np.mean(pool))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    check("Bootstrap CI low (75.6)", 75.6, lo * 100, tol=0.35)
    check("Bootstrap CI high (77.5)", 77.5, hi * 100, tol=0.35)

    # ── Table 2: per model x dataset ────────────────────────────────
    TABLE2 = {
        ("deepseek_r1_8b", "aime24"): (86.7, 4.87),
        ("deepseek_r1_8b", "aime25"): (86.7, 4.80),
        ("deepseek_r1_8b", "brumo25"): (86.7, 4.57),
        ("deepseek_r1_8b", "gpqa"):    (92.4, 5.50),
        ("deepseek_r1_8b", "hmmt25"):  (76.7, 3.97),
        ("qwen3_4b_think", "aime24"): (93.3, 5.07),
        ("qwen3_4b_think", "aime25"): (86.7, 5.10),
        ("qwen3_4b_think", "brumo25"): (96.7, 4.77),
        ("qwen3_4b_think", "gpqa"):    (85.9, 4.60),
        ("qwen3_4b_think", "hmmt25"):  (70.0, 3.57),
        ("qwen3_4b_inst", "aime24"): (83.3, 4.20),
        ("qwen3_4b_inst", "aime25"): (70.0, 3.43),
        ("qwen3_4b_inst", "brumo25"): (76.7, 3.70),
        ("qwen3_4b_inst", "gpqa"):    (87.9, 4.72),
        ("qwen3_4b_inst", "hmmt25"):  (50.0, 2.17),
    }
    for (model, ds), (exp_pct, exp_fam) in TABLE2.items():
        row = agg[(agg["model"] == model) & (agg["dataset"] == ds)]
        if len(row) != 1:
            check_bool(f"Table2 row {model}/{ds}", False)
            continue
        r = row.iloc[0]
        check(f"Table2 {model.split('_')[-1]}/{ds} multi-fam", exp_pct,
              r["pct_multi_correct_families"])
        check(f"Table2 {model.split('_')[-1]}/{ds} mean-fam", exp_fam,
              r["mean_n_correct_families"], tol=0.02)


# ═════════════════════════════════════════════════════════════════════
# §4.5  RQ4 — value landscape (Table 3, Table 8)
# ═════════════════════════════════════════════════════════════════════
def sec_rq4():
    section("§4.5 — RQ4 Value Landscape (Table 3 / App. Table 8)")
    mm = load("multi_modal_reward", "multi_modal_reward_per_problem.csv")
    fam = load("multi_modal_reward", "multi_modal_reward_per_family.csv")
    fa = load("representation_ablation", "family_ablation.csv")
    if mm is None:
        return

    check("N reward-evaluable cells (479)", 479, len(mm), tol=0)
    check("Multi-core rate (67.6%)", 67.6, float(mm["multi_core"].mean()) * 100)
    check("N multi-core cells (324)", 324, int(mm["multi_core"].sum()), tol=0)
    check("Multi-family rate on reward-evaluable (97.9%)", 97.9,
          float(mm["multi_family"].mean()) * 100)
    check("Mean / median core components (2.61 / 2)", 2.61,
          float(mm["n_core_components"].mean()), tol=0.05)
    check("Median core components (2)", 2.0,
          float(mm["n_core_components"].median()), tol=0)

    mc = mm[mm["multi_core"] == 1]
    check("Specialization on multi-core cells (0.59)", 0.59,
          float(mc["specialization_score"].mean()), tol=0.02)
    check("2nd/1st core size ratio (0.54)", 0.54,
          float(mc["component_size_ratio_top2"].mean()), tol=0.01)

    ra = mm["n_correct_families"].rank()
    rb = mm["n_core_components"].rank()
    check("Spearman(#families, #components) (0.08)", 0.08,
          float(np.corrcoef(ra, rb)[0, 1]), tol=0.01)

    if fam is not None:
        check("Family fields (2,094)", 2094, len(fam), tol=0)
        check("Family / pooled-global field-max (1.55x)", 1.55,
              float(fam["field_max_vs_global"].mean()), tol=0.01)
        check("Jaccard(family core, global core) (0.17)", 0.17,
              float(fam["jaccard_with_global_core"].mean()), tol=0.005)

    if fa is not None:
        check("Multi-family cells for coverage loss (816)", 816, len(fa), tol=0)
        check("Coverage loss > 10% (94.5%)", 94.5,
              float((fa["max_coverage_loss"] > 0.10).mean()) * 100)
        check("Mean max coverage loss (0.283)", 0.283,
              float(fa["max_coverage_loss"].mean()), tol=0.01)

    # ── App. Table 9: per-model block-type localisation ──────────────
    BLOCK_TYPE = {
        "inst":  ("shared_trunk", 0.138),
        "r1_8b": ("answer_basin", 0.252),
        "think": ("answer_basin", 0.236),
        "llama": ("answer_basin", 0.123),
    }
    for tag, (dominant, expected) in BLOCK_TYPE.items():
        df = load("reward_field", f"block_type_summary_{tag}.csv")
        if df is None:
            continue
        df = df.set_index("block_type")
        check(f"Table9 {tag} {dominant} field", expected,
              float(df.loc[dominant, "mean_propagated_reward"]), tol=0.001)
        check_bool(f"Table9 {tag}: {dominant} is the dominant block type",
                   df["mean_propagated_reward"].idxmax() == dominant)


# ═════════════════════════════════════════════════════════════════════
# §4.6  RQ5 — family-specific dynamics (Table 10, Table 11)
# ═════════════════════════════════════════════════════════════════════
def sec_rq5():
    section("§4.6 — RQ5 Family TV (App. Tables 10-11)")
    tv = load("validation", "family_tv_null.csv")
    cs = load("validation", "common_support_tv.csv")
    mm = load("multi_modal_reward", "multi_modal_reward_per_problem.csv")

    if tv is not None:
        tvv = tv.dropna(subset=["family_tv_real"])
        check("Core-eligible multi-family cells (403)", 403, len(tvv), tol=0)
        check("Median family pairwise kernel TV (0.137)", 0.137,
              float(tvv["family_tv_real"].median()), tol=0.002)
        check("Mean family TV (0.135)", 0.135,
              float(tvv["family_tv_real"].mean()), tol=0.002)
        check("Cells with real TV > null p95 (80.9%)", 80.9,
              float(tvv["family_tv_above_p95"].mean()) * 100)
        check("Median null z (3.14)", 3.14,
              float(tvv["family_tv_null_z"].median()), tol=0.02)
        if mm is not None:
            merged = tvv.merge(
                mm[["model", "dataset", "problem_id", "specialization_score"]],
                on=["model", "dataset", "problem_id"], how="inner").dropna(
                subset=["specialization_score"])
            check("Corr(family-TV, static specialization) (-0.07)", -0.07,
                  float(np.corrcoef(merged["family_tv_real"],
                                    merged["specialization_score"])[0, 1]),
                  tol=0.01)

    if cs is not None:
        ok = cs[cs["status"] == "ok"]
        check("Eligible cells, common support (403)", 403, len(ok), tol=0)
        check("Median common-support TV (0.206)", 0.206,
              float(ok["family_tv_common_real"].median()), tol=0.002)
        check("Median common-support null p95 (0.183)", 0.183,
              float(ok["family_tv_common_null_p95"].median()), tol=0.002)
        check("Full TV > null p95 rate (80.9%)", 80.9,
              float(ok["family_tv_full_above_p95"].mean()) * 100)
        check("Common-support TV > null p95 (77.4%)", 77.4,
              float(ok["family_tv_common_above_p95"].mean()) * 100)
        check("Median common-support null z (3.45)", 3.45,
              float(ok["family_tv_common_null_z"].median()), tol=0.05)
        check("Median shared typed states (7)", 7.0,
              float(ok["mean_shared_support_states"].median()), tol=0.5)


# ═════════════════════════════════════════════════════════════════════
# Appendix B  Robustness
# ═════════════════════════════════════════════════════════════════════
def sec_robustness():
    section("App. B — Sampling and Construction Robustness")

    # ── B.3 split-half (fixed scaffold) ─────────────────────────────
    sh = load("validation", "split_half_fixed_scaffold.csv")
    if sh is not None:
        v = sh[(sh["n_correct_a"] >= 2) & (sh["n_correct_b"] >= 2)]
        check("Split-valid cells (779)", 779, len(v), tol=0)
        check("Both halves multi-family (97.2%)", 97.2,
              float(((v["multi_a"] == 1) & (v["multi_b"] == 1)).mean()) * 100)
        check("Full-cell multi-family on split-valid (99.7%)", 99.7,
              float(v["multi_full"].mean()) * 100)
        check("Mean abs half family-count diff (1.12)", 1.12,
              float(v["abs_fam_diff_halves"].mean()), tol=0.02)
        check("Half-A pairwise isomer rate (75.1%)", 75.1,
              float(v["pair_rate_a"].mean()) * 100)
        check("Half-B pairwise isomer rate (75.7%)", 75.7,
              float(v["pair_rate_b"].mean()) * 100)
        check("Median abs half pair-rate diff (5.1 pts)", 5.1,
              float(v["abs_pair_rate_diff_halves"].median()) * 100, tol=0.2)

    # ── B.4 held-out atlas ──────────────────────────────────────────
    ho = load("robustness", "heldout_atlas_summary.csv")
    if ho is not None:
        check("Held-out: models covered (3)", 3, len(ho), tol=0)
        check("Block coverage test->train (95.5%)", 95.5,
              float(ho["mean_block_coverage"].mean()) * 100)
        check("Held-out multi-family (91.0%)", 91.0,
              float(ho["held_multi_family_pct"].mean()))
        check("Held-out pairwise isomer rate (60.1%)", 60.1,
              float(ho["mean_held_iso_rate"].mean()) * 100)
        check("Full-sample isomer rate on same cells (77.8%)", 77.8,
              float(ho["mean_full_iso_rate"].mean()) * 100)
        raw = load("robustness", "heldout_atlas_raw.csv")
        if raw is not None:
            n_cells = raw.groupby(["model", "dataset", "problem_id"]).ngroups
            per_cell = raw.groupby(["model", "dataset", "problem_id"]).size()
            check("Held-out splits per cell (R=5, modal)", 5.0,
                  float(per_cell.mode().iloc[0]), tol=0)
            note(f"App. B.4 says the held-out check ran over '834 canonical "
                 f"primary cells with >=4 correct runs'; the exported table "
                 f"covers {n_cells} cells.  834 is the >=2-correct-run "
                 f"(isomer-eligible) count; the >=4-correct-run count is "
                 f"{n_cells}.")
            note(f"NMI: paper says '0.24 median'; artifact gives "
                 f"median={raw['nmi'].median():.3f}, "
                 f"mean-of-model-means={ho['mean_nmi'].mean():.3f}. "
                 f"The 0.24 matches the mean, not the median.")

    # ── B.5 correct-run controlled isomer rate ──────────────────────
    ci = load("robustness", "controlled_isomer_rate_summary.csv")
    if ci is not None:
        EXPECT = {4: (58.2, 82.1, 2.3), 8: (69.6, 99.7, 3.3),
                  16: (75.2, 100.0, 4.4)}
        for m, (iso, multi, nfam) in EXPECT.items():
            g = ci[ci["m"] == m]
            check(f"m={m} mean isomer rate", iso,
                  float(g["mean_isomer_rate"].mean()) * 100)
            check(f"m={m} multi-family %", multi,
                  float(g["multi_family_pct"].mean()))
            check(f"m={m} mean families", nfam,
                  float(g["mean_n_families"].mean()), tol=0.05)

    # ── B.6 family-construction sensitivity ─────────────────────────
    hm = load("robustness", "family_sensitivity_heatmap_isomer_rate.csv")
    if hm is not None:
        hm = hm.set_index("resolution")
        TABLE = {
            (0.5, "0.025"): 0.247, (0.5, "0.05"): 0.365, (0.5, "0.1"): 0.552,
            (1.0, "0.025"): 0.744, (1.0, "0.05"): 0.766, (1.0, "0.1"): 0.793,
            (1.5, "0.025"): 0.857, (1.5, "0.05"): 0.865, (1.5, "0.1"): 0.868,
            (2.0, "0.025"): 0.917, (2.0, "0.05"): 0.915, (2.0, "0.1"): 0.913,
        }
        for (rho, tau), expected in TABLE.items():
            check(f"sweep rho={rho}, tau={tau}", expected,
                  float(hm.loc[rho, tau]), tol=0.002)
    hmf = load("robustness", "family_sensitivity_heatmap_multi_family_pct.csv")
    if hmf is not None:
        hmf = hmf.set_index("resolution")
        check_bool("Multi-family rate > 96% for all tau at rho=1.0",
                   bool((hmf.loc[1.0] > 96.0).all()))
    wm = load("robustness", "family_sensitivity_weight_mode.csv")
    if wm is not None:
        full = float(wm[wm["weight_mode"] == "full_cell"]["mean_isomer_rate"].iloc[0])
        corr = float(wm[wm["weight_mode"] == "correct_only"]["mean_isomer_rate"].iloc[0])
        check("Full-cell weights isomer rate (76.6%)", 76.6, full * 100)
        check("Correct-only weights isomer rate (73.2%)", 73.2, corr * 100)
        check("Weight-mode gap (3.4 pts)", 3.4, (full - corr) * 100, tol=0.1)

    # ── B.1 bridge-vs-cycle convention ──────────────────────────────
    bp = load("robustness", "bridge_policy_problem_comparison.csv")
    if bp is not None:
        bp = bp[bp["dataset"].isin(NON_CODE)]
        for policy, exp_pct, exp_fam, exp_len in [
            ("non_trivial_only", 85.5, 4.66, 0.460),
            ("include_trivial", 86.8, 11.27, 0.697),
        ]:
            g = bp[bp["policy"] == policy]
            check(f"{policy}: multi-family %", exp_pct,
                  float((g["n_correct_only_families"] > 1).mean()) * 100)
            check(f"{policy}: mean correct families", exp_fam,
                  float(g["n_correct_only_families"].mean()), tol=0.02)
            check(f"{policy}: length-variance ratio", exp_len,
                  float(g["length_explains_ratio"].mean()), tol=0.005)
    mb = load("robustness", "min_bcc_size_sweep.csv")
    if mb is not None:
        mb = mb.set_index("min_bcc_size")
        check("Mean blocks at m=2 (575.2)", 575.2,
              float(mb.loc[2, "mean_blocks_kept"]), tol=0.1)
        check("Mean blocks at m=3 (49.5)", 49.5,
              float(mb.loc[3, "mean_blocks_kept"]), tol=0.1)

    # ── B.1 run-number sufficiency ──────────────────────────────────
    rn = load("robustness", "run_number_sufficiency_families_by_n.csv")
    if rn is not None:
        rn = rn.set_index("n")
        check("N=64 retains 95.0% of N=256 family coverage", 95.0,
              float(rn.loc[64, "mean_coverage"]) * 100)
        check_bool("Family counts still growing from N=64 to N=256",
                   float(rn.loc[256, "mean_n_correct_families"])
                   > float(rn.loc[64, "mean_n_correct_families"]))

    # ── B.7 isomer-discovery curves (Fig. 7) ────────────────────────
    dc = load("robustness", "isomer_discovery_curves.csv")
    if dc is not None:
        by_n = dc.groupby("N")[["n_families", "n_cores", "block_coverage"]].mean()
        check("Block coverage at N=64 (1.0 by construction)", 1.0,
              float(by_n.loc[64, "block_coverage"]), tol=0.001)
        check_bool("Block coverage near-saturated at N=32 (>0.85)",
                   float(by_n.loc[32, "block_coverage"]) > 0.85)
        check_bool("Family count still growing N=32 -> N=64",
                   float(by_n.loc[64, "n_families"])
                   > float(by_n.loc[32, "n_families"]))
        check_bool("Core count still growing N=32 -> N=64",
                   float(by_n.loc[64, "n_cores"])
                   > float(by_n.loc[32, "n_cores"]))

    # ── B.2 role-threshold OAT sweep ────────────────────────────────
    rt = load("robustness", "role_threshold_config_validity.csv")
    if rt is not None:
        check("Role-threshold configs incl. default (46)", 46, len(rt), tol=0)
    rts = load("robustness", "role_threshold_robustness_summary.csv")
    if rts is not None:
        check("Non-degenerate role configs (19)", 19,
              float(rts["n_nondegenerate_configs"].iloc[0]), tol=0)
        check_bool("Sign stability 1.0 across non-degenerate configs",
                   bool((rts["sign_stability_rate"] == 1.0).all()))

    # ── B.8 family-detection algorithm robustness ───────────────────
    algo = load("robustness", "family_detection_algo_comparison.csv")
    if algo is not None:
        a = algo.set_index("community_algo")
        check("Louvain multi-family % (85.5)", 85.5,
              float(a.loc["louvain", "pct_multi_correct"]))
        check("Greedy-modularity multi-family % (85.5, same direction "
              "and magnitude)", 85.5,
              float(a.loc["greedy_modularity", "pct_multi_correct"]))
        check("Greedy-modularity mean correct families (~4.66)", 4.66,
              float(a.loc["greedy_modularity", "mean_n_correct_families"]),
              tol=0.03)
        check_bool("Label propagation collapses the partition (App. C.1)",
                   float(a.loc["label_propagation", "mean_n_correct_families"])
                   < 2.0)

    # ── B.2 reward-field alpha / core-quantile sweep ────────────────
    for tag in ("r1_8b", "think", "inst"):
        rf = load("validation", f"reward_field_alpha_q_robustness_{tag}.csv")
        if rf is None:
            continue
        piv = rf.pivot_table(index="config_label", columns="metric",
                             values="oriented_d")
        base = piv.loc["primary"]
        variants = piv.drop(index="primary")
        check_bool(
            f"alpha/q sweep {tag}: every non-canonical variant has >= "
            f"canonical separation (canonical is conservative)",
            bool((variants >= base - 1e-9).all().all()))

    # ── B.1 (sep_up, k, mutual) sweep ───────────────────────────────
    knn = load("robustness", "knn_param_sensitivity_grid.csv")
    if knn is not None:
        n_cfg = knn.groupby(["sep_up", "k", "mutual"]).ngroups
        check("Graph-config sweep size (30)", 30, n_cfg, tol=0)


# ═════════════════════════════════════════════════════════════════════
# Appendix C  Null controls
# ═════════════════════════════════════════════════════════════════════
def sec_nulls():
    section("App. C — Null Controls")

    mn = load("validation", "modularity_null_per_problem.csv")
    if mn is not None:
        check("Modularity-null cells (954)", 954, len(mn), tol=0)
        check("Median modularity null z (35.54)", 35.54,
              float(mn["z_score"].median()), tol=0.05)
        check("Observed modularity (0.335)", 0.335,
              float(mn["modularity_observed"].mean()), tol=0.005)
        check("Cells exceeding null p95 (99.69%)", 99.69,
              float(mn["exceeds_p95"].mean()) * 100, tol=0.05)

    lp = load("validation", "label_permutation_reward_null.csv")
    if lp is not None:
        real = lp[lp["kind"] == "real"]
        null = lp[lp["kind"] == "label_permutation"].copy()
        check("Real multi-core rate (67.6%)", 67.6,
              float(real["multi_core"].mean()) * 100)
        check("Label-perm multi-core rate (85.4%)", 85.4,
              float(null["multi_core"].mean()) * 100)
        by_shuffle = null.groupby("shuffle_id")["multi_core"].mean() * 100
        check("Label-perm multi-core p5 (83.3)", 83.3,
              float(by_shuffle.quantile(0.05)), tol=0.3)
        check("Label-perm multi-core p95 (88.1)", 88.1,
              float(by_shuffle.quantile(0.95)), tol=0.3)

        real_mc = set(map(tuple, real.loc[real["multi_core"] == 1,
                                          ["model", "dataset", "problem_id"]].values))
        keys = list(map(tuple, null[["model", "dataset", "problem_id"]].values))
        null["real_mc"] = [k in real_mc for k in keys]
        check("Label-perm specialization on real multi-core cells (0.74)", 0.74,
              float(null.loc[null["real_mc"], "specialization"].mean()),
              tol=0.01)
        check("Real specialization on real multi-core cells (0.59)", 0.59,
              float(real.loc[real["multi_core"] == 1, "specialization"].mean()),
              tol=0.01)
        check_bool("Label shuffle inflates multi-core rate (one-sided null "
                   "is invalid, as stated in App. C)",
                   float(null["multi_core"].mean())
                   > float(real["multi_core"].mean()))

    gn = load("validation", "dynamics_graph_null_effect.csv")
    if gn is not None:
        variants = set(gn["graph_variant"])
        check_bool("Graph-null ledger has the rewire + shuffle variants",
                   {"original", "rewire_deg_type_preserving",
                    "run_order_shuffle"} <= variants)
        orig = gn[(gn["graph_variant"] == "original")
                  & (gn["metric"] == "committor_dp")]["oriented_d"].iloc[0]
        rew = gn[(gn["graph_variant"] == "rewire_deg_type_preserving")
                 & (gn["metric"] == "return_prob_3step")]["oriented_d"].iloc[0]
        check_bool("Block-type-preserving rewire drops the return effect to ~0",
                   abs(float(rew)) < 0.05 < abs(float(orig)))


# ═════════════════════════════════════════════════════════════════════
# Appendix D  Cross-model replications
# ═════════════════════════════════════════════════════════════════════
def sec_replication():
    section("App. D — Cross-Model Replications (Tables 12-14, Table 7)")

    SPECS = {
        "Llama-8B": dict(
            model="deepseek_r1_distill_llama_8b",
            fam="llama_process_families_problem_summary.csv",
            mm="llama_multi_modal_reward_per_problem.csv",
            mmf="llama_multi_modal_reward_per_family.csv",
            dyn="llama_reward_dynamics_per_problem.csv",
            cells=258, multi_fam=78.3, mean_fam=3.98, len_var=0.469,
            n_reward=194, multi_core=78.4, spec=0.597, field_max=1.46, tv=0.127,
        ),
        "Qwen3-32B": dict(
            model="qwen3_32b",
            fam="qwen3_32b_process_families_problem_summary.csv",
            mm="qwen3_32b_multi_modal_reward_per_problem.csv",
            mmf="qwen3_32b_multi_modal_reward_per_family.csv",
            dyn="qwen3_32b_reward_dynamics_per_problem.csv",
            cells=318, multi_fam=89.6, mean_fam=4.64, len_var=0.440,
            n_reward=147, multi_core=75.5, spec=0.52, field_max=1.60, tv=0.143,
        ),
        "Q2.5-72B": dict(
            model="qwen25_math_72b",
            fam="qwen72b_process_families_problem_summary.csv",
            mm="qwen72b_multi_modal_reward_per_problem.csv",
            mmf="qwen72b_multi_modal_reward_per_family.csv",
            dyn="qwen72b_reward_dynamics_per_problem.csv",
            cells=318, multi_fam=67.3, mean_fam=3.18, len_var=0.484,
            n_reward=189, multi_core=42.9, spec=0.738, field_max=1.57, tv=0.117,
        ),
    }

    for name, s in SPECS.items():
        print(f"\n  --- {name} ---")
        fam = load("replication", s["fam"])
        if fam is not None:
            fam = fam[(fam["model"] == s["model"])
                      & fam["dataset"].isin(NON_CODE)]
            check(f"{name}: cells", s["cells"], len(fam), tol=0)
            check(f"{name}: multi-correct-family %", s["multi_fam"],
                  float((fam["n_correct_only_families"] > 1).mean()) * 100)
            check(f"{name}: mean correct families", s["mean_fam"],
                  float(fam["n_correct_only_families"].mean()), tol=0.02)
            check(f"{name}: length-variance ratio", s["len_var"],
                  float(fam["length_explains_ratio"].mean()), tol=0.005)
        mm = load("replication", s["mm"])
        if mm is not None:
            check(f"{name}: reward-evaluable cells", s["n_reward"], len(mm),
                  tol=0)
            check(f"{name}: multi-core %", s["multi_core"],
                  float(mm["multi_core"].mean()) * 100)
            check(f"{name}: specialization on multi-core", s["spec"],
                  float(mm.loc[mm["multi_core"] == 1,
                               "specialization_score"].mean()), tol=0.01)
        mmf = load("replication", s["mmf"])
        if mmf is not None:
            check(f"{name}: family / pooled-global field-max", s["field_max"],
                  float(mmf["field_max_vs_global"].mean()), tol=0.01)
        dyn = load("replication", s["dyn"])
        if dyn is not None:
            check(f"{name}: mean family-TV", s["tv"],
                  float(dyn["mean_family_tv"].dropna().mean()), tol=0.002)

    # Llama family-TV null (78.3% of 152 cells)
    ltv = load("replication", "llama_family_tv_null.csv")
    if ltv is not None:
        ltv = ltv.dropna(subset=["family_tv_above_p95"])
        check("Llama-8B: family-TV cells (152)", 152, len(ltv), tol=0)
        check("Llama-8B: family-TV > null p95 (78.3%)", 78.3,
              float(ltv["family_tv_above_p95"].mean()) * 100)

    # 72B GPQA-only multi-family rate (86.4%) — Table 7 / App. D.1
    q72 = load("replication", "qwen72b_process_families_aggregate.csv")
    if q72 is not None:
        row = q72[(q72["model"] == "qwen25_math_72b") & (q72["dataset"] == "gpqa")]
        if len(row) == 1:
            check("Q2.5-72B GPQA multi-family (86.4%)", 86.4,
                  float(row.iloc[0]["pct_multi_correct_families"]))

    # Table 7 (full model x dataset breakdown) — replication rows
    TABLE7 = {
        ("llama_process_families_aggregate.csv",
         "deepseek_r1_distill_llama_8b"): {
            "aime24": (76.7, 4.80), "aime25": (53.3, 3.10), "gpqa": (82.3, 3.98)},
        ("qwen3_32b_process_families_aggregate.csv", "qwen3_32b"): {
            "aime24": (93.3, 5.17), "aime25": (90.0, 4.93),
            "brumo25": (96.7, 4.80), "gpqa": (88.4, 4.56),
            "hmmt25": (86.7, 4.17)},
        ("qwen72b_process_families_aggregate.csv", "qwen25_math_72b"): {
            "aime24": (46.7, 1.93), "aime25": (36.7, 1.33),
            "brumo25": (46.7, 2.40), "gpqa": (86.4, 4.18),
            "hmmt25": (13.3, 0.47)},
    }
    print()
    for (fname, model), rows in TABLE7.items():
        agg = load("replication", fname)
        if agg is None:
            continue
        for ds, (exp_pct, exp_fam) in rows.items():
            row = agg[(agg["model"] == model) & (agg["dataset"] == ds)]
            if len(row) != 1:
                check_bool(f"Table7 row {model}/{ds}", False)
                continue
            check(f"Table7 {model[:12]}/{ds} multi-fam", exp_pct,
                  float(row.iloc[0]["pct_multi_correct_families"]))
            check(f"Table7 {model[:12]}/{ds} mean-fam", exp_fam,
                  float(row.iloc[0]["mean_n_correct_families"]), tol=0.02)


# ═════════════════════════════════════════════════════════════════════
# Appendix C.8  Worked route report (GPQA-71)
# ═════════════════════════════════════════════════════════════════════
def sec_route_report():
    section("App. C.8 — Worked Route Report (GPQA-71, Inst)")
    rr = load("route_report", "gpqa_gpqa_71_route_report.csv")
    ov = load("route_report", "gpqa_gpqa_71_family_core_overlap.csv")
    if rr is None:
        return
    check("Correct-only families (7)", 7, len(rr), tol=0)
    total_blocks = rr["n_blocks_visited"] / rr["block_coverage"]
    check("Non-trivial blocks in the atlas (38)", 38,
          float(total_blocks.round().mode().iloc[0]), tol=0)
    check("Max coverage loss if removed (55.3%)", 55.3,
          float(rr["coverage_loss_if_removed"].max()) * 100)
    check("Sum of loss-if-removed shares (92.1%)", 92.1,
          float(rr["coverage_loss_if_removed"].sum()) * 100)
    if ov is not None:
        check("High-value-core components (4)", 4,
              float(ov["core_id"].nunique()), tol=0)


# ═════════════════════════════════════════════════════════════════════
# Appendix diagnostics (non-headline)
# ═════════════════════════════════════════════════════════════════════
def sec_diagnostics():
    section("App. C.4 — Dynamics Effect Sizes (case-level, non-headline)")
    es = load("reward_dynamics", "reward_dynamics_effect_sizes.csv")
    if es is None:
        return
    note("Case-level atlas readouts reported in the appendix, not standalone "
         "population claims.")
    for _, row in es.iterrows():
        print(f"    {row['metric']}: oriented_d={row['oriented_d']:.4f}, "
              f"n={int(row['n_problems'])}, "
              f"95% CI=[{row['boot_ci_low']:.4f}, {row['boot_ci_high']:.4f}]")
    check_bool("All four 95% CIs exclude zero", bool((es["boot_ci_low"] > 0).all()))


SECTIONS = {
    "setup": sec_setup,
    "rq2": sec_rq2,
    "rq3": sec_rq3,
    "rq4": sec_rq4,
    "rq5": sec_rq5,
    "robustness": sec_robustness,
    "nulls": sec_nulls,
    "replication": sec_replication,
    "route": sec_route_report,
    "diagnostics": sec_diagnostics,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--section", choices=sorted(SECTIONS), action="append",
                    help="run only the named section(s); repeatable")
    args = ap.parse_args()

    names = args.section or list(SECTIONS)
    for name in names:
        SECTIONS[name]()

    print(f"\n{'='*68}")
    print(f"  SUMMARY: {passed} passed, {failed} failed, {skipped} skipped")
    print(f"{'='*68}")
    print("  Claims that need the activation caches are listed in "
          "REPRODUCIBILITY.md.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
