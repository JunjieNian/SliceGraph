"""Build Figure 4 (population evidence) and Figure 5 (dynamics evidence)
for the NeurIPS 2026 atlas-version paper, from real result CSVs / JSON.

Outputs:
  neurips_2026/figures/fig_isomer_evidence.pdf
  neurips_2026/figures/fig_dynamics_evidence.pdf

Run from the project root:
  python scripts/paper_figures/build_atlas_main_figs.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "neurips_2026" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NONCODE = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
PRIMARY_MODELS = {"qwen3_4b_inst", "qwen3_4b_thinking", "deepseek_r1_8b"}

# Consistent palette across both figures.
PRIMARY_COLOR = "#264653"   # deep teal
LLAMA_COLOR = "#E76F51"     # orange-red
ACCENT_COLOR = "#2A9D8F"    # green-teal
NULL_COLOR = "#9AA0A6"      # neutral grey
TRACK_COLOR = "#E9ECEF"

mpl.rcParams.update({
    "font.family": "serif",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_isomer_data():
    primary_path = ROOT / "results/multi_modal_reward/20260416_multi_modal_reward/tables/multi_modal_reward_per_problem.csv"
    llama_path = ROOT / "results/multi_modal_reward/20260420_llama/tables/multi_modal_reward_per_problem.csv"
    primary = pd.read_csv(primary_path)
    llama = pd.read_csv(llama_path)

    fam_primary_path = ROOT / "results/process_families/20260410_process_families/tables/process_families_problem_summary_20260410.csv"
    fam_llama_path = ROOT / "results/process_families/20260420_process_families_llama/tables/process_families_problem_summary_20260420.csv"
    fam_primary = pd.read_csv(fam_primary_path)
    fam_llama = pd.read_csv(fam_llama_path)

    fam_primary = fam_primary[
        fam_primary["dataset"].isin(NONCODE)
        & fam_primary["model"].isin(PRIMARY_MODELS)
    ].copy()
    fam_llama = fam_llama[fam_llama["dataset"].isin(NONCODE)].copy()

    fam_primary["multi_family"] = (fam_primary["n_correct_only_families"] > 1).astype(int)
    fam_llama["multi_family"] = (fam_llama["n_correct_only_families"] > 1).astype(int)
    return primary, llama, fam_primary, fam_llama


def load_dynamics_data():
    null_eff = pd.read_csv(
        ROOT
        / "results/reward_dynamics/20260417_dynamics_graph_null/tables/reward_dynamics_graph_null_effect.csv"
    )
    case_path = (
        ROOT
        / "results/reward_dynamics/20260416_reward_dynamics_v1/case_studies/qwen3_4b_think__hmmt25__hmmt25-15__family_kernels.json"
    )
    with open(case_path) as f:
        case = json.load(f)
    return null_eff, case


# ---------------------------------------------------------------------------
# Figure 4: population evidence for process isomers
# ---------------------------------------------------------------------------

def _percent_panel(ax, label, primary_pct, llama_pct, hint, primary_n=None, llama_n=None):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(label, loc="left", fontweight="bold")

    def row(y, lab, pct, color, n):
        track = mpl.patches.Rectangle((0.02, y - 0.045), 0.78, 0.09,
                                       facecolor=TRACK_COLOR, edgecolor="none")
        ax.add_patch(track)
        bar = mpl.patches.Rectangle((0.02, y - 0.045), 0.78 * pct, 0.09,
                                     facecolor=color, edgecolor="none")
        ax.add_patch(bar)
        ax.text(0.02, y + 0.085, lab, fontsize=7, color="#444", va="bottom")
        ax.text(0.84, y, f"{pct*100:.1f}%", fontsize=14, fontweight="bold",
                color=color, va="center", ha="left")
        if n is not None:
            ax.text(0.02 + 0.78 * pct + 0.012, y, f"$n{{=}}{n:,}$",
                    fontsize=6.5, color="#555", va="center", ha="left")

    row(0.66, "Primary 3-model", primary_pct, PRIMARY_COLOR, primary_n)
    row(0.40, "Llama-8B", llama_pct, LLAMA_COLOR, llama_n)
    ax.text(0.02, 0.16, hint, fontsize=7, color="#555",
            va="top", ha="left", wrap=True)


def _spec_panel(ax, primary_vals, llama_vals, primary_pool, llama_pool):
    bins = np.linspace(0, 1, 26)
    ax.hist([primary_vals, llama_vals], bins=bins,
            color=[PRIMARY_COLOR, LLAMA_COLOR],
            label=[f"Primary 3-model (n={len(primary_vals)})",
                   f"Llama-8B (n={len(llama_vals)})"],
            edgecolor="white", linewidth=0.4, alpha=0.85)
    ax.axvline(primary_pool, color=PRIMARY_COLOR, linewidth=1.6,
               linestyle="-")
    ax.text(primary_pool, ax.get_ylim()[1] * 0.92,
            f"  Primary pooled = {primary_pool:.2f}",
            fontsize=7, color=PRIMARY_COLOR, ha="left", va="top")
    ax.axvline(llama_pool, color=LLAMA_COLOR, linewidth=1.4,
               linestyle="--")
    ax.text(llama_pool, ax.get_ylim()[1] * 0.78,
            f"  Llama pooled = {llama_pool:.2f}",
            fontsize=7, color=LLAMA_COLOR, ha="left", va="top")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Family$\\times$core specialisation score")
    ax.set_ylabel("Number of cells")
    ax.set_title("(c) Specialisation distribution", loc="left",
                 fontweight="bold")
    ax.legend(loc="upper left", frameon=False)


def _nonred_panel(ax, sharper_factor, jaccard_overlap, removal_loss_pct):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("(d) Pooled fields hide route-specific value",
                 loc="left", fontweight="bold")

    def stat_row(y, label, value_text, bar_frac, footnote, ref_marker=None):
        ax.text(0.02, y + 0.08, label, fontsize=7, color="#444", va="bottom")
        track = mpl.patches.Rectangle((0.02, y - 0.04), 0.78, 0.08,
                                       facecolor=TRACK_COLOR, edgecolor="none")
        ax.add_patch(track)
        bar = mpl.patches.Rectangle((0.02, y - 0.04), 0.78 * bar_frac, 0.08,
                                     facecolor=PRIMARY_COLOR, edgecolor="none")
        ax.add_patch(bar)
        if ref_marker is not None:
            x_ref = 0.02 + 0.78 * ref_marker
            ax.plot([x_ref, x_ref], [y - 0.05, y + 0.05],
                    color="#555", linewidth=0.8, linestyle="--")
            ax.text(x_ref, y - 0.06, "pooled $=1\\times$",
                    fontsize=6, color="#555", ha="center", va="top")
        ax.text(0.84, y, value_text, fontsize=13, fontweight="bold",
                color=PRIMARY_COLOR, va="center", ha="left")
        ax.text(0.02, y - 0.10, footnote, fontsize=6.5, color="#555",
                va="top", ha="left")

    # Stat 1: sharpness 1.55x (max scale 2x)
    stat_row(0.78,
             "Family field-max / pooled field-max",
             f"{sharper_factor:.2f}$\\times$",
             bar_frac=min(sharper_factor / 2.0, 1.0),
             footnote="Family-conditioned reward fields are sharper than the pooled global field.",
             ref_marker=1.0 / 2.0)
    # Stat 2: 94.5% lose >10%
    stat_row(0.46,
             "Coverage loss when one family is removed",
             f"{removal_loss_pct*100:.1f}%",
             bar_frac=removal_loss_pct,
             footnote="of cells lose ${>}10\\%$ of block coverage on family removal.")
    # Stat 3: Jaccard 0.17
    stat_row(0.14,
             "Jaccard(family core, global core)",
             f"{jaccard_overlap:.2f}",
             bar_frac=jaccard_overlap,
             footnote="family-conditioned cores barely overlap the pooled core.")


def build_figure4(primary, llama, fam_primary, fam_llama):
    # Compute headline numbers from real data.
    multicore_primary = primary["multi_core"].mean()
    multicore_llama = llama["multi_core"].mean()
    n_primary_core = len(primary)
    n_llama_core = len(llama)

    multifam_primary = fam_primary["multi_family"].mean()
    multifam_llama = fam_llama["multi_family"].mean()
    mean_fam_primary = fam_primary["n_correct_only_families"].mean()
    mean_fam_llama = fam_llama["n_correct_only_families"].mean()
    n_primary_fam = len(fam_primary)
    n_llama_fam = len(fam_llama)

    sub_primary = primary[
        (primary["multi_core"] == 1)
        & (primary["multi_family"] == 1)
        & primary["specialization_score"].notna()
    ]
    sub_llama = llama[
        (llama["multi_core"] == 1)
        & (llama["multi_family"] == 1)
        & llama["specialization_score"].notna()
    ]
    spec_primary_vals = sub_primary["specialization_score"].to_numpy()
    spec_llama_vals = sub_llama["specialization_score"].to_numpy()
    spec_primary_pool = float(np.mean(spec_primary_vals))
    spec_llama_pool = float(np.mean(spec_llama_vals))

    # Constants from the wider campaign (Multi-route geometry summary table).
    sharper_factor = 1.55
    jaccard_overlap = 0.17
    removal_loss_pct = 0.945

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6),
                             gridspec_kw=dict(wspace=0.32, hspace=0.55))

    _percent_panel(
        axes[0, 0],
        "(a) Multi-core prevalence",
        multicore_primary, multicore_llama,
        f"of cells have $\\geq 2$ disconnected high-value cores;\nmean $2.61$ cores / cell on the primary subset.",
        primary_n=n_primary_core, llama_n=n_llama_core,
    )
    _percent_panel(
        axes[0, 1],
        "(b) Multi-family prevalence",
        multifam_primary, multifam_llama,
        f"of cells have $>1$ correct-only family;\nmean {mean_fam_primary:.2f} families/cell (Llama mean {mean_fam_llama:.2f}).",
        primary_n=n_primary_fam, llama_n=n_llama_fam,
    )
    _spec_panel(
        axes[1, 0],
        spec_primary_vals, spec_llama_vals,
        spec_primary_pool, spec_llama_pool,
    )
    _nonred_panel(
        axes[1, 1],
        sharper_factor, jaccard_overlap, removal_loss_pct,
    )

    out = OUT_DIR / "fig_isomer_evidence.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out}")
    print(
        f"  primary multi-core {multicore_primary:.4f} (n={n_primary_core}); "
        f"Llama multi-core {multicore_llama:.4f} (n={n_llama_core})"
    )
    print(
        f"  primary multi-family {multifam_primary:.4f} (n={n_primary_fam}, "
        f"mean {mean_fam_primary:.2f}); "
        f"Llama multi-family {multifam_llama:.4f} (n={n_llama_fam}, mean {mean_fam_llama:.2f})"
    )
    print(
        f"  primary specialisation pooled {spec_primary_pool:.4f} "
        f"(n={len(spec_primary_vals)}); "
        f"Llama {spec_llama_pool:.4f} (n={len(spec_llama_vals)})"
    )


# ---------------------------------------------------------------------------
# Figure 5: dynamics evidence
# ---------------------------------------------------------------------------

def _semi_mdp_panel(ax):
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.axis("off")
    ax.set_title("(a) Typed-state semi-MDP", loc="left", fontweight="bold")

    def draw_node(x, y, label, color="#FFFFFF", text_color="#222"):
        rect = mpl.patches.FancyBboxPatch(
            (x - 0.13, y - 0.07), 0.26, 0.14,
            boxstyle="round,pad=0.005,rounding_size=0.018",
            linewidth=0.8, edgecolor="#444", facecolor=color)
        ax.add_patch(rect)
        ax.text(x, y, label, ha="center", va="center", fontsize=7.5,
                color=text_color)
        return (x, y)

    trunk = draw_node(0.12, 0.5, "trunk\n(early)", color="#FFFFFF")
    fork = draw_node(0.40, 0.5, "decision\nfork")
    coreA = draw_node(0.72, 0.78, "core $A$", color="#D0E2EE")
    coreB = draw_node(0.72, 0.22, "core $B$", color="#FCE3D6")
    eos_ok = draw_node(0.96, 0.22, "$\\mathrm{EOS}_{\\mathrm{correct}}$", color="#EDEDED")
    eos_bad = draw_node(0.96, 0.78, "$\\mathrm{EOS}_{\\mathrm{wrong}}$", color="#EDEDED")

    def arrow(p1, p2, color="#444", lw=0.8, style="-"):
        ax.annotate("", xy=(p2[0] - 0.13, p2[1]), xytext=(p1[0] + 0.13, p1[1]),
                    arrowprops=dict(arrowstyle="-|>", linewidth=lw,
                                    color=color, linestyle=style,
                                    shrinkA=0, shrinkB=0))

    arrow(trunk, fork)
    arrow(fork, coreA, color=PRIMARY_COLOR)
    arrow(fork, coreB, color=LLAMA_COLOR)
    arrow(coreA, eos_bad, color=PRIMARY_COLOR, style="--")
    arrow(coreB, eos_ok, color=LLAMA_COLOR)

    ax.text(0.85, 0.94, "family $f_A$", fontsize=6.5, color=PRIMARY_COLOR,
            ha="center")
    ax.text(0.85, 0.07, "family $f_B$", fontsize=6.5, color=LLAMA_COLOR,
            ha="center")
    ax.text(0.50, 0.95, "states: role $\\times$ phase $\\times$ core",
            fontsize=6.5, color="#555", ha="center")


def _kernel_panel(ax_a, ax_b, case):
    fams = case["families"]
    tv = np.array(case["pairwise_tv_matrix"])
    # pick the pair with the largest pairwise TV
    np.fill_diagonal(tv, 0)
    i, j = np.unravel_index(np.argmax(tv), tv.shape)
    famA, famB = fams[i], fams[j]
    PA = np.array(famA["kernel"])
    PB = np.array(famB["kernel"])
    states = case["all_states"]
    # Trim to states that have any mass under either family for clarity.
    mass = PA.sum(axis=0) + PB.sum(axis=0) + PA.sum(axis=1) + PB.sum(axis=1)
    keep_idx = np.argsort(-mass)[: min(8, PA.shape[0])]
    keep_idx = np.sort(keep_idx)
    PA_sub = PA[np.ix_(keep_idx, keep_idx)]
    PB_sub = PB[np.ix_(keep_idx, keep_idx)]
    role_map = {
        "decision_point": "dp",
        "shared_trunk": "tr",
        "answer_basin": "ab",
        "weak_basin": "wb",
        "intermediate": "im",
    }
    phase_map = {"early": "e", "mid": "m", "late": "l"}
    core_map = {"core": "C", "outer": "o"}
    state_short = []
    for k in keep_idx:
        s = states[k]
        parts = s.split("|")
        if len(parts) == 3:
            role, phase, core = parts
            state_short.append(
                f"{role_map.get(role, role[:2])}|"
                f"{phase_map.get(phase, phase[0])}|"
                f"{core_map.get(core, core[0])}"
            )
        else:
            # absorbing terminals: EOS_correct / EOS_wrong
            short = (
                "EOS$_+$" if "correct" in s.lower()
                else "EOS$_-$" if "wrong" in s.lower()
                else s
            )
            state_short.append(short)

    cmap = mpl.cm.get_cmap("Blues")

    def draw_kernel(ax, P, title, color):
        im = ax.imshow(P, vmin=0, vmax=max(0.2, float(P.max())),
                       cmap=cmap, aspect="equal")
        ax.set_xticks(range(len(state_short)))
        ax.set_yticks(range(len(state_short)))
        ax.set_xticklabels(state_short, rotation=60, ha="right", fontsize=6)
        ax.set_yticklabels(state_short, fontsize=6)
        ax.set_title(title, loc="left", fontweight="bold", color=color)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(axis="both", which="both", length=0)
        return im

    im_a = draw_kernel(ax_a,
                       PA_sub,
                       f"(b1) family $f_A$ kernel",
                       color=PRIMARY_COLOR)
    im_b = draw_kernel(ax_b,
                       PB_sub,
                       f"(b2) family $f_B$ kernel",
                       color=LLAMA_COLOR)
    # show the TV only once below the right kernel
    ax_b.text(1.02, -0.18,
              f"row-avg family-TV $= {tv[i, j]:.3f}$",
              transform=ax_b.transAxes,
              fontsize=7, color="#444", ha="right", va="top")
    ax_a.text(0, 1.18,
              f"hmmt25-15 / Think; {famA['size']} runs vs.\\ {famB['size']} runs",
              transform=ax_a.transAxes,
              fontsize=7, color="#555")


def _null_panel(ax, null_eff):
    metrics = [
        ("escape_hazard_3step", "escape hazard"),
        ("return_prob_3step", "post-escape\nreturn"),
        ("mfpt_dp", "MFPT\n(decision $\\to$ core)"),
    ]
    variants = [
        ("original", "Original", PRIMARY_COLOR),
        ("rewire_deg_type_preserving", "Rewire\n(structure null)", LLAMA_COLOR),
        ("role_pos_shuffle", "Role shuffle\n(control)", NULL_COLOR),
        ("run_order_shuffle", "Order shuffle\n(control)", "#B0B0B0"),
    ]
    n_metric = len(metrics)
    n_variant = len(variants)
    x = np.arange(n_metric)
    bw = 0.18
    for vi, (vk, vlab, vcol) in enumerate(variants):
        vals = []
        for mk, _ in metrics:
            row = null_eff[(null_eff["graph_variant"] == vk) & (null_eff["metric"] == mk)]
            vals.append(float(row["oriented_d"].iloc[0]) if len(row) else 0.0)
        ax.bar(x + (vi - (n_variant - 1) / 2) * bw, vals, width=bw,
               color=vcol, edgecolor="white", linewidth=0.5,
               label=vlab)
    ax.axhline(0, color="#888", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in metrics])
    ax.set_ylabel("oriented Cohen's $d$")
    ax.set_title("(c) Graph-null ablation on navigation diagnostics",
                 loc="left", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=6.5,
              handlelength=1.0, columnspacing=0.8, labelspacing=0.3)


def build_figure5(null_eff, case):
    fig = plt.figure(figsize=(7.0, 5.4))
    gs = fig.add_gridspec(
        2, 4,
        height_ratios=[1.0, 1.05],
        width_ratios=[1.0, 1.0, 1.0, 1.0],
        hspace=0.85, wspace=0.50,
    )
    ax_top_a = fig.add_subplot(gs[0, 0:2])
    ax_top_b1 = fig.add_subplot(gs[0, 2])
    ax_top_b2 = fig.add_subplot(gs[0, 3])
    ax_bot = fig.add_subplot(gs[1, :])

    _semi_mdp_panel(ax_top_a)
    _kernel_panel(ax_top_b1, ax_top_b2, case)
    _null_panel(ax_bot, null_eff)

    out = OUT_DIR / "fig_dynamics_evidence.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# Appendix: route report (HMMT25-15 worked example for `app:route-report`)
# ---------------------------------------------------------------------------

ROUTE_REPORT_CSV = (
    ROOT
    / "results/route_report/20260504_route_report/tables/gpqa_gpqa_71_route_report.csv"
)
ROUTE_REPORT_OVERLAP_CSV = (
    ROOT
    / "results/route_report/20260504_route_report/tables/gpqa_gpqa_71_family_core_overlap.csv"
)
ROUTE_REPORT_FDIST_CSV = (
    ROOT
    / "results/route_report/20260504_route_report/tables/gpqa_gpqa_71_family_distance.csv"
)
ROUTE_REPORT_OUT_A = OUT_DIR / "fig_route_report_a.pdf"
ROUTE_REPORT_OUT_B = OUT_DIR / "fig_route_report_b.pdf"
ROUTE_REPORT_OUT_C = OUT_DIR / "fig_route_report_c.pdf"

FAMILY_PALETTE = ["#264653", "#E76F51", "#2A9D8F", "#E9C46A", "#8E7CC3",
                  "#9C6644", "#6C757D"]


def _route_panel_a(ax, df):
    """Per-family marginal vs shared coverage as horizontal stacked bars."""
    df = df.sort_values("family_id").reset_index(drop=True)
    y = np.arange(len(df))[::-1]
    marginal = df["marginal_coverage"].values
    shared = (df["block_coverage"].values - df["marginal_coverage"].values)
    colors = [FAMILY_PALETTE[i % len(FAMILY_PALETTE)] for i in df["family_id"]]
    ax.barh(y, shared, color=NULL_COLOR, alpha=0.55, edgecolor="white",
            linewidth=0.4, label="shared")
    ax.barh(y, marginal, left=shared, color=colors, edgecolor="white",
            linewidth=0.4, label="unique to family")
    ax.set_yticks(y)
    ax.set_yticklabels([f"F{int(f)}" for f in df["family_id"].values])
    xmax = max(0.8, float((shared + marginal).max()) * 1.05 + 0.02)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("share of total non-trivial blocks")
    ax.set_title("Per-family block coverage", loc="left", fontweight="bold")
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, -0.42),
        ncol=2, frameon=False, fontsize=8,
        handlelength=1.2, columnspacing=1.2,
    )


def _route_panel_b(ax, fdist_df):
    """Family x family unweighted Jaccard similarity between family
    union block sets.  Diagonal is $1$ by definition; off-diagonal
    cells quantify how much two routes share blocks on the atlas."""
    fam_ids = sorted(set(fdist_df["family_id_a"].unique())
                     | set(fdist_df["family_id_b"].unique()))
    n = len(fam_ids)
    M = np.zeros((n, n), dtype=float)
    for _, row in fdist_df.iterrows():
        i = fam_ids.index(int(row["family_id_a"]))
        j = fam_ids.index(int(row["family_id_b"]))
        M[i, j] = float(row["jaccard_unweighted"])

    im = ax.imshow(M, cmap="YlOrBr", vmin=0, vmax=1, aspect="auto")
    # Numeric labels.  Hide near-zero off-diagonal entries to reduce
    # visual clutter; emphasise the diagonal.
    for i in range(n):
        for j in range(n):
            v = float(M[i, j])
            if i == j:
                ax.text(j, i, "1.0", ha="center", va="center",
                        fontsize=7.2, color="#1A1A1A", fontweight="bold")
            elif v >= 0.10:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7.0, color="#333")
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"F{f}" for f in fam_ids])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"F{f}" for f in fam_ids])
    # Family colour swatches on the row labels.
    for i, fid in enumerate(fam_ids):
        fcol = FAMILY_PALETTE[fid % len(FAMILY_PALETTE)]
        ax.add_patch(mpl.patches.Rectangle(
            (-0.85, i - 0.35), 0.18, 0.7,
            facecolor=fcol, edgecolor="none", clip_on=False,
        ))
    ax.set_title("Family $\\times$ family Jaccard similarity",
                 loc="left", fontweight="bold")
    ax.tick_params(axis="x", which="both", bottom=False)
    ax.tick_params(axis="y", which="both", left=False)
    for s in ax.spines.values():
        s.set_visible(False)


def _route_panel_c(ax, df):
    """Tabular card."""
    df = df.sort_values("family_id").reset_index(drop=True)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    headers = [
        "family", "size", "medoid", "dom. core",
        "coverage", "loss if\nremoved",
    ]
    # Column anchor x-positions (left-aligned).  Headers are spaced to
    # leave room between "coverage" and the two-line "loss if removed".
    x_positions = [0.03, 0.21, 0.33, 0.48, 0.66, 0.84]
    nrows = len(df)
    n_total = nrows + 1
    row_h = 0.74 / n_total
    y_title = 0.96
    y_header = y_title - row_h * 1.3
    ax.text(0.0, y_title, "Route-set summary",
            fontsize=9, fontweight="bold", color="#222",
            ha="left", va="center", transform=ax.transAxes)
    for hx, lab in zip(x_positions, headers):
        ax.text(hx, y_header, lab, fontsize=8.0, fontweight="bold",
                color="#222", ha="left", va="center",
                linespacing=0.9, transform=ax.transAxes)
    ax.plot([0.02, 0.98],
            [y_header - row_h * 0.85, y_header - row_h * 0.85],
            color="#888", linewidth=0.5, transform=ax.transAxes)
    for i, row in df.reset_index(drop=True).iterrows():
        y = y_header - row_h * (i + 1.45)
        fid = int(row["family_id"])
        fcol = FAMILY_PALETTE[fid % len(FAMILY_PALETTE)]
        cells = [
            f"F{fid}",
            f"{int(row['family_size'])}",
            f"r{int(row['medoid_run_id'])}",
            (f"core {int(row['dominant_core_id'])}"
             if int(row["dominant_core_id"]) >= 0 else "$-$"),
            f"{row['block_coverage']*100:.1f}%",
            f"{row['coverage_loss_if_removed']*100:.1f}%",
        ]
        ax.add_patch(mpl.patches.Rectangle(
            (0.005, y - row_h * 0.35), 0.016, row_h * 0.7,
            facecolor=fcol, edgecolor="none", transform=ax.transAxes,
        ))
        for hx, val in zip(x_positions, cells):
            ax.text(hx, y, val, fontsize=7.8, color="#222",
                    ha="left", va="center", transform=ax.transAxes)


def _save_single(builder, out_path, figsize, *args, **kwargs):
    fig, ax = plt.subplots(figsize=figsize)
    builder(ax, *args, **kwargs)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {out_path}")


def build_route_report():
    if not ROUTE_REPORT_CSV.exists():
        print(f"[skip] route report CSV missing: {ROUTE_REPORT_CSV}")
        return
    df = pd.read_csv(ROUTE_REPORT_CSV)
    fdist_df = (
        pd.read_csv(ROUTE_REPORT_FDIST_CSV)
        if ROUTE_REPORT_FDIST_CSV.exists() else None
    )

    nrows = len(df)
    h_a = max(2.4, 0.40 * nrows + 1.2)
    h_b = max(2.4, 0.36 * nrows + 1.2)
    h_c = max(2.4, 0.36 * (nrows + 1) + 0.8)
    _save_single(_route_panel_a, ROUTE_REPORT_OUT_A, (3.4, h_a), df)
    if fdist_df is not None:
        _save_single(_route_panel_b, ROUTE_REPORT_OUT_B, (3.4, h_b), fdist_df)
    else:
        print(f"[skip] family-distance CSV missing: {ROUTE_REPORT_FDIST_CSV}")
    _save_single(_route_panel_c, ROUTE_REPORT_OUT_C, (4.8, h_c), df)


# ---------------------------------------------------------------------------
# Appendix: isomer discovery curves (`app:isomer-discovery-curves`)
# ---------------------------------------------------------------------------

ISOMER_DISCOVERY_CSV = (
    ROOT
    / "results/isomer_discovery_curves/20260504_isomer_discovery_curves/tables/isomer_discovery_curves.csv"
)
ISOMER_DISCOVERY_OUT = OUT_DIR / "fig_isomer_discovery_curves.pdf"

MODEL_LABELS = {
    "qwen3_4b_inst": ("Inst",        "#264653"),
    "qwen3_4b_think": ("Think",      "#2A9D8F"),
    "deepseek_r1_8b": ("DeepSeek-8B", "#E76F51"),
}


def _discovery_panel(ax, df, ycol, ylabel, title):
    Ns = sorted(df["N"].unique())
    for model, (lab, col) in MODEL_LABELS.items():
        sub = df[df["model"] == model]
        if sub.empty:
            continue
        # Per (N, model): pool over (problem, replicate) -> mean ± sd of cell means.
        # Cell mean: average over replicates first to remove replicate noise.
        cell = sub.groupby(["problem_id", "N"])[ycol].mean().reset_index()
        means, stds, xs = [], [], []
        for N in Ns:
            row = cell[cell["N"] == N][ycol].dropna()
            if row.empty:
                continue
            xs.append(N)
            means.append(float(row.mean()))
            stds.append(float(row.std(ddof=1)) if len(row) > 1 else 0.0)
        if not xs:
            continue
        xs = np.asarray(xs); m = np.asarray(means); s = np.asarray(stds)
        ax.plot(xs, m, marker="o", color=col, label=lab, linewidth=1.0,
                markersize=3.0)
        ax.fill_between(xs, m - s, m + s, color=col, alpha=0.15, linewidth=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(N) for N in Ns])
    ax.set_xlabel("$N$ (subsampled runs per cell)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", linewidth=0.3, alpha=0.5)


def build_isomer_discovery():
    if not ISOMER_DISCOVERY_CSV.exists():
        print(f"[skip] isomer discovery CSV missing: {ISOMER_DISCOVERY_CSV}")
        return
    df = pd.read_csv(ISOMER_DISCOVERY_CSV)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    _discovery_panel(axes[0], df, "n_families",
                     "mean correct-only families",
                     "(a) Process families")
    _discovery_panel(axes[1], df, "n_cores",
                     "mean high-value cores",
                     "(b) High-value cores")
    _discovery_panel(axes[2], df, "block_coverage",
                     "mean block coverage (vs $N{=}64$)",
                     "(c) Process coverage")
    axes[2].set_ylim(0.0, 1.05)
    axes[0].legend(loc="lower right", frameon=False, fontsize=6.5,
                   handlelength=1.2, labelspacing=0.3)
    fig.tight_layout()
    fig.savefig(ISOMER_DISCOVERY_OUT, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"wrote {ISOMER_DISCOVERY_OUT}")


def main():
    primary, llama, fam_primary, fam_llama = load_isomer_data()
    build_figure4(primary, llama, fam_primary, fam_llama)

    null_eff, case = load_dynamics_data()
    build_figure5(null_eff, case)

    # Appendix figures (skip silently if their CSVs are missing).
    build_route_report()
    build_isomer_discovery()


if __name__ == "__main__":
    main()
