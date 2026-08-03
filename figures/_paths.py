"""Canonical paths for figure scripts in this repository.

Every CSV-derivable paper figure is built from the pre-computed tables in
``results/``; nothing here needs the activation caches.  Figure scripts that
*do* need the caches (``fig1_hero_slicegraph.py``, ``fig_case_oneproblem.py``,
``render_paper_fig_pipeline.py``) are documented in ``figures/README.md``.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"

# Default output directory for regenerated figures.  Kept separate from
# paper/figures/ so a rebuild never silently overwrites the published PDFs.
OUT_DIR = REPO_ROOT / "figures" / "output"

NON_CODE = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
PRIMARY_MODELS = ("deepseek_r1_8b", "qwen3_4b_think", "qwen3_4b_inst")

# ── Primary corpus ───────────────────────────────────────────────────
FAMILIES_CSV = RESULTS / "process_families" / "process_families_problem_summary.csv"
FAMILIES_AGG_CSV = RESULTS / "process_families" / "process_families_aggregate.csv"
MULTI_MODAL_CSV = RESULTS / "multi_modal_reward" / "multi_modal_reward_per_problem.csv"
MULTI_MODAL_FAMILY_CSV = RESULTS / "multi_modal_reward" / "multi_modal_reward_per_family.csv"
PER_FAMILY_DYN_CSV = RESULTS / "reward_dynamics" / "reward_dynamics_per_family.csv"

# ── Nulls and validation ─────────────────────────────────────────────
FAMILY_TV_NULL_CSV = RESULTS / "validation" / "family_tv_null.csv"
COMMON_SUPPORT_TV_CSV = RESULTS / "validation" / "common_support_tv.csv"

# ── Robustness ───────────────────────────────────────────────────────
ISOMER_CURVES_CSV = RESULTS / "robustness" / "isomer_discovery_curves.csv"

# ── Replications ─────────────────────────────────────────────────────
LLAMA_MULTI_MODAL_CSV = RESULTS / "replication" / "llama_multi_modal_reward_per_problem.csv"
LLAMA_FAMILIES_CSV = RESULTS / "replication" / "llama_process_families_problem_summary.csv"
Q72B_FAMILIES_CSV = RESULTS / "replication" / "qwen72b_process_families_problem_summary.csv"

# ── Case study payload (Fig. 5a) ─────────────────────────────────────
CASE_KERNEL_JSON = (
    RESULTS / "case_studies" / "qwen3_4b_inst__gpqa__gpqa-64__family_kernels.json"
)


def ensure_out_dir(sub: str | None = None) -> Path:
    """Create and return the output directory (optionally a subdirectory)."""
    out = OUT_DIR if sub is None else OUT_DIR / sub
    out.mkdir(parents=True, exist_ok=True)
    return out
