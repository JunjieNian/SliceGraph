# SliceGraph: Mapping Process Isomers in Multi-Run Chain-of-Thought Reasoning

<p align="center">
  <a href="https://arxiv.org/abs/2605.14619"><img src="https://img.shields.io/badge/arXiv-2605.14619-b31b1b.svg" alt="arXiv"></a>
  <a href="#license"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License"></a>
</p>

<p align="center">
  <b>Kang Chen*</b> &nbsp;&nbsp;
  <b>Junjie Nian*</b> &nbsp;&nbsp;
  Yixin Cao &nbsp;&nbsp;
  Yugang Jiang
  <br>
  (* equal contribution)
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2605.14619">[Paper]</a> &nbsp;|&nbsp;
  <a href="#quick-start">[Quick Start]</a> &nbsp;|&nbsp;
  <a href="#reproduce-paper-numbers">[Reproduce]</a>
</p>

## Pipeline

<p align="center">
  <img src="assets/fig_pipeline.png" width="95%">
</p>

**SliceGraph** builds a mutual-kNN graph over sparse activation-key slices of multi-run CoT outputs, then decomposes it into biconnected components (BCCs) with semantic block roles, process families, a label-seeded reward field, and family-specific typed-state dynamics.

## Key Finding: Process Isomers

When an LLM generates dozens of CoT solutions to the same problem, the runs that arrive at the same correct answer can follow **structurally distinct reasoning routes** --- we call such pairs **process isomers**.

Across 954 problem-model cells (3 models, 5 math/science benchmarks, 64 runs each):
- **76.6%** of same-answer correct-run pairs are route-isomeric
- Families specialize over distinct reward-field cores (specialization = **0.59**)
- Family-specific navigation kernels carry statistically significant route signal (**80.9%** exceed label-shuffle null)

Below is a single problem visualized through the three layers of SliceGraph analysis --- the same graph colored by BCC block roles (left), process families (middle), and propagated reward field (right):

<p align="center">
  <img src="assets/fig_case_a_role.png" width="32%">
  <img src="assets/fig_case_b_family.png" width="32%">
  <img src="assets/fig_case_c_reward.png" width="32%">
</p>
<p align="center">
  <em>Left: BCC block-type roles (trunk / basin / decision / intermediate).
  Middle: Correct-only process families (3 distinct reasoning routes).
  Right: Propagated reward field with 11 high-value cores.</em>
</p>

---

## Repository Structure

```
SliceGraph/
├── README.md
├── REPRODUCIBILITY.md                   # claim-by-claim paper -> artifact audit
├── LICENSE
├── requirements.txt
├── verify_paper_numbers.py              # one-command paper number verification
│
├── slicegraph/                          # core algorithm library (standalone)
│   ├── constants.py                     # all canonical hyperparameters
│   ├── graph_construction.py            # §3.1–3.2: mutual-kNN, BCC, role assignment
│   ├── process_families.py              # §3.3: co-visitation + Louvain
│   ├── reward_field.py                  # §3.4: seed, diffuse, core mask
│   ├── multi_core_alignment.py          # §3.4: specialization + isomer detection
│   └── typed_state_mdp.py              # §3.5: typed-state kernels + metrics
│
├── scripts/                             # analysis scripts (24 scripts)
│   │  ── Core RQ analyses ──
│   ├── analyze_process_families.py              # RQ3: family detection
│   ├── analyze_reward_field_regions.py          # RQ4: reward field propagation
│   ├── analyze_multi_modal_reward.py            # RQ4: multi-core geometry
│   ├── analyze_reward_dynamics.py               # RQ5: typed-state dynamics
│   ├── analyze_representation_ablation.py       # RQ2: scaffold ablation
│   ├── compute_full_pairwise_isomer_rate.py     # RQ3: headline 76.6%
│   ├── compute_common_support_tv.py             # RQ5: common-support TV
│   ├── analyze_route_report.py                  # App. C.8: worked GPQA-71 report
│   │  ── Robustness experiments ──
│   ├── experiment_heldout_atlas.py              # held-out train/test validation
│   ├── experiment_controlled_isomer_rate.py     # m={4,8,16} controlled rate
│   ├── experiment_family_sensitivity.py         # Louvain resolution x threshold
│   ├── analyze_isomer_discovery_curves.py       # subsampling curves
│   ├── experiment_split_half_stability.py       # 32/32 split-half (97.2%)
│   ├── experiment_bootstrap_isomer_ci.py        # bootstrap CI [75.6, 77.5]%
│   ├── analyze_run_number_sufficiency.py        # N=64 vs N=256 coverage (95.0%)
│   ├── compare_family_trivial_policy.py         # bridge-vs-cycle convention
│   ├── sweep_min_bcc_size_threshold.py          # min block size 575.2 -> 49.5
│   ├── analyze_knn_param_sensitivity.py         # 30-config (sep_up, k, mutual) sweep
│   ├── analyze_role_threshold_sensitivity.py    # 46-config role-threshold OAT
│   ├── run_process_families_sweep.py            # Louvain vs greedy vs label-prop
│   │  ── Null controls ──
│   ├── experiment_label_permutation_null.py     # reward-field label shuffle
│   ├── experiment_dynamics_family_tv_null.py    # family-TV label shuffle (80.9%)
│   ├── analyze_process_families_null.py         # modularity rewire null (z=35.54)
│   │  ── Cross-model ──
│   └── analyze_process_families_72b.py          # Q2.5-72B replication
│
├── results/                             # pre-computed CSVs for all paper tables
│   ├── process_families/  multi_modal_reward/  reward_dynamics/  reward_field/
│   ├── representation_ablation/  validation/  robustness/  replication/
│   ├── route_report/  case_studies/
│   └── README.md                        # which script produced each table
├── annotation_cases/                    # RQ1: qualitative annotation cases
├── figures/                             # paper figure generation scripts
└── paper/                               # LaTeX source (arXiv-ready)
```

---

## Quick Start

```bash
# Clone
git clone https://github.com/JunjieNian/SliceGraph.git
cd SliceGraph

# Install
pip install -r requirements.txt

# Verify all paper numbers
python verify_paper_numbers.py
```

---

## Reproduce Paper Numbers

`verify_paper_numbers.py` reads the pre-computed CSVs and checks **260 values**
covering the main text, every appendix table, and all three cross-model
replications:

```
$ python verify_paper_numbers.py

====================================================================
  §4.4 — RQ3 Route Multiplicity (Table 2, Fig. 4a)
====================================================================
  [PASS] Multi-correct-family rate (85.5%): expected=85.5, got=85.5346
  [PASS] Pairwise isomer rate (76.6%): expected=76.6, got=76.5757
  [PASS] Bootstrap CI low (75.6): expected=75.6, got=75.6172
  [PASS] Bootstrap CI high (77.5): expected=77.5, got=77.5218
  ...
====================================================================
  App. D — Cross-Model Replications (Tables 12-14, Table 7)
====================================================================
  [PASS] Llama-8B: multi-core %: expected=78.4, got=78.3505
  [PASS] Qwen3-32B: mean family-TV: expected=0.143, got=0.1428
  [PASS] Q2.5-72B: specialization on multi-core: expected=0.738, got=0.7381
  ...

  SUMMARY: 260 passed, 0 failed, 0 skipped
```

Run one section at a time with
`--section {setup,rq2,rq3,rq4,rq5,robustness,nulls,replication,route,diagnostics}`.

**[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** maps every number, table, and
figure in the paper to the artifact that reproduces it — including the ones
this repository *cannot* verify (they depend on the activation caches, which
are not redistributable).

## Regenerate Paper Figures

Figures 4, 5, 7 and the appendix route-report panels rebuild from `results/`
alone, into `figures/output/`:

```bash
python figures/fig_rq3_isomer_geometry.py    # Fig. 4a, 4b
python figures/fig_rq3_specialization.py     # Fig. 4c
python figures/fig5_dynamics_panels.py       # Fig. 5a, 5b, 5c
python figures/build_atlas_main_figs.py      # Fig. 7 + route-report panels
```

The teaser, pipeline schematic, and Figure 3 case overlays need the activation
caches; see [figures/README.md](figures/README.md).

---

## Module -- Paper Mapping

| Module | Paper Section | Description |
|--------|--------------|-------------|
| `slicegraph/constants.py` | §3 | All canonical hyperparameters |
| `slicegraph/graph_construction.py` | §3.1--3.2 | Mutual-kNN graph, BCC decomposition, 5-role assignment |
| `slicegraph/process_families.py` | §3.3 | Co-visitation Jaccard graph + Louvain communities |
| `slicegraph/reward_field.py` | §3.4, Eq. 2--3 | Reward-field seed, PageRank diffusion, core mask |
| `slicegraph/multi_core_alignment.py` | §3.3--3.4, Def. 1 | Specialization, coverage loss, isomer detection |
| `slicegraph/typed_state_mdp.py` | §3.5, Eq. 3--4 | Typed-state encoding, Laplace kernels, TV, committor |

---

## What Is Included

| Component | Content | Status |
|-----------|---------|--------|
| `slicegraph/` | Core algorithms (§3.1--3.5) | Standalone, no infrastructure needed |
| `scripts/` | 24 analysis scripts covering RQ2--RQ5 + null controls + robustness | Uses `slicegraph.*` only |
| `results/` | Pre-computed CSVs backing all paper tables | Full |
| `figures/` | Figure scripts; Figs. 4, 5, 7 rebuild from `results/` | Full |
| `paper/` | LaTeX source (arXiv-ready) | Full |
| `annotation_cases/` | Qualitative annotation cases (Table 16) | Full |

**Not included:**

- **Activation caches** from LLM inference (~150 GB; not redistributable). The
  upstream graph-construction stage is implemented algorithmically in
  `slicegraph/graph_construction.py` and can be reproduced from the public
  checkpoints listed in the paper.
- **Generation-side statistics** (token lengths, truncation rate, GPU hours).

The full list, with the affected numbers, is in
[REPRODUCIBILITY.md](REPRODUCIBILITY.md).

---

## Canonical Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `sep_up` | 8 | 256-token slices |
| `neighbor_k` | 6 | mutual-kNN |
| `dist_scale` | 0.35 | Jaccard to RBF weight |
| `max_nodes` | 2600 | per-problem node cap |
| `louvain_resolution` | 1.0 | community detection |
| `propagation_alpha` | 0.65 | PageRank damping |
| `propagation_steps` | 24 | diffusion iterations |
| `core_pos_q` | 0.75 | top-quartile core mask |
| `alpha_smoothing` | 0.5 | Laplace smoothing |

---

## Citation

```bibtex
@article{chen2026slicegraph,
  title   = {SliceGraph: Mapping Process Isomers in Multi-Run
             Chain-of-Thought Reasoning},
  author  = {Chen, Kang and Nian, Junjie and Cao, Yixin and Jiang, Yugang},
  journal = {arXiv preprint arXiv:2605.14619},
  year    = {2026},
}
```

---

## License

This project is released under the [MIT License](LICENSE).
