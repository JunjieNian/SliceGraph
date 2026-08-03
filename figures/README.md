# Figure generation

Two classes of figure scripts live here.

## 1. Rebuildable from `results/` (no activation caches)

```bash
python figures/fig_rq3_isomer_geometry.py    # Fig. 4a ECDF + 4b families-vs-cores
python figures/fig_rq3_specialization.py     # Fig. 4c specialization violin
python figures/fig5_dynamics_panels.py       # Fig. 5a/5b/5c
python figures/build_atlas_main_figs.py      # Fig. 7 curves + route-report panels
python figures/fig_rq3_ecdf_variants.py      # alternative ECDF renderings
```

Everything is written to `figures/output/` so a rebuild never overwrites the
published PDFs in `paper/figures/`. Each script prints the key numbers it
draws, which should match the paper:

| Script | Printed check |
|---|---|
| `fig_rq3_isomer_geometry.py` | `n=834, mean=0.766, CI=[0.756,0.775]`; `rho=0.078, n=479` |
| `fig_rq3_specialization.py` | `324 / 479` multi-core cells, pooled mean `0.590` |
| `fig5_dynamics_panels.py` | Inst/GPQA-64 families `(2, 4)`, `TV=0.228`; `80.9%` and `77.4%` above null |
| `build_atlas_main_figs.py` | multi-core `0.6764` (n=479), multi-family `0.8553` (n=954) |

Panel a of Figure 5 is redrawn from the exported typed-state kernels in
`results/case_studies/`; it reproduces the same families, states and traffic
edges as the published PNG, with minor styling differences.

## 2. Require the activation caches

These need the graph payloads built from the sparse activation caches, which
are not redistributable:

- `fig1_hero_slicegraph.py` — teaser / hero atlas
- `fig_case_oneproblem.py` — Figure 3 case overlays (BRUMO25-10: role,
  family, reward-field views)
- `render_paper_fig_pipeline.py` — pipeline schematic
- `fig3_multi_modal_families.py` — exploratory multi-panel variant

The published renderings of all of these are committed under
`paper/figures/` and `assets/`.

## Shared modules

- `_paths.py` — canonical `results/` paths and the output directory
- `paper_style.py` — shared matplotlib style (fonts, palette, text width)
