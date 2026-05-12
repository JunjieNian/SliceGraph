"""SliceGraph — post-hoc process atlas for chain-of-thought reasoning traces.

This package contains the core algorithmic modules described in Section 3
of the paper.  All functions accept generic Python data structures (dicts,
arrays, lists) and do not depend on internal data-loading infrastructure.

Modules:
    graph_construction  — §3.1–3.2: mutual-kNN graph, BCC decomposition, role assignment
    process_families    — §3.3: co-visitation Jaccard graph + Louvain communities
    reward_field        — §3.4: label-seeded propagation + high-value core mask
    multi_core_alignment — §3.4: specialization, coverage loss, isomer detection
    typed_state_mdp     — §3.5: typed-state encoding, Laplace kernels, TV
    constants           — all canonical hyperparameters
"""
