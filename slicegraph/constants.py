"""Canonical hyperparameters for the SliceGraph pipeline.

All values match the definitions in Section 3 (Method) and are held fixed
across every experiment in the paper unless an explicit sensitivity sweep
is noted.
"""

# ── Graph construction (§3.1) ────────────────────────────────────────
SEP_UP = 8                 # activation-cache slice stride
NEIGHBOR_K = 6             # mutual-kNN neighbourhood size
DIST_SCALE = 0.35          # RBF bandwidth for graph-edge weights (§3.1 / App. A.2)
MAX_NODES = 2600           # node cap per problem-model cell

# ── Reward field (§3.4) ─────────────────────────────────────────────
PROPAGATION_ALPHA = 0.65   # teleport weight  α  in field diffusion (Eq. 3)
PROPAGATION_STEPS = 24     # number of diffusion iterations  T
SUPPORT_SHRINK_EXP = 0.5   # support-shrinkage exponent  β
CORE_POS_Q = 0.75          # positive-quantile threshold for core mask
MIN_RUN_SUPPORT = 3        # minimum visiting runs for a block to receive a seed

# ── Process families (§3.3) ──────────────────────────────────────────
JACCARD_THRESHOLD = 0.05   # minimum weighted-Jaccard for an edge
LOUVAIN_RESOLUTION = 1.0   # Louvain resolution parameter  γ
LOUVAIN_SEED = 42          # community-detection seed

# ── Typed-state semi-MDP (§3.5) ─────────────────────────────────────
LAPLACE_ALPHA = 0.5        # Laplace smoothing  α_L  for kernel estimation
MIN_FAMILY_SIZE = 3        # minimum family size for TV computation
SUCCESSOR_GAMMAS = (0.9, 0.95, 0.99)  # discount factors for M = (I − γP)⁻¹

# ── Block roles and phases ──────────────────────────────────────────
ROLES = ("shared_trunk", "decision_point", "intermediate",
         "weak_basin", "answer_basin")
PHASES = ("early", "mid", "late")
CORE_TAGS = ("core", "outer")

# ── EOS absorbing states ────────────────────────────────────────────
EOS_CORRECT = "EOS_correct"
EOS_WRONG = "EOS_wrong"

# ── Dynamic-metric definitions ──────────────────────────────────────
DYNAMIC_METRICS = ("committor_dp", "mfpt_dp",
                   "escape_hazard_3step", "return_prob_3step")
DYNAMIC_SIGN = {
    "committor_dp":        +1.0,   # higher → more likely to reach correct EOS
    "mfpt_dp":             -1.0,   # lower  → faster arrival at core
    "escape_hazard_3step": -1.0,   # lower  → more stable core occupancy
    "return_prob_3step":   +1.0,   # higher → better error correction
}

# ── Non-code benchmark whitelist ────────────────────────────────────
NON_CODE_DATASETS = {"aime24", "aime25", "brumo25", "gpqa", "hmmt25"}
