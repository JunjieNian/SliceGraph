"""Unified matplotlib rcParams for NeurIPS 2026 paper figures."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# NeurIPS text width ~5.5 inch
TEXT_WIDTH = 5.5

RCPARAMS = {
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.4,
    "ytick.major.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 0.8,
    "lines.markersize": 3,
    "patch.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 400,
    # NOTE: do NOT set savefig.bbox='tight' when we manage layout via
    # explicit subplots_adjust / gridspec margins.  bbox=tight fights
    # explicit margins and causes the figure to be re-cropped so the
    # internal axes look squeezed while outer blank space shrinks.
    "savefig.pad_inches": 0.02,
    "figure.constrained_layout.use": False,
}

# Colorblind-safe palette (Wong 2011)
C_CORRECT = "#0072B2"   # blue
C_INCORRECT = "#D55E00"  # vermilion
C_ACCENT = "#009E73"     # green
C_NEUTRAL = "#999999"    # grey
C_CORE = "#E69F00"       # amber
C_FAMILY = "#56B4E9"     # sky blue
C_BCC = "#0072B2"
C_GENERIC = "#999999"

PALETTE = [C_CORRECT, C_INCORRECT, C_ACCENT, C_CORE, C_FAMILY, C_NEUTRAL]

# ── RCP-style regions & accents (20260422) ─────────────────────────
# Pink = pre / error / exploration; green = post / correct / converged.
# Use at alpha ≈ 0.25 as axvspan / axhspan backgrounds.
REGION_PINK = "#FCE4EC"
REGION_GREEN = "#E8F5E9"
STAR_GOLD = "#FFC107"
CALLOUT_ORANGE = "#E67E22"
DASH_BOUNDARY = dict(ls=(0, (4, 2)), lw=0.8, color="#6E6E6E")


def apply_style():
    mpl.rcParams.update(RCPARAMS)


def panel_label(ax, label, x=-0.08, y=1.06, **kw):
    ax.text(x, y, label, transform=ax.transAxes,
            fontsize=8.5, fontweight="bold", va="top", ha="right", **kw)


def region_shade(ax, x_split=None, y_split=None, orientation="v",
                 left_color=REGION_PINK, right_color=REGION_GREEN,
                 alpha=0.25, zorder=0):
    """Shade axis background to mark exploration (left/bottom) vs
    converged (right/top). `x_split` is required for vertical; `y_split`
    for horizontal. If x_split / y_split is None, the full axis gets the
    left/right color respectively (single-region tint)."""
    if orientation == "v":
        x0, x1 = ax.get_xlim()
        if x_split is None:
            ax.axvspan(x0, x1, color=left_color, alpha=alpha, zorder=zorder, lw=0)
        else:
            ax.axvspan(x0, x_split, color=left_color, alpha=alpha, zorder=zorder, lw=0)
            ax.axvspan(x_split, x1, color=right_color, alpha=alpha, zorder=zorder, lw=0)
            ax.axvline(x_split, **DASH_BOUNDARY, zorder=zorder + 0.1)
        ax.set_xlim(x0, x1)
    else:  # horizontal
        y0, y1 = ax.get_ylim()
        if y_split is None:
            ax.axhspan(y0, y1, color=left_color, alpha=alpha, zorder=zorder, lw=0)
        else:
            ax.axhspan(y0, y_split, color=left_color, alpha=alpha, zorder=zorder, lw=0)
            ax.axhspan(y_split, y1, color=right_color, alpha=alpha, zorder=zorder, lw=0)
            ax.axhline(y_split, **DASH_BOUNDARY, zorder=zorder + 0.1)
        ax.set_ylim(y0, y1)


def callout_box(ax, text, color=CALLOUT_ORANGE, xy=(0.02, -0.32),
                width=0.96, fontsize=5.4, italic=True, va="top",
                transform=None):
    """RCP-style 'Observation' box: coloured left bar + italic body
    text.  xy is in axes fraction; we draw using ax.text with a bbox
    and a separate coloured rectangle for the bar."""
    if transform is None:
        transform = ax.transAxes
    # Left coloured bar (axes-fraction units).
    bar_w = 0.012
    bar = Rectangle(xy, bar_w, 0.001, transform=transform, clip_on=False,
                    facecolor=color, edgecolor="none", zorder=5)
    # We don't actually need the bar patch for height scaling; emulate
    # with a vertical line via ax.plot instead for robust extent.
    x0, y0 = xy
    ax.plot([x0, x0], [y0, y0 - 0.22], transform=transform,
            color=color, lw=2.2, solid_capstyle="butt",
            clip_on=False, zorder=5)
    style = "italic" if italic else "normal"
    ax.text(x0 + 0.018, y0, text, transform=transform,
            fontsize=fontsize, style=style, va=va, ha="left",
            color="#2E2E2E", clip_on=False, wrap=True,
            bbox=dict(boxstyle="round,pad=0.18",
                      fc="#FFFDF7", ec="#F1D9B8", lw=0.3))


def star_anchor(ax, x, y, label=None, size=38, zorder=6,
                label_offset=(0.02, 0.02), label_color="#4E342E",
                label_fontsize=5):
    """Gold ★ marker used for answer_basin / family core anchors."""
    ax.scatter([x], [y], marker="*", s=size, c=STAR_GOLD,
               edgecolors="#6D4C00", linewidths=0.35, zorder=zorder)
    if label is not None:
        ax.text(x + label_offset[0], y + label_offset[1], label,
                fontsize=label_fontsize, color=label_color,
                ha="left", va="bottom", zorder=zorder + 0.1)


def phase_labels(ax, left="Exploration", right="Converged",
                 left_color="#AD1457", right_color="#1B5E20",
                 y=1.02, fontsize=5.3):
    """Small pink/green axis-top labels matching region_shade."""
    ax.text(0.02, y, left, transform=ax.transAxes,
            fontsize=fontsize, color=left_color, ha="left", va="bottom",
            fontweight="bold", style="italic")
    ax.text(0.98, y, right, transform=ax.transAxes,
            fontsize=fontsize, color=right_color, ha="right", va="bottom",
            fontweight="bold", style="italic")
