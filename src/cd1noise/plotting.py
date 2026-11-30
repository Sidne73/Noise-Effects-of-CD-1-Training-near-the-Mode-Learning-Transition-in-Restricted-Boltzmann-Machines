"""Shared Matplotlib style of the figures (journal column widths, Okabe-Ito colors)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                       # figures are written to files, never shown
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colors stay distinguishable under the common color-vision deficiencies; every
# multi-series plot also differs in marker or line style, so it survives greyscale printing.
COLORS = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
          "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#222222",
          "grey": "#777777"}
#: Color and marker of each estimator (archive keys).
ECOL = {"AS": COLORS["blue"], "FC": COLORS["green"], "BC": COLORS["red"]}
EMARK = {"AS": "o", "FC": "s", "BC": "^"}
#: Color of the analytic threshold lines.
THEORY_COL = "#D55E00"


def apply_style() -> None:
    """Compact, vector-friendly settings at the printed size of the figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
        "legend.fontsize": 7.3, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.linewidth": 0.8, "lines.linewidth": 1.4, "lines.markersize": 4.3,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
        "legend.frameon": False, "figure.dpi": 160, "savefig.dpi": 300,
        "savefig.transparent": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_label(axis, label: str) -> None:
    """Bold panel label, e.g. "(a)", above the top-left corner of an axis."""
    axis.text(-0.13, 1.04, label, transform=axis.transAxes, ha="left", va="bottom",
              fontweight="bold", clip_on=False)


def save(fig, directory: Path, stem: str) -> list[Path]:
    """Write ``stem``.pdf (vector, for the paper) and ``stem``.png (preview) and close the figure."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{stem}.pdf", directory / f"{stem}.png"]
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], dpi=220, bbox_inches="tight")
    plt.close(fig)
    return paths
