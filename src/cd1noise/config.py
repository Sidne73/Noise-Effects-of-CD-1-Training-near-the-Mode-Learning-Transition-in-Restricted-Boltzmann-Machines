"""Parameters of the paper, estimator names and default locations of data and outputs.

Everything that the paper keeps fixed lives here, so that the theory, the simulations and
the figures cannot drift apart.  Symbols follow the paper:

======================  ====================================================
``N_V``, ``N_H``        visible and hidden layer sizes of the reference machine
``EPS``                 learning rate epsilon
``RHO``                 L2 weight decay rho_W
``LAMBDA_C``            deterministic learning threshold lambda_c = 1 + rho_W
``kappa = EPS / B``     effective noise strength (B = minibatch size)
======================  ====================================================
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Reference machine and training protocol (Sec. 5.3 and Appendix D.1 of the paper)
# ---------------------------------------------------------------------------
N_V: int = 12                 # visible units
N_H: int = 6                  # hidden units
EPS: float = 0.02             # learning rate
RHO: float = 0.20             # weight decay rho_W
LAMBDA_C: float = 1.0 + RHO   # deterministic threshold lambda_c

STEPS: int = 30_000           # training steps (t = EPS * STEPS = 600)
WINDOW: int = 10_000          # stationary averaging window: the last 10^4 steps
EVAL_EVERY: int = 250         # observables are evaluated every 250 steps in the window
N_REC: int = 2_048            # fresh data draws per evaluation of the learnability
SIGMA0: float = 0.01          # standard deviation of the initial weights
REPLICAS: int = 16            # independent machines per grid point

#: The nine minibatch sizes of the 25-point "cut" runs (archive prefix ``heatmap``).
BATCHES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
#: The sixteen minibatch sizes of the finer phase-diagram grid (successive ratios ~ sqrt 2).
FINE_BATCHES: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256)
#: The four horizontal cuts of Figs. 3 and 6(b-e), noise strength ascending.
CUT_BATCHES: tuple[int, ...] = (128, 32, 8, 2)


def cut_lambdas(rho: float = RHO) -> list[float]:
    """The 25 mode strengths of the cut runs: lambda_c + 0.03 k, k = -6, ..., 18."""
    lam_c = 1.0 + rho
    return [round(lam_c + 0.03 * k, 6) for k in range(-6, 19)]


def fine_lambdas(lo: float = 1.02, hi: float = 1.74, step: float = 0.01) -> list[float]:
    """The 73 mode strengths of the phase diagrams, uniform in delta with lambda_c on the grid."""
    n = int(round((hi - lo) / step))
    return [round(lo + step * k, 6) for k in range(n + 1)]


# ---------------------------------------------------------------------------
# Estimators.  Archive keys (used in file names) and the names used in the paper.
# ---------------------------------------------------------------------------
ESTIMATORS: tuple[str, ...] = ("AS", "FC", "BC")
LABEL: dict[str, str] = {"AS": "AS", "FC": "NE", "BC": "BE"}
NAME: dict[str, str] = {"AS": "all sampled (AS)", "FC": "negative expected (NE)",
                        "BC": "both expected (BE)"}
#: Seed offsets of the archived runs, one per estimator (see :mod:`cd1noise.experiments`).
SEED_BASE: dict[str, int] = {"AS": 1_000_000, "FC": 2_000_000, "BC": 3_000_000}


def to_key(estimator: str) -> str:
    """Accept either the paper name (AS, NE, BE) or the archive key (AS, FC, BC)."""
    e = estimator.upper()
    reverse = {v: k for k, v in LABEL.items()}
    if e in LABEL:
        return e
    if e in reverse:
        return reverse[e]
    raise ValueError(f"unknown estimator {estimator!r}; use AS, NE (FC) or BE (BC)")


# ---------------------------------------------------------------------------
# Locations.  The archive shipped with the repository is read-only; everything that the
# code produces goes to the output directory.  Both can be overridden by environment
# variables or by the command-line options of reproduce.py.
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
ARCHIVE_DIR: Path = Path(os.environ.get("CD1NOISE_ARCHIVE", REPO_ROOT / "data" / "archive"))
ANALYSES_DIR: Path = Path(os.environ.get("CD1NOISE_ANALYSES", REPO_ROOT / "data" / "analyses"))
OUTPUT_DIR: Path = Path(os.environ.get("CD1NOISE_OUTPUT", REPO_ROOT / "output"))
