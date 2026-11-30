#!/usr/bin/env python3
"""Run CPU-only analyses (full-space BE Lyapunov, O(||W||^5) enumeration,
empirical crossover fits, threshold-exponent bootstrap) and draw Figs. 1-3, 7, 9, 11, 15.

Usage (from cd1-rbm-noise/):
    python run_cpu_analyses.py          # recompute into output/data/analyses/ and draw 7 CPU figures
    python run_cpu_analyses.py --figs   # draw the 7 CPU figures from archived data/analyses/ (read-only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cd1noise import config, cpu_analyses, paper_figures  # noqa: E402
from cd1noise.archive import Archive  # noqa: E402
from cd1noise.provenance import check_output_path  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Run CPU-only analyses and draw Figs. 1-3, 7, 9, 11, 15.")
    p.add_argument("--figs", action="store_true",
                   help="only redraw figures from existing --data without recomputing")
    p.add_argument("--data", default=str(ROOT / "data" / "analyses"),
                   help="archived analyses directory for --figs")
    p.add_argument("--core", type=Path, default=config.ARCHIVE_DIR,
                   help="core simulation input directory (default: shipped core archive)")
    p.add_argument("--out", default=str(ROOT / "output" / "data" / "analyses"),
                   help="output directory when recomputing (leaves data/ read-only)")
    p.add_argument("--fig-out", default=str(ROOT / "output" / "figures"), help="figure output directory")
    args = p.parse_args()

    fig_out = Path(args.fig_out)
    check_output_path(fig_out)
    arc = Archive(args.core)
    if args.figs:
        analyses_dir = Path(args.data)
    else:
        analyses_dir = Path(args.out)
        check_output_path(analyses_dir)
        cpu_analyses.run_all_cpu_analyses(analyses_dir, arc=arc)
    print("=== Drawing CPU-analysis figures ===", flush=True)
    paper_figures.make_cpu_figures(analyses_dir, fig_out, arc=arc)


if __name__ == "__main__":
    main()
