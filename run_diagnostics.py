"""Run diagnostics or render their figures from an explicit analysis directory."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cd1noise import config  # noqa: E402
from cd1noise.provenance import check_output_path  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figs", action="store_true", help="render existing diagnostics on CPU")
    parser.add_argument("--data", type=Path, help="source of the supporting analysis files")
    parser.add_argument("--core", type=Path, help="source of the core simulations for new diagnostics")
    parser.add_argument("--out", type=Path, help="destination for freshly computed diagnostics JSON")
    parser.add_argument("--fig-out", type=Path, default=config.OUTPUT_DIR / "figures")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    from cd1noise import paper_figures

    check_output_path(args.fig_out)
    diagnostics_path = None
    if args.figs:
        analyses_dir = args.data if args.data is not None else config.ANALYSES_DIR
    else:
        from cd1noise.archive import Archive
        from cd1noise.diagnostics import run_diagnostics

        core_dir = args.core if args.core is not None else config.OUTPUT_DIR / "data"
        diagnostics_path = args.out if args.out is not None else core_dir / "analyses" / "diagnostics.json"
        check_output_path(diagnostics_path)
        analyses_dir = args.data if args.data is not None else diagnostics_path.parent
        run_diagnostics(Archive(core_dir), analyses_dir, diagnostics_path, args.device)
    paper_figures.make_diagnostic_figures(analyses_dir, args.fig_out, diagnostics_path=diagnostics_path)


if __name__ == "__main__":
    main()
