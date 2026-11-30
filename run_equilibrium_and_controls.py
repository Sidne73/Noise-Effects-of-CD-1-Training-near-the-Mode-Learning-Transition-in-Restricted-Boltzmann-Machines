#!/usr/bin/env python3
"""Run GPU simulations for exact 12x6 equilibrium KL/ell_eq, BE amplitude statistics,
and robustness controls, and draw Figs. 4, 5, 8, 19.

Usage (from cd1-rbm-noise/):
    python run_equilibrium_and_controls.py figures        # draw Figs. 4, 5, 8, 19 from data/analyses/ (CPU)
    python run_equilibrium_and_controls.py all            # re-run all tasks into output/data/analyses/ (~1.5 h GPU)
    python run_equilibrium_and_controls.py kl_cuts        # exact KL & ell_eq on 12x6 cuts (~30 min GPU)
    python run_equilibrium_and_controls.py kl_phase_grid  # exact KL & ell_eq on 73x16 phase diagrams (~70 min GPU)
    python run_equilibrium_and_controls.py be_amplitude   # BE generalized-Gamma & <|x_a|> (~5 min GPU)
    python run_equilibrium_and_controls.py controls       # trained biases, uncentered {0,1} BE, rho_W=0.05 (~15 min GPU)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cd1noise import config  # noqa: E402
from cd1noise.provenance import check_output_path  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Generate equilibrium/control data or render Figs. 4, 5, 8, 19.")
    p.add_argument("task", choices=["all", "kl_cuts", "kl_phase_grid", "be_amplitude", "controls", "figures"])
    p.add_argument("--data", default=str(ROOT / "data" / "analyses"),
                   help="archived analyses directory for 'figures'")
    p.add_argument("--out", default=str(ROOT / "output" / "data" / "analyses"),
                   help="output directory when simulating (leaves data/ read-only)")
    p.add_argument("--fig-out", default=str(ROOT / "output" / "figures"), help="figure output directory")
    p.add_argument("--core", type=Path, default=config.ARCHIVE_DIR, help="core data for the robustness plots")
    p.add_argument("--diagnostics", type=Path, help="explicit diagnostics JSON for the Fig. 8 error bands")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None)
    p.add_argument("--resume", action="store_true", help="reuse verified completed batches")
    args = p.parse_args()

    out = Path(args.out)
    fig_out = Path(args.fig_out)

    if args.task != "figures":
        from cd1noise import equilibrium_and_controls
        check_output_path(out)
        if args.task in ("all", "kl_cuts"):
            print("=== Running kl_cuts ===", flush=True)
            equilibrium_and_controls.run_kl_cuts(out, device=args.device, skip_existing=args.resume)
        if args.task in ("all", "kl_phase_grid"):
            print("=== Running kl_phase_grid ===", flush=True)
            equilibrium_and_controls.run_kl_phase_grid(out, device=args.device, skip_existing=args.resume,
                                                       require_cuts=args.task == "all")
        if args.task in ("all", "be_amplitude"):
            print("=== Running be_amplitude_dist ===", flush=True)
            equilibrium_and_controls.run_be_amplitude_dist(out, device=args.device, skip_existing=args.resume)
        if args.task in ("all", "controls"):
            print("=== Running robustness_controls ===", flush=True)
            equilibrium_and_controls.run_robustness_controls(out, device=args.device, skip_existing=args.resume)

    if args.task == "figures":
        from cd1noise import paper_figures
        from cd1noise.archive import Archive

        check_output_path(fig_out)
        print("=== Drawing equilibrium, BE-amplitude, and robustness figures ===", flush=True)
        paper_figures.make_equilibrium_figures(Path(args.data), fig_out, arc=Archive(args.core),
                                              diagnostics_path=args.diagnostics)


if __name__ == "__main__":
    main()
