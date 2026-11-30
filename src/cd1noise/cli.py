"""Command-line interface: ``python reproduce.py <command> [options]``.

Commands
--------
``paper``     all 19 figures, quoted numbers and quick checks from the archived data (CPU, <1 min)
``figures``   all 19 figures of the paper from archived or regenerated data
``numbers``   the numbers quoted in the text, recomputed (numbers.md, numbers.json)
``checks``    finite-difference and Monte Carlo checks of the theory (CPU, no data needed)
``simulate``  re-run core archive simulations (GPU recommended) into ``output/data``
``compare``   compare regenerated data with the archive
``list``      list the core simulation experiments
``all``       regenerate core and supplementary data, then run checks and draw all figures

Outputs go to ``output/`` (``--out`` to change), in the subdirectories ``figures``,
``numbers``, ``checks`` and ``data``.  The shipped archives in ``data/`` are never modified.
"""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import math
import sys
import time
from pathlib import Path

from . import __version__, config
from .provenance import check_output_path, file_hash, source_hash, write_json


def _archive(path):
    from .archive import Archive
    return Archive(path)


def _analyses_path(args) -> Path:
    if args.analyses is not None:
        return Path(args.analyses)
    core = Path(args.data)
    if core.resolve() == config.ARCHIVE_DIR.resolve():
        return config.ANALYSES_DIR
    return core / "analyses"


def _device(requested: str | None) -> str:
    from .simulation import default_device

    available = default_device()
    if requested == "cuda" and available != "cuda":
        raise ValueError("CUDA was requested but PyTorch cannot access a CUDA device.")
    return requested or available


def _tolerance(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("tolerance must be finite and nonnegative")
    return value


def cmd_figures(a) -> None:
    """Draw all nineteen paper figures (``--only``: comma-separated keys or stems, e.g. fig01,kl_cuts)."""
    from .paper_figures import make_all_figures
    only = {key.strip() for key in a.only.split(",")} if a.only is not None else None
    analyses = _analyses_path(a)
    out = Path(a.out) / "figures"
    check_output_path(out)
    make_all_figures(_archive(a.data), analyses, out, only)


def cmd_numbers(a) -> None:
    """Recompute the quoted numbers, write the report and print it."""
    from .summaries import write_report
    analyses = _analyses_path(a)
    out = Path(a.out) / "numbers"
    check_output_path(out)
    path = write_report(_archive(a.data), out, analyses_dir=analyses)
    print(path.read_text(encoding="utf-8"))


def cmd_checks(a) -> None:
    """Run the checks of the theory and write checks.json (``--quick``: no Monte Carlo)."""
    from . import checks
    out = Path(a.out) / "checks"
    check_output_path(out)
    t0 = time.time()
    res = {"unlearned_covariances": checks.unlearned_covariances(),
           "fd_convergence": checks.fd_convergence()}
    if not a.quick:
        print("Monte Carlo check of Eq. (be-growth) ...", flush=True)
        res["be_norm_growth"] = checks.be_norm_growth()
    write_json(out / "checks.json", res, indent=1)
    _print_checks(res)
    _validate_checks(res)
    print(f"\nchecks written to {out / 'checks.json'} ({time.time() - t0:.0f} s)")


def _print_checks(res: dict) -> None:
    print("Unlearned noise variances (enumeration vs Eq. Gamma0-Gammat), lambda_u = 1.22:")
    for est, d in res["unlearned_covariances"].items():
        print(f"  {est}: Gamma_0 {d['Gamma_0']:.6f} ({d['Gamma_0_theory']:.6f}),"
              f"  Gamma_t {d['Gamma_t']:.6f} ({d['Gamma_t_theory']:.6f})")
    fd = res["fd_convergence"]
    print("Finite differences of the enumerated drift and covariance (value - theory):")
    for r in fd["cubic"]:
        print(f"  step {r['step']:<7g} g_s {r['g_s'] - r['g_s_closed']:+.2e}  g_c {r['g_c'] - r['g_c_closed']:+.2e}"
              f"  chi1 {r['chi1'] - r['chi1_closed']:+.2e}  chi2 {r['chi2'] - r['chi2_closed']:+.2e}")
    for r in fd["be_noise"]:
        print(f"  step {r['step']:<7g} V_uu {r['V_uu'] - r['V_uu_closed']:+.2e}  V_tu {r['V_tu'] - r['V_tu_closed']:+.2e}")
    for r in fd["transverse_closure"]:
        print(f"  step {r['step']:<7g} K {r['K'] - r['K_closed']:+.2e}  1 - N_v lambda_t - K {r['Q'] - r['Q_closed']:+.2e}")
    for r in fd["be_renorm"]:
        print(f"  BE bracket (alpha {r['alpha']}, s {r['s']}): enumerated {-r['enumerated']:.4f}, theory {-r['closed']:.4f}")
    if "be_norm_growth" in res:
        print("Norm growth of the linearized BE update (Eq. be-growth):")
        for r in res["be_norm_growth"]["growth"]:
            print(f"  N_v {r['nv']}, B {r['B']}: measured {r['measured']:+.4f}, predicted {r['closed']:+.4f}")


def _validate_checks(res: dict) -> None:
    """Check numerical tolerances of the small deterministic smoke fixtures."""
    differences = []
    for name, values in res["unlearned_covariances"].items():
        for key in ("Gamma_0", "Gamma_t"):
            differences.append((f"{name}.{key}", values[key], values[key + "_theory"], 1e-11))
    for block, tolerances in {
        "cubic": {"g_s": 0.002, "g_c": 0.002, "chi1": 0.002, "chi2": 0.002},
        "be_noise": {"V_uu": 0.005, "V_tu": 0.005},
        "transverse_closure": {"K": 0.002, "Q": 0.02},
    }.items():
        finest = res["fd_convergence"][block][-1]
        for key, tolerance in tolerances.items():
            differences.append((key, finest[key], finest[key + "_closed"], tolerance))
    bracket = res["fd_convergence"]["be_renorm"][-1]
    differences.append(("BE bracket", bracket["enumerated"], bracket["closed"], 0.01))
    for name, measured, reference, tolerance in differences:
        if not math.isclose(measured, reference, rel_tol=0, abs_tol=tolerance):
            raise ValueError(f"Numerical check {name} failed: {measured:.8g} vs {reference:.8g} "
                             f"(absolute tolerance {tolerance:g})")


def cmd_list(a) -> None:
    """Print the simulation experiments with their GPU times."""
    from .experiments import EXPERIMENTS
    total = 0.0
    print(f"{'experiment':<20} {'GPU min':>8}  used for")
    for e in EXPERIMENTS.values():
        total += e.gpu_minutes
        print(f"{e.name:<20} {e.gpu_minutes:>8.0f}  {e.used_for}")
    print(f"{'total':<20} {total:>8.0f}  (NVIDIA RTX 2060; CPU runs are much slower)")


def cmd_simulate(a) -> None:
    """Re-run the named experiments (or all of them) into <out>/data."""
    from .experiments import EXPERIMENTS
    names = list(EXPERIMENTS) if "all" in a.experiments else a.experiments
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"unknown experiment(s) {unknown}; see 'reproduce.py list'")
    out = Path(a.out) / "data"
    check_output_path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = _device(a.device)
    if device == "cpu":
        print("CPU selected. Simulation time and random streams differ from the reference CUDA run.")
    for name in names:
        exp = EXPERIMENTS[name]
        print(f"== {name} (~{exp.gpu_minutes:.0f} GPU min): {exp.used_for}", flush=True)
        t0 = time.time()
        options = {"device": device, "skip_existing": a.resume}
        if name in {"phase_grid", "traces"}:
            options["cuts_dir"] = a.dependencies
        if name == "lyapunov_controls":
            options["growth_dir"] = a.dependencies
        exp.run(out, **options)
        print(f"== {name} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_compare(a) -> None:
    """Compare a directory of regenerated data with the reference data."""
    from .compare import compare_directories
    result = compare_directories(Path(a.data), Path(a.reference), atol=a.atol, rtol=a.rtol)
    if not result.passed:
        raise SystemExit(1)


def _write_manifest(out: Path, core: Path, analyses: Path, *, environment: dict | None = None) -> None:
    """Identify the source, environment, selected inputs, and rendered deliverables."""
    def inventory(root: Path, suffixes: set[str]) -> dict:
        hashes = {path.name: file_hash(path) for path in sorted(root.iterdir())
                  if path.is_file() and path.suffix in suffixes}
        return {"directory": str(root.resolve()), "sha256": hashes}

    versions = {}
    for package in ("numpy", "scipy", "matplotlib", "pandas", "torch"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    write_json(out / "manifest.json", {"source_sha256": source_hash(), "python": sys.version.split()[0],
               "packages": versions, "simulation_environment": environment,
               "core": inventory(core, {".json", ".csv", ".jsonl"}),
               "analyses": inventory(analyses, {".json", ".csv"}),
               "figures": inventory(out / "figures", {".pdf", ".png"})}, indent=2)


def cmd_paper(a) -> None:
    """Quick checks, numbers and all nineteen figures from the archived data."""
    analyses = _analyses_path(a)
    cmd_checks(argparse.Namespace(out=a.out, quick=True))
    cmd_numbers(argparse.Namespace(data=a.data, analyses=analyses, out=a.out))
    cmd_figures(argparse.Namespace(data=a.data, analyses=analyses, out=a.out, only=None))
    _write_manifest(Path(a.out), Path(a.data), analyses)


def cmd_all(a) -> None:
    """Generate supplementary data from the selected core run, then render it."""
    from . import cpu_analyses, diagnostics, equilibrium_and_controls as equilibrium, experiments

    out = Path(a.out)
    core = a.from_core if a.from_core is not None else out / "data"
    analyses = out / "data" / "analyses"
    check_output_path(analyses)
    device = _device(a.device)
    if a.from_core is None:
        cmd_simulate(argparse.Namespace(experiments=["all"], out=out, device=device, resume=a.resume,
                                        dependencies=None))
    arc = _archive(core)
    cpu_analyses.run_all_cpu_analyses(analyses, arc=arc)
    equilibrium.run_kl_cuts(analyses, device=device, skip_existing=a.resume)
    equilibrium.run_kl_phase_grid(analyses, device=device, require_cuts=True, skip_existing=a.resume)
    equilibrium.run_be_amplitude_dist(analyses, device=device, skip_existing=a.resume)
    equilibrium.run_robustness_controls(analyses, device=device, skip_existing=a.resume)
    diagnostics.run_diagnostics(arc, analyses, analyses / "diagnostics.json", device=device)
    cmd_checks(argparse.Namespace(out=a.out, quick=False))
    cmd_numbers(argparse.Namespace(data=core, analyses=analyses, out=out))
    cmd_figures(argparse.Namespace(data=core, analyses=analyses, out=out, only=None))
    _write_manifest(out, core, analyses, environment=experiments.environment(device))
    if a.verify:
        from .compare import compare_directories

        results = [compare_directories(directory, reference, atol=a.atol, rtol=a.rtol)
                   for directory, reference in ((core, config.ARCHIVE_DIR), (analyses, config.ANALYSES_DIR))]
        if not all(result.passed for result in results):
            raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of reproduce.py, one subcommand per command."""
    p = argparse.ArgumentParser(
        prog="reproduce.py",
        description="Reproduce the figures, numbers and simulations of 'Noise Effects of CD-1 "
                    "Training near the Mode-Learning Transition in Restricted Boltzmann Machines'.")
    p.add_argument("--version", action="version", version=f"cd1noise {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    data_opt = dict(default=str(config.ARCHIVE_DIR), help="core data directory (default: data/archive)")
    an_opt = dict(help="analyses directory (default: shipped analyses, or <data>/analyses for custom core data)")
    out_opt = dict(default=str(config.OUTPUT_DIR), help="output directory (default: output/)")

    s = sub.add_parser("paper", help="all 19 figures, numbers and quick checks from the archive (CPU)")
    s.add_argument("--data", **data_opt)
    s.add_argument("--analyses", **an_opt)
    s.add_argument("--out", **out_opt)
    s.set_defaults(func=cmd_paper)

    s = sub.add_parser("figures", help="draw all nineteen figures of the paper")
    s.add_argument("--data", **data_opt)
    s.add_argument("--analyses", **an_opt)
    s.add_argument("--out", **out_opt)
    s.add_argument("--only", help="comma-separated keys or stems, e.g. fig01,fig04,kl_cuts")
    s.set_defaults(func=cmd_figures)

    s = sub.add_parser("numbers", help="recompute the numbers quoted in the text")
    s.add_argument("--data", **data_opt)
    s.add_argument("--analyses", **an_opt)
    s.add_argument("--out", **out_opt)
    s.set_defaults(func=cmd_numbers)

    s = sub.add_parser("checks", help="finite-difference and Monte Carlo checks of the theory")
    s.add_argument("--out", **out_opt)
    s.add_argument("--quick", action="store_true", help="skip the Monte Carlo check of Eq. (be-growth)")
    s.set_defaults(func=cmd_checks)

    s = sub.add_parser("simulate", help="re-run simulations into <out>/data")
    s.add_argument("experiments", nargs="+", help="experiment names (see 'list') or 'all'")
    s.add_argument("--out", **out_opt)
    s.add_argument("--device", choices=["cuda", "cpu"], help="default: cuda if available")
    s.add_argument("--resume", action="store_true", help="reuse verified completed batches")
    s.add_argument("--dependencies", type=Path,
                   help="explicit directory containing prerequisite cuts or growth results")
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("compare", help="compare regenerated data with the archive")
    s.add_argument("--data", default=str(config.OUTPUT_DIR / "data"),
                   help="regenerated data (default: output/data)")
    s.add_argument("--reference", default=str(config.ARCHIVE_DIR), help="default: the archive")
    s.add_argument("--atol", type=_tolerance, default=0.0, help="absolute numerical tolerance (default: 0)")
    s.add_argument("--rtol", type=_tolerance, default=0.0, help="relative numerical tolerance (default: 0)")
    s.set_defaults(func=cmd_compare)

    s = sub.add_parser("list", help="list the simulation experiments")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("all", help="regenerate all core and supplementary results (~6–7 GPU hours)")
    s.add_argument("--out", **out_opt)
    s.add_argument("--device", choices=["cuda", "cpu"])
    s.add_argument("--from-core", type=Path, help="use already regenerated core simulations instead of simulating them")
    s.add_argument("--resume", action="store_true", help="reuse verified completed GPU batches")
    s.add_argument("--verify", action="store_true", help="compare both regenerated data trees with the release reference")
    s.add_argument("--atol", type=_tolerance, default=0.0, help="absolute tolerance for --verify (default: 0)")
    s.add_argument("--rtol", type=_tolerance, default=0.0, help="relative tolerance for --verify (default: 0)")
    s.set_defaults(func=cmd_all)
    return p


def main(argv=None) -> None:
    """Entry point of ``reproduce.py`` and of the ``cd1noise`` console script."""
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
