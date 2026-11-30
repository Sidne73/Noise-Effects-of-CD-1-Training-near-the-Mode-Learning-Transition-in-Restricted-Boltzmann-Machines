"""The simulations behind the paper: protocols, seeds and output files.

Every archived data file in ``data/archive`` was produced by one of the experiments below,
with the seeds written here.  Re-running an experiment writes files with the same names
and the same format into an output directory, so the figures and numbers can be redrawn
from the regenerated data and compared with the archive (``reproduce.py compare``).

=====================  =======================================================  ===========
experiment             data (paper figures and sections)                        GPU time*
=====================  =======================================================  ===========
``cuts``               25 mode strengths x 9 minibatch sizes x 3 estimators      ~30 min
                       (Figs. 1, 3, 6(b-e), 9, 10; App. D)
``phase_grid``         73 x 16 grid, per machine (Figs. 2, 6(a))                ~70 min
``sizes``              four size scans (Figs. 4, 7)                              ~2 h
``kappa_test``         fixed kappa at eps = 0.01, 0.04 (Fig. 9)                  ~10 min
``traces``             time traces of the cut runs (Fig. 8)                      ~25 min
``constant_noise``     constant-noise and spike-only controls (Fig. 10)          ~40 min
``lyapunov``           BE growth rates (Fig. 5)                                  ~5 min
``lyapunov_controls``  spike-only / aligned / isotropic controls (Sec. 6.1)       ~2 min
``spike_sector``       quartic Metropolis and cubic Langevin at lambda_c (D.4)   ~3 min
=====================  =======================================================  ===========

*measured on an NVIDIA RTX 2060 (PyTorch 2.5.1, CUDA 12.1); about 5 h in total.

Seed conventions (all deterministic):

* cut runs and their traces:  SEED_BASE[est] + 1000 B + 37 N_v + N_h
* size scans:                 SEED_BASE[est] + 500 000 + 1000 B + 37 N_v + N_h
* kappa test:                 cut seed + 700 000 (kappa = 2.5e-3) or + 800 000 (kappa = 1e-2)
* constant noise:             cut seed + 900 000 (full) or + 950 000 (spike only)
* phase grid:                 20 000 000 + 1 000 000 i_est + 1000 B  (i_est = 1, 2, 3)
* BE growth rates:            7000 + B;  controls: 7500 + 10 B + (0, 1, 2) for (spike, aligned, iso)
* spike-sector checks:        7

with SEED_BASE = {AS: 1 000 000, NE (FC): 2 000 000, BE (BC): 3 000 000}.
"""
from __future__ import annotations

import csv
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from . import config, theory
from .config import BATCHES, ESTIMATORS, FINE_BATCHES, LABEL, N_H, N_V, SEED_BASE
from .provenance import atomic_output, artifact_is_current, file_hash, source_hash, write_json

#: Mode strengths of the BE growth-rate runs of Fig. 5.
LYAPUNOV_LAMBDAS = (1.14, 1.17, 1.20, 1.22, 1.24, 1.26, 1.28, 1.32)
#: The size scans of Figs. 4 and 7: (scan, N_v, N_h, B).  The 12 x 6 machine at B = 8 is
#: the cut run and is not repeated.
SIZE_CONFIGS = ([("A", 12, nh, 8) for nh in (2, 3, 12, 24, 48)]
                + [("B", nv, 6, 8) for nv in (6, 8, 24, 48, 96)]
                + [("C", nv, nv // 2, 8) for nv in (6, 24, 48, 96)]
                + [("D", nv, nv // 2, 2 * nv // 3) for nv in (6, 24, 48, 96)])
#: kappa test of Fig. 9: (eps, B, seed offset); the eps = 0.02 member is the cut run.
KAPPA_TESTS = ((0.01, 4, 700_000), (0.04, 16, 700_000),      # kappa = 2.5e-3
               (0.01, 1, 800_000), (0.04, 4, 800_000))       # kappa = 1e-2
#: Constant-noise controls: (estimator, N_v, B); N_v = 96 tests the transverse attenuation.
CONSTANT_NOISE_RUNS = ([(est, 12, b) for est in ("AS", "FC") for b in (1, 2, 4, 8)]
                       + [("AS", 96, 8)])
#: Columns of the per-machine phase-grid CSV files.
PHASE_GRID_OBS = ["ell", "Pu", "Pt", "coh", "ov", "top", "tau", "excess"]
PHASE_GRID_HALVES = ["Pu_half0", "Pu_half1", "ell_half0", "ell_half1"]
PHASE_GRID_COLUMNS = (["source", "estimator", "label", "n_visible", "n_hidden", "eps", "batch",
                       "kappa", "rho", "steps", "window", "eval_every", "n_rec", "sigma0", "dtype",
                       "seed", "replica", "lam_u"] + PHASE_GRID_OBS + PHASE_GRID_HALVES)


@lru_cache(maxsize=1)
def _cuda_driver_version() -> str | None:
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return None
    try:
        result = subprocess.run([tool, "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.splitlines()[0].strip() if result.stdout.strip() else None


def environment(device: str | None = None) -> dict:
    """Record the effective device and numerical settings for this process."""
    import torch
    from scipy import __version__ as scipy_version

    chosen = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu = None
    if chosen.type == "cuda":
        index = chosen.index if chosen.index is not None else torch.cuda.current_device()
        chosen = torch.device("cuda", index)
        gpu = torch.cuda.get_device_name(chosen)
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "numpy": np.__version__, "scipy": scipy_version,
            "cuda": torch.version.cuda if gpu is not None else None,
            "cuda_driver": _cuda_driver_version() if gpu is not None else None,
            "device": str(chosen), "gpu": gpu, "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "source_sha256": source_hash()}


def cut_seed(est: str, batch: int, nv: int = N_V, nh: int = N_H) -> int:
    """Seed of the cut run (and of its traced repeat); the kappa-test and constant-noise
    runs add fixed offsets to it."""
    return SEED_BASE[est] + 1000 * batch + 37 * nv + nh


def reference_config(est: str, batch: int, seed: int, nv: int = N_V, nh: int = N_H,
                     eps: float = config.EPS, lambdas=None):
    """The reference protocol of Appendix D.1 for one batch of machines."""
    from .simulation import RunConfig
    return RunConfig(estimator=est, n_visible=nv, n_hidden=nh,
                     lambdas=list(lambdas if lambdas is not None else config.cut_lambdas()),
                     replicas=config.REPLICAS, eps=eps, batch=batch, rho=config.RHO,
                     steps=config.STEPS, window=config.WINDOW, eval_every=config.EVAL_EVERY,
                     n_rec=config.N_REC, sigma0=config.SIGMA0, seed=seed)


def _training_signature(cfg, device, **options) -> dict:
    return {"config": asdict(cfg), "environment": environment(device), **options}


def _log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def run_cuts(out: Path, device: str | None = None, skip_existing: bool = False) -> None:
    """The 25-point cut runs: heatmap_{est}_B{B}_nv12_nh6.json."""
    from .simulation import summarize, train
    for est in ESTIMATORS:
        for b in BATCHES:
            path = out / f"heatmap_{est}_B{b}_nv{N_V}_nh{N_H}.json"
            cfg = reference_config(est, b, cut_seed(est, b))
            signature = _training_signature(cfg, device)
            if skip_existing and artifact_is_current(path, signature):
                _log(f"{path.name}: resumed")
                continue
            t0 = time.time()
            res = summarize(train(cfg, device), cfg)
            res["runtime_s"] = time.time() - t0
            res["environment"] = signature["environment"]
            write_json(path, res, signature=signature)
            _log(f"{path.name}: {res['runtime_s']:.0f} s")


def _fmt(v) -> str:
    if v is None:
        return ""
    v = float(v)
    return "" if math.isnan(v) else format(v, ".9g")


def _phase_protocol() -> dict:
    return {"n_visible": N_V, "n_hidden": N_H, "eps": config.EPS, "rho": config.RHO,
            "steps": config.STEPS, "window": config.WINDOW, "eval_every": config.EVAL_EVERY,
            "n_rec": config.N_REC, "sigma0": config.SIGMA0, "dtype": "float32"}


def _phase_row(source, est, b, seed, replica, lam, values) -> dict:
    row = {"source": source, "estimator": est, "label": LABEL[est], **_phase_protocol(), "batch": b,
           "kappa": format(config.EPS / b, ".9g"), "seed": int(seed), "replica": int(replica),
           "lam_u": format(float(lam), ".6g")}
    for k in PHASE_GRID_OBS + PHASE_GRID_HALVES:
        row[k] = _fmt(values.get(k))
    return row


def run_phase_grid(out: Path, device: str | None = None, cuts_dir: Path | None = None,
                   estimators=ESTIMATORS, *, skip_existing: bool = False) -> None:
    """The phase diagrams on the 73 x 16 grid: phase_grid_{est}_nv12_nh6.csv, one row per machine.

    At the nine cut minibatch sizes the 25 cut mode strengths are imported from the cut runs
    (source ``heatmap_v1``, from ``cuts_dir`` or the output directory) and only the other
    48 are simulated; at the seven other sizes all
    73 mode strengths are simulated.  Each (estimator, B) is one run with 16 replicas.
    A JSONL run log records the fine runs and identifies the imported cuts.
    """
    from .simulation import train
    cut_grid = {round(l, 4) for l in config.cut_lambdas()}
    fine = config.fine_lambdas()
    for est in estimators:
        i_est = {"AS": 1, "FC": 2, "BC": 3}[est]
        path = out / f"phase_grid_{est}_nv{N_V}_nh{N_H}.csv"
        log_path = out / f"phase_grid_runs_{est}.jsonl"
        cuts = {b: (cuts_dir or out) / f"heatmap_{est}_B{b}_nv{N_V}_nh{N_H}.json" for b in BATCHES}
        inputs = {str(src.resolve()): file_hash(src) for src in cuts.values()}
        run_env = environment(device)
        signature = {"environment": run_env, "protocol": _phase_protocol(), "inputs": inputs}
        if skip_existing and artifact_is_current(path, signature) and artifact_is_current(log_path, signature):
            _log(f"{path.name}: resumed")
            continue
        rows, runs = [], []
        for b, src in cuts.items():
            cut = reference_config(est, b, cut_seed(est, b))
            if cuts_dir is None and not artifact_is_current(src, _training_signature(cut, device)):
                raise ValueError(f"Cut input is stale or lacks a completion record: {src}. "
                                 "Regenerate cuts or select an external source with --dependencies.")
            d = json.loads(src.read_text(encoding="utf-8"))
            expected = asdict(cut)
            if any(d["config"].get(k) != v for k, v in expected.items()) or d["lambdas"] != expected["lambdas"]:
                raise ValueError(f"Cut input does not match the phase-grid protocol: {src}")
            for i, lam in enumerate(d["lambdas"]):
                for rep in range(int(d["config"]["replicas"])):
                    vals = {k: d[k + "_rep"][i][rep] for k in PHASE_GRID_OBS}
                    rows.append(_phase_row("heatmap_v1", est, b, d["config"]["seed"], rep,
                                           round(lam, 6), vals))
        for b in FINE_BATCHES:
            lams = [l for l in fine if round(l, 4) not in cut_grid] if b in BATCHES else fine
            seed = 20_000_000 + 1_000_000 * i_est + 1000 * b
            cfg = reference_config(est, b, seed, lambdas=lams)
            t0 = time.time()
            res = train(cfg, device)
            elapsed = time.time() - t0
            runs.append({"estimator": est, "batch": b, "seed": seed, "replicas": cfg.replicas,
                         "lambdas": lams, "runtime_s": elapsed, "source": "phase_grid_v44",
                         "protocol": _phase_protocol(), "environment": run_env, "cut_inputs_sha256": inputs})
            for i, lam in enumerate(lams):
                for rep in range(cfg.replicas):
                    rows.append(_phase_row("phase_grid_v44", est, b, seed, rep, lam,
                                           {k: res[k][i, rep] for k in PHASE_GRID_OBS + PHASE_GRID_HALVES}))
            _log(f"  {LABEL[est]} B={b}: {len(lams)} lambdas, {elapsed:.0f} s")
        with atomic_output(path, signature=signature) as temporary:
            with temporary.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=PHASE_GRID_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
        with atomic_output(log_path, signature=signature) as temporary:
            lines = "\n".join(json.dumps(run, allow_nan=False) for run in runs)
            temporary.write_text(lines + "\n", encoding="utf-8")
        _log(f"{path.name}: {len(rows)} machines")


def run_sizes(out: Path, device: str | None = None, skip_existing: bool = False) -> None:
    """The size scans: sizes_{est}_B{B}_nv{nv}_nh{nh}.json."""
    from .simulation import summarize, train
    for est in ESTIMATORS:
        done = set()
        for tag, nv, nh, b in SIZE_CONFIGS:
            path = out / f"sizes_{est}_B{b}_nv{nv}_nh{nh}.json"
            if (nv, nh, b) in done:
                continue
            done.add((nv, nh, b))
            cfg = reference_config(est, b, SEED_BASE[est] + 500_000 + 1000 * b + 37 * nv + nh,
                                   nv=nv, nh=nh)
            signature = _training_signature(cfg, device, scan=tag)
            if skip_existing and artifact_is_current(path, signature):
                continue
            t0 = time.time()
            res = summarize(train(cfg, device), cfg)
            res.update(runtime_s=time.time() - t0, environment=signature["environment"], scan=tag)
            write_json(path, res, signature=signature)
            _log(f"{path.name}: {res['runtime_s']:.0f} s")


def run_kappa_test(out: Path, device: str | None = None, skip_existing: bool = False) -> None:
    """Fixed kappa at eps = 0.01 and 0.04: kappatest_eps{eps}_{est}_B{B}_nv12_nh6.json."""
    from .simulation import summarize, train
    for est in ESTIMATORS:
        for eps, b, offset in KAPPA_TESTS:
            path = out / f"kappatest_eps{eps}_{est}_B{b}_nv{N_V}_nh{N_H}.json"
            cfg = reference_config(est, b, cut_seed(est, b) + offset, eps=eps)
            signature = _training_signature(cfg, device)
            if skip_existing and artifact_is_current(path, signature):
                continue
            t0 = time.time()
            res = summarize(train(cfg, device), cfg)
            res.update(runtime_s=time.time() - t0, environment=signature["environment"])
            write_json(path, res, signature=signature)
            _log(f"{path.name}: {res['runtime_s']:.0f} s")


def run_traces(out: Path, device: str | None = None, skip_existing: bool = False,
               *, cuts_dir: Path | None = None) -> None:
    """Time traces of the cut runs (same seeds): traces_{est}_B{B}_nv12_nh6.json."""
    from .simulation import train_traced
    for est in ESTIMATORS:
        for b in BATCHES:
            path = out / f"traces_{est}_B{b}_nv{N_V}_nh{N_H}.json"
            cfg = reference_config(est, b, cut_seed(est, b))
            ref = (cuts_dir or out) / f"heatmap_{est}_B{b}_nv{N_V}_nh{N_H}.json"
            ref_hash = file_hash(ref) if ref.is_file() else None
            signature = _training_signature(cfg, device, cut_sha256=ref_hash)
            if skip_existing and artifact_is_current(path, signature):
                continue
            t0 = time.time()
            res = train_traced(cfg, device=device)
            res.update(runtime_s=time.time() - t0, environment=signature["environment"], cut_sha256=ref_hash)
            if ref_hash is not None:
                r = json.loads(ref.read_text(encoding="utf-8"))
                res["max_abs_diff_vs_archive"] = {
                    k: float(np.max(np.abs(np.subtract(res[k], r[k])))) for k in ("ell", "Pu")}
            write_json(path, res, signature=signature)
            _log(f"{path.name}: {res['runtime_s']:.0f} s")


def run_constant_noise(out: Path, device: str | None = None, skip_existing: bool = False) -> None:
    """Constant-noise and spike-only controls: constnoise[_spike]_{est}_B{B}_nv{nv}_nh6.json."""
    from .simulation import train_constant_noise
    for spike_only in (False, True):
        tag = "constnoise_spike" if spike_only else "constnoise"
        for est, nv, b in CONSTANT_NOISE_RUNS:
            path = out / f"{tag}_{est}_B{b}_nv{nv}_nh{N_H}.json"
            seed = cut_seed(est, b, nv) + (950_000 if spike_only else 900_000)
            cfg = reference_config(est, b, seed, nv=nv)
            signature = _training_signature(cfg, device, drift_batch=512, spike_only=spike_only)
            if skip_existing and artifact_is_current(path, signature):
                continue
            t0 = time.time()
            res = train_constant_noise(cfg, 512, spike_only=spike_only, device=device)
            res.update(runtime_s=time.time() - t0, spike_only=spike_only, environment=signature["environment"])
            write_json(path, res, signature=signature)
            _log(f"{path.name}: {res['runtime_s']:.0f} s")


def run_lyapunov(out: Path, device: str | None = None, *, skip_existing: bool = False) -> None:
    """BE growth rates and maximum final spike power for Fig. 7."""
    from .simulation import be_growth_rate
    growth = out / f"lyapunov_bc_nv{N_V}_nh{N_H}.json"
    maxima = out / f"lyapunov_bc_maxPu_nv{N_V}_nh{N_H}.json"
    signature = {"environment": environment(device)}
    if skip_existing and artifact_is_current(growth, signature) and artifact_is_current(maxima, signature):
        _log(f"{growth.name}: resumed")
        return
    rows, max_pu = [], {}
    for b in (1, 2, 4, 8, 16):
        t0 = time.time()
        res = be_growth_rate(N_V, N_H, LYAPUNOV_LAMBDAS, 64, config.EPS, b, config.RHO,
                             steps=4000, sigma0=1e-6, burn=500, seed=7000 + b, device=device)
        kappa = config.EPS / b
        for i, lam in enumerate(LYAPUNOV_LAMBDAS):
            delta = lam - 1.0 - config.RHO
            v_uu = theory.couplings(lam)["V_uu"]
            # gamma_pred keeps the O(eps) discrete-time term of the archive; Fig. 5 draws the
            # continuous-time prediction delta - kappa V_uu / 2 of Eq. (lyapunov).
            rows.append({"B": b, "kappa": kappa, "lam": lam, "delta": delta,
                         "gamma": res["gamma"][i], "gamma_se": res["gamma_se"][i],
                         "gamma_pred": delta - kappa * v_uu / 2.0 - config.EPS * delta ** 2 / 2.0,
                         "gamma_det": delta, "v2": v_uu})
        max_pu[f"B{b}"] = {"max_final_Pu": res["max_final_Pu"]}
        _log(f"BE growth rates, B={b}: {time.time() - t0:.0f} s")
    write_json(growth, rows, signature=signature)
    write_json(maxima, max_pu, signature=signature)


def run_lyapunov_controls(out: Path, device: str | None = None, *, growth_dir: Path | None = None,
                          skip_existing: bool = False) -> None:
    """Controls of the BE growth rates at B = 1, 2, 4: lyapunov_bc_controls_nv12_nh6.json."""
    from .simulation import be_growth_rate
    arch_path = (growth_dir or out) / f"lyapunov_bc_nv{N_V}_nh{N_H}.json"
    path = out / f"lyapunov_bc_controls_nv{N_V}_nh{N_H}.json"
    run_env = environment(device)
    if growth_dir is None and not artifact_is_current(arch_path, {"environment": run_env}):
        raise ValueError(f"Growth input is stale or lacks a completion record: {arch_path}. "
                         "Regenerate lyapunov or select an external source with --dependencies.")
    signature = {"environment": run_env, "growth_sha256": file_hash(arch_path)}
    if skip_existing and artifact_is_current(path, signature):
        return
    arch = json.loads(arch_path.read_text(encoding="utf-8"))
    res_all = {"protocol": "64 machines, float64, sigma0 1e-6, 4000 steps, fit t in [10, 80]; "
                           "seed 7500 + 10 B + {spike: 0, aligned: 1, iso: 2}", "environment": run_env}
    for k, mode in enumerate(("spike", "aligned", "iso")):
        for b in (1, 2, 4):
            res = be_growth_rate(N_V, N_H, LYAPUNOV_LAMBDAS, 64, config.EPS, b, config.RHO,
                                 seed=7500 + 10 * b + k, mode=mode, device=device)
            rows = []
            for i, lam in enumerate(LYAPUNOV_LAMBDAS):
                delta = lam - 1.0 - config.RHO
                pred = (delta - config.EPS / b * theory.couplings(lam)["V_uu"] / 2.0
                        - config.EPS * delta ** 2 / 2.0)
                a = [q for q in arch if q["B"] == b and abs(q["lam"] - lam) < 1e-9][0]
                row = {"lam": lam, "gamma": res["gamma"][i], "se": res["gamma_se"][i],
                       "pred": pred, "arch_gamma": a["gamma"], "arch_se": a["gamma_se"]}
                for key in ("gamma_perp", "gamma_perp_se", "log_ratio_start", "log_ratio_end"):
                    if key in res:
                        row[key] = res[key][i]
                rows.append(row)
            res_all[f"{mode}_B{b}"] = rows
            _log(f"control {mode} B={b} done")
    write_json(path, res_all, signature=signature, indent=1)


def run_spike_sector(out: Path, device: str | None = None, *, skip_existing: bool = False) -> None:
    """Quartic Metropolis and cubic Langevin at lambda_c: cubic_langevin_lamc_nv12_nh6.json."""
    from .simulation import spike_sector_checks
    path = out / f"cubic_langevin_lamc_nv{N_V}_nh{N_H}.json"
    signature = {"environment": environment(device)}
    if skip_existing and artifact_is_current(path, signature):
        return
    c = theory.couplings(config.LAMBDA_C)
    res = spike_sector_checks(c["g_s"], c["g_c"],
                              lambda kappa, est: theory.hartree_spike_power(config.LAMBDA_C, kappa, est),
                              device=device)
    res["environment"] = signature["environment"]
    write_json(path, res, signature=signature, indent=1)


@dataclass(frozen=True)
class Experiment:
    """One reproducible simulation and the paper results it feeds."""

    name: str
    run: Callable
    used_for: str
    gpu_minutes: float


EXPERIMENTS: dict[str, Experiment] = {e.name: e for e in (
    Experiment("cuts", run_cuts, "Figs. 1, 3, 6, 9, 10, 17, 18", 30),
    Experiment("phase_grid", run_phase_grid, "Figs. 2 and 9(a); App. E.1–E.2", 70),
    Experiment("sizes", run_sizes, "Figs. 6, 10, 13(c), 14(b)", 120),
    Experiment("kappa_test", run_kappa_test, "Fig. 17; App. E.3", 10),
    Experiment("traces", run_traces, "Fig. 15; App. E.2", 25),
    Experiment("constant_noise", run_constant_noise, "Fig. 18; App. E.4", 40),
    Experiment("lyapunov", run_lyapunov, "Fig. 7; Sec. 6.1", 5),
    Experiment("lyapunov_controls", run_lyapunov_controls, "Sec. 6.1; App. E.1", 2),
    Experiment("spike_sector", run_spike_sector, "App. E.4", 3),
)}
