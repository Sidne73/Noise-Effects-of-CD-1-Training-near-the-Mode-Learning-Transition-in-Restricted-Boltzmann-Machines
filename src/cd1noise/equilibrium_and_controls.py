"""GPU simulations for equilibrium KL/ell_eq, BE amplitude statistics, and robustness controls.

Implements:
- ``run_kl_cuts`` and ``run_kl_phase_grid``: exact equilibrium learnability ell_eq
  and exact KL divergence D_KL(p_data || p_Theta) alongside ell, P_u, P_t on the 12 x 6
  cuts and full 73 x 16 phase diagrams (Sec. 5.3.1, Figs. 4-5).
- ``run_be_amplitude_dist``: stationary distribution of the BE spike amplitude alpha
  and first moment <|x_a|> near and above lambda_s, testing the generalized-Gamma density
  Eq. (be-density) (Sec. 6.2, Fig. 8).
- ``run_robustness_controls`` (Appendix E.5, Fig. 19):
    (1) trained visible and hidden biases (b, c updated by CD-1);
    (2) uncentered {0, 1} BE positive control at matched lambda_c and effective kappa;
    (3) smaller weight decay rho_W = 0.05 (lambda_c = 1.05).

Run via ``python run_equilibrium_and_controls.py --help`` from ``cd1-rbm-noise/``.
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import config, experiments, theory
from .provenance import atomic_output, artifact_is_current, file_hash, write_json
from .simulation import (
    OBSERVABLES,
    RunConfig,
    _machines,
    _replica_statistics,
    _weight_observables,
    _window_averages,
    cd1_update,
    default_device,
    measure,
    sample_data,
    sample_spins,
)

KL_OBS = OBSERVABLES + ("ell_eq", "kl", "kl_unif", "kl_rel")


# ---------------------------------------------------------------------------
# Exact 12 x 6 equilibrium observables (ell_eq and KL divergence) on GPU
# ---------------------------------------------------------------------------
def _all_spin_states_torch(nv: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    """All 2^{nv} visible spin states in {-1, +1}, shape (2^{nv}, nv)."""
    idx = torch.arange(1 << nv, device=device)
    shifts = torch.arange(nv, device=device)
    bits = ((idx[:, None] >> shifts[None, :]) & 1).to(dtype)
    return 2.0 * bits - 1.0


def _exact_data_log_probs(v_all: torch.Tensor, m0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact p_data(v) and log p_data(v) for every machine's m0, shapes (M, 2^{nv}) in float64."""
    nv = v_all.shape[1]
    k_plus = 0.5 * (nv + v_all.double().sum(dim=1))  # (2^{nv},)
    k_minus = nv - k_plus
    m0_exact = m0.double()[:, None]
    m0_d = m0_exact.clamp(0.0, 1.0 - 1e-12)  # (M, 1)
    log_p = torch.log(0.5 * (1.0 + m0_d))
    log_q = torch.log(0.5 * (1.0 - m0_d))
    lp_plus = k_plus[None, :] * log_p + k_minus[None, :] * log_q
    lp_minus = k_plus[None, :] * log_q + k_minus[None, :] * log_p
    log_pdata = torch.logaddexp(lp_plus, lp_minus) - math.log(2.0)
    log_pdata = log_pdata - torch.logsumexp(log_pdata, dim=1, keepdim=True)
    # At lambda=N_v the data law has exactly two support points.
    endpoint = torch.full_like(k_plus, -torch.inf).masked_fill((k_plus == 0) | (k_minus == 0), -math.log(2.0))
    log_pdata = torch.where(m0_exact == 1, endpoint, log_pdata)
    return torch.exp(log_pdata), log_pdata


@torch.no_grad()
def measure_exact_equilibrium(
    w: torch.Tensor,
    v_all: torch.Tensor,
    p_data: torch.Tensor,
    log_pdata: torch.Tensor,
    lam: torch.Tensor,
    b_vis: torch.Tensor | None = None,
    c_hid: torch.Tensor | None = None,
    chunk: int = 64,
) -> dict[str, torch.Tensor]:
    """Exact equilibrium learnability ell_eq and exact KL(p_data || p_Theta) by full visible sum.

    Exact for any N_v <= 14 (for N_v = 12, 2^{12} = 4096 states). Runs in float64 for accuracy.
    """
    m, nv, nh = w.shape
    device = w.device
    v_d = v_all.double()  # (2^nv, nv)
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=torch.float64)
    x_all = v_d @ u  # (2^nv,)
    x2_all = x_all * x_all

    ell_eq = torch.empty(m, device=device, dtype=torch.float64)
    kl = torch.empty(m, device=device, dtype=torch.float64)
    kl_unif = torch.empty(m, device=device, dtype=torch.float64)
    kl_rel = torch.empty(m, device=device, dtype=torch.float64)
    log_unif = -nv * math.log(2.0)

    for start in range(0, m, chunk):
        end = min(m, start + chunk)
        wc = w[start:end].double()  # (c, nv, nh)
        z = torch.einsum("vi,cia->cva", v_d, wc)
        if c_hid is not None:
            z = z + c_hid[start:end].double()[:, None, :]
        # sum_a log(2 cosh z_a) = sum_a (|z_a| + softplus(-2 |z_a|))
        az = torch.abs(z)
        log_u = (az + F.softplus(-2.0 * az)).sum(dim=2)  # (c, 2^nv)
        if b_vis is not None:
            log_u = log_u + torch.einsum("vi,ci->cv", v_d, b_vis[start:end].double())
        log_peq = log_u - torch.logsumexp(log_u, dim=1, keepdim=True)
        peq = torch.exp(log_peq)

        pd_c = p_data[start:end]
        lpd_c = log_pdata[start:end]
        kl_c = torch.where(pd_c > 0, pd_c * (lpd_c - log_peq), 0.0).sum(dim=1)
        kl_u_c = torch.where(pd_c > 0, pd_c * (lpd_c - log_unif), 0.0).sum(dim=1)

        ex = peq @ x_all
        ex2 = peq @ x2_all
        var_u = ex2 - ex * ex
        lam_c = lam[start:end].double()

        ell_eq[start:end] = ((var_u - 1.0) / (lam_c - 1.0)).masked_fill(lam_c == 1, torch.nan)
        kl[start:end] = kl_c
        kl_unif[start:end] = kl_u_c
        kl_rel[start:end] = (1.0 - kl_c / kl_u_c.clamp(min=1e-15)).masked_fill(lam_c == 1, torch.nan)

    return {"ell_eq": ell_eq, "kl": kl, "kl_unif": kl_unif, "kl_rel": kl_rel}


@torch.no_grad()
def train_with_kl(
    cfg: RunConfig,
    train_biases: bool = False,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Train RBM batch and accumulate all standard observables plus exact ell_eq and KL."""
    device = device or default_device()
    gen, dt, lam_m, m0, estimator = _machines(cfg, device)
    if cfg.n_visible > 14:
        raise ValueError("exact equilibrium requires n_visible <= 14")

    nl, r, nv, nh = len(cfg.lambdas), cfg.replicas, cfg.n_visible, cfg.n_hidden
    m = nl * r
    w = cfg.sigma0 * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)
    b_vis = torch.zeros((m, nv), device=device, dtype=dt) if train_biases else None
    c_hid = torch.zeros((m, nh), device=device, dtype=dt) if train_biases else None

    v_all = _all_spin_states_torch(nv, device, dt)
    p_data, log_pdata = _exact_data_log_probs(v_all, m0)

    acc = {k: torch.zeros(m, device=device, dtype=torch.float64) for k in KL_OBS}
    if train_biases:
        acc["b_rms"] = torch.zeros(m, device=device, dtype=torch.float64)
        acc["c_rms"] = torch.zeros(m, device=device, dtype=torch.float64)

    count = 0
    start = cfg.steps - cfg.window
    for step in range(cfg.steps):
        v0, _ = sample_data(m0, cfg.batch, nv, gen)
        if not train_biases:
            g = cd1_update(w, v0, estimator, gen)
            w.add_(cfg.eps * (g - cfg.rho * w))
        else:
            b_sz = v0.shape[1]
            t0 = torch.tanh(v0 @ w + c_hid[:, None, :])
            h0 = sample_spins(0.5 * (1.0 + t0), gen)
            v1 = sample_spins(0.5 * (1.0 + torch.tanh(h0 @ w.transpose(1, 2) + b_vis[:, None, :])), gen)
            t1 = torch.tanh(v1 @ w + c_hid[:, None, :])
            if estimator == "AS":
                pos, neg = h0, sample_spins(0.5 * (1.0 + t1), gen)
            elif estimator == "FC":
                pos, neg = h0, t1
            else:
                pos, neg = t0, t1
            gw = (v0.transpose(1, 2) @ pos - v1.transpose(1, 2) @ neg) / b_sz
            gb = (v0 - v1).mean(dim=1)
            gc = (pos - neg).mean(dim=1)
            w.add_(cfg.eps * (gw - cfg.rho * w))
            b_vis.add_(cfg.eps * gb)
            c_hid.add_(cfg.eps * gc)

        if step >= start and (step - start) % cfg.eval_every == 0:
            if not train_biases:
                obs = measure(w, m0, lam_m, cfg.n_rec, gen)
            else:
                obs = _measure_with_biases(w, b_vis, c_hid, m0, lam_m, cfg.n_rec, gen)
            eq_obs = measure_exact_equilibrium(w, v_all, p_data, log_pdata, lam_m, b_vis, c_hid)
            for k in OBSERVABLES:
                acc[k] += obs[k].double()
            for k in ("ell_eq", "kl", "kl_unif", "kl_rel"):
                acc[k] += eq_obs[k]
            if train_biases:
                acc["b_rms"] += torch.sqrt((b_vis.double() ** 2).mean(dim=1))
                acc["c_rms"] += torch.sqrt((c_hid.double() ** 2).mean(dim=1))
            count += 1

    out = _window_averages(acc, count, (nl, r))
    out["n_eval"] = count
    return out


@torch.no_grad()
def _measure_with_biases(
    w: torch.Tensor,
    b_vis: torch.Tensor,
    c_hid: torch.Tensor,
    m0: torch.Tensor,
    lam: torch.Tensor,
    n_rec: int,
    gen: torch.Generator,
    chunk: int = 1024,
) -> dict[str, torch.Tensor]:
    """Same as simulation.measure, accounting for nonzero visible/hidden biases in one-step reconstruction."""
    m, nv, _ = w.shape
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=w.device, dtype=w.dtype)
    powers = _weight_observables(w, u)

    sq = torch.zeros(m, device=w.device, dtype=torch.float64)
    su = torch.zeros(m, device=w.device, dtype=torch.float64)
    sx = torch.zeros(m, device=w.device, dtype=torch.float64)
    done = 0
    while done < n_rec:
        n = min(chunk, n_rec - done)
        v0, s = sample_data(m0, n, nv, gen)
        h0 = sample_spins(0.5 * (1.0 + torch.tanh(v0 @ w + c_hid[:, None, :])), gen)
        tau = torch.tanh(h0 @ w.transpose(1, 2) + b_vis[:, None, :])
        ut = (tau @ u).double()
        sq += (ut * ut - (tau.double() ** 2).sum(2) / nv).sum(1)
        su += ut.sum(1)
        sx += (s[..., 0] * ut).sum(1)
        done += n
    mean_u = su / n_rec
    # Var(X^1) - 1 = E[(X^1)^2] - (E[X^1])^2 - 1 = sq/n_rec - mean_u^2
    excess = (sq / n_rec - mean_u * mean_u).to(w.dtype)
    signed_reproduction = ((sx / n_rec) / (m0 * math.sqrt(nv))).to(w.dtype)
    return {**powers, "ell": excess / (lam - 1.0), "tau": signed_reproduction, "excess": excess}


def _summarize_kl(per_machine: dict, cfg: RunConfig, extra_keys: tuple[str, ...] = ()) -> dict:
    out = {"config": asdict(cfg), "lambdas": [float(x) for x in cfg.lambdas],
           "n_eval": int(per_machine["n_eval"])}
    out.update(_replica_statistics(per_machine, KL_OBS + extra_keys))
    return out


# ---------------------------------------------------------------------------
# Exact KL divergence and ell_eq on 12 x 6 cuts and full 73 x 16 phase grid (Sec. 5.3.1)
# ---------------------------------------------------------------------------
def _signature(task: str, environment: dict, **protocol) -> dict:
    return {"task": task, "environment": environment, "protocol": protocol}


def run_kl_cuts(out: Path, batches=config.BATCHES, device: str | None = None, skip_existing: bool = False) -> None:
    """Re-run 12 x 6 cut runs recording exact ell_eq and KL, optionally resuming verified outputs."""
    device = device or default_device()
    environment = experiments.environment(device)
    out.mkdir(parents=True, exist_ok=True)
    for est in config.ESTIMATORS:
        for b in batches:
            path = out / f"kl_cuts_{est}_B{b}_nv{config.N_V}_nh{config.N_H}.json"
            cfg = experiments.reference_config(est, b, experiments.cut_seed(est, b))
            signature = _signature("kl_cut", environment, config=asdict(cfg))
            if skip_existing and artifact_is_current(path, signature):
                continue
            t0 = time.time()
            res = _summarize_kl(train_with_kl(cfg, train_biases=False, device=device), cfg)
            res["runtime_s"] = time.time() - t0
            res["environment"] = environment
            write_json(path, res, signature=signature)
            print(f"  {path.name}: {res['runtime_s']:.1f} s", flush=True)


def run_kl_phase_grid(out: Path, device: str | None = None, estimators=config.ESTIMATORS,
                      skip_existing: bool = False, require_cuts: bool = False) -> None:
    """Run KL phase grids. Import verified cuts to reconstruct the archived RNG grouping."""
    device = device or default_device()
    environment = experiments.environment(device)
    out.mkdir(parents=True, exist_ok=True)
    cut_grid = {round(l, 4) for l in config.cut_lambdas()}
    fine = config.fine_lambdas()
    cols = ["estimator", "label", "batch", "kappa", "seed", "replica", "lam_u"] + list(KL_OBS)

    for est in estimators:
        i_est = {"AS": 1, "FC": 2, "BC": 3}[est]
        path = out / f"kl_phase_grid_{est}_nv{config.N_V}_nh{config.N_H}.csv"
        cuts = {}
        for b in config.BATCHES:
            src = out / f"kl_cuts_{est}_B{b}_nv{config.N_V}_nh{config.N_H}.json"
            cfg = experiments.reference_config(est, b, experiments.cut_seed(est, b))
            if artifact_is_current(src, _signature("kl_cut", environment, config=asdict(cfg))):
                cuts[b] = src
            elif require_cuts:
                raise ValueError(f"{src} is missing or unverified. Run kl_cuts first on the same device.")
            else:
                print(f"  {src.name} is unverified or unavailable. Using one full-grid batch at B={b}.", flush=True)
        signature = _signature("kl_phase_grid", environment, estimator=est,
                               cuts={str(b): file_hash(src) for b, src in cuts.items()})
        if skip_existing and artifact_is_current(path, signature):
            print(f"  {path.name} verified, skipped", flush=True)
            continue
        rows = []
        for b, src in cuts.items():
            d = json.loads(src.read_text(encoding="utf-8"))
            for i, lam in enumerate(d["lambdas"]):
                for rep in range(int(d["config"]["replicas"])):
                    row = {"estimator": est, "label": config.LABEL[est], "batch": b,
                           "kappa": config.EPS / b, "seed": d["config"]["seed"],
                           "replica": rep, "lam_u": round(lam, 6)}
                    for k in KL_OBS:
                        row[k] = d[k + "_rep"][i][rep]
                    rows.append(row)
        for b in config.FINE_BATCHES:
            lams = [l for l in fine if round(l, 4) not in cut_grid] if b in cuts else fine
            seed = 20_000_000 + 1_000_000 * i_est + 1000 * b
            cfg = experiments.reference_config(est, b, seed, lambdas=lams)
            t0 = time.time()
            res = train_with_kl(cfg, train_biases=False, device=device)
            for i, lam in enumerate(lams):
                for rep in range(cfg.replicas):
                    row = {"estimator": est, "label": config.LABEL[est], "batch": b,
                           "kappa": config.EPS / b, "seed": seed, "replica": rep, "lam_u": lam}
                    for k in KL_OBS:
                        row[k] = float(res[k][i, rep])
                    rows.append(row)
            print(f"  KL grid {config.LABEL[est]} B={b}: {len(lams)} lambdas, {time.time()-t0:.1f} s", flush=True)
        with atomic_output(path, signature=signature) as temporary:
            with temporary.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
        print(f"  wrote {path.name} ({len(rows)} rows)", flush=True)


# ---------------------------------------------------------------------------
# Stationary BE spike-amplitude distribution and <alpha> vs gamma (Sec. 6.2)
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_be_amplitude_dist(out: Path, device: str | None = None, skip_existing: bool = False) -> None:
    """Measure stationary BE amplitude histograms (Eq. be-density) and <|x_a|> vs gamma."""
    device = device or default_device()
    environment = experiments.environment(device)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"be_amplitude_dist_nv{config.N_V}_nh{config.N_H}.json"
    dt = torch.float32
    nv, nh, eps, rho = config.N_V, config.N_H, config.EPS, config.RHO
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=dt)

    # Scan across B = 32, 8, 2 near and above lambda_s
    specs = {
        32: [1.205, 1.210, 1.215, 1.220, 1.230, 1.245, 1.260, 1.290],
        8:  [1.210, 1.215, 1.220, 1.225, 1.235, 1.250, 1.270, 1.300, 1.350],
        2:  [1.235, 1.245, 1.255, 1.270, 1.290, 1.320, 1.360, 1.400],
    }
    replicas = 64
    steps = 50_000
    burn = 20_000
    sample_every = 50

    results = {"protocol": {"nv": nv, "nh": nh, "eps": eps, "rho": rho, "replicas": replicas,
                            "steps": steps, "burn": burn, "sample_every": sample_every},
               "batches": {}}
    signature = _signature("be_amplitude_dist", environment, settings=results["protocol"], lambdas=specs)
    if skip_existing and artifact_is_current(path, signature):
        return

    for b, lam_list in specs.items():
        t0 = time.time()
        gen = torch.Generator(device=device)
        gen.manual_seed(60_000 + b)
        lams = torch.tensor(lam_list, device=device, dtype=dt)
        nl = len(lam_list)
        m = nl * replicas
        lam_m = lams.repeat_interleave(replicas)
        m0 = torch.sqrt(torch.clamp((lam_m - 1.0) / (nv - 1.0), min=0.0))
        w = config.SIGMA0 * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)

        alpha_samples = []
        absx_samples = []
        for step in range(steps):
            v0, _ = sample_data(m0, b, nv, gen)
            g = cd1_update(w, v0, "BC", gen)
            w.add_(eps * (g - rho * w))
            if step >= burn and (step - burn) % sample_every == 0:
                x = torch.einsum("i,mia->ma", u, w)  # (m, nh)
                alpha = torch.sqrt((x * x).mean(dim=1))  # sqrt(P_u / N_h)
                alpha_samples.append(alpha.cpu().numpy().reshape(nl, replicas))
                absx_samples.append(torch.abs(x).mean(dim=1).cpu().numpy().reshape(nl, replicas))

        # Shape: (n_samples, nl, replicas)
        a_arr = np.stack(alpha_samples, axis=0)
        x_arr = np.stack(absx_samples, axis=0)
        sq = math.sqrt(replicas)

        rows = []
        for i, lam in enumerate(lam_list):
            flat_a = a_arr[:, i, :].ravel()
            per_a1 = a_arr[:, i, :].mean(axis=0)
            per_a2 = (a_arr[:, i, :] ** 2).mean(axis=0)
            per_absx = x_arr[:, i, :].mean(axis=0)
            # Histogram on linear and log scales
            amax = max(float(np.quantile(flat_a, 0.995)), 1e-4)
            hist_lin, edges_lin = np.histogram(flat_a, bins=50, range=(0.0, amax), density=True)
            pos_a = flat_a[flat_a > 1e-12]
            if pos_a.size > 100:
                hist_log, edges_log = np.histogram(np.log10(pos_a), bins=50, density=True)
            else:
                hist_log, edges_log = np.zeros(50), np.linspace(-6, 0, 51)
            rows.append({
                "lam": float(lam),
                "gamma_1d": float(theory.lyapunov_exponent(lam, eps / b)),
                "alpha_mean": float(per_a1.mean()),
                "alpha_mean_se": float(per_a1.std(ddof=1) / sq),
                "alpha2_mean": float(per_a2.mean()),
                "alpha2_mean_se": float(per_a2.std(ddof=1) / sq),
                "absx_mean": float(per_absx.mean()),
                "absx_mean_se": float(per_absx.std(ddof=1) / sq),
                "hist_lin": hist_lin.tolist(),
                "edges_lin": edges_lin.tolist(),
                "hist_log10": hist_log.tolist(),
                "edges_log10": edges_log.tolist(),
            })
        results["batches"][str(b)] = rows
        print(f"  BE amplitude dist B={b}: {time.time()-t0:.1f} s", flush=True)

    results["environment"] = environment
    write_json(path, results, signature=signature)


# ---------------------------------------------------------------------------
# Robustness controls: trained biases, uncentered {0,1} BE, and rho_W = 0.05 (App. E.5)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _train_uncentered_01_be(
    lambdas: list[float],
    batch_eff: int,
    nv: int = config.N_V,
    nh: int = config.N_H,
    rho_pm1: float = config.RHO,
    eps_eff: float = 0.005,
    replicas: int = 32,
    seed: int = 70_000,
    device: str | None = None,
) -> dict:
    """Uncentered {0, 1} BE positive control at matched lambda_c = 1 + rho_pm1 and effective kappa.

    Uses the gauge-equivalent zero-mean spike u_i = (-1)^i / sqrt(N_v) (identical spectrum
    and centered +-1 dynamics, orthogonal to 1_{N_v}) and holds the {0, 1} biases on the exact
    zero-Ising-bias manifold (b_bin = -0.5 * W_bin @ 1_h, c_bin = -0.5 * W_bin^T @ 1_v).
    This keeps p_Theta(v, h) and the expected weight drift identical to the centered zero-bias
    model while isolating the uncentered {0, 1} BE weight update (where sigma(0) = 1/2 != 0
    injects rank-1 additive noise 0.25 (v^0 - v^1) 1_h^T at W_bin = 0). Setting
        rho_bin = rho_pm1 / 16,   eps_bin = 16 * eps_eff,   steps = int(600 / eps_eff)
    matches lambda_c = 1 + rho_pm1, physical time t = 600, and kappa_eff = eps_eff / batch_eff.
    """
    device = device or default_device()
    dt = torch.float32
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    nl = len(lambdas)
    m = nl * replicas
    lams = torch.tensor(lambdas, device=device, dtype=dt)
    lam_m = lams.repeat_interleave(replicas)
    m0 = torch.sqrt(torch.clamp((lam_m - 1.0) / (nv - 1.0), min=0.0))

    rho_bin = rho_pm1 / 16.0
    eps_bin = 16.0 * eps_eff
    steps = int(round(600.0 / eps_eff))
    window = int(round(200.0 / eps_eff))
    eval_every = int(round(5.0 / eps_eff))
    start = steps - window

    w_bin = (4.0 * config.SIGMA0) * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)
    sign = torch.tensor([(-1) ** i for i in range(nv)], device=device, dtype=dt)
    u = sign / math.sqrt(nv)
    acc_ell = torch.zeros(m, device=device, dtype=torch.float64)
    acc_pu = torch.zeros(m, device=device, dtype=torch.float64)
    acc_pt = torch.zeros(m, device=device, dtype=torch.float64)
    count = 0

    for step in range(steps):
        b_vis = -0.5 * w_bin.sum(dim=2)
        c_hid = -0.5 * w_bin.sum(dim=1)
        v0_pm1, _ = sample_data(m0, batch_eff, nv, gen)
        v0 = 0.5 * (1.0 + v0_pm1 * sign[None, None, :])
        p_h0 = torch.sigmoid(v0 @ w_bin + c_hid[:, None, :])
        h0 = (torch.rand(p_h0.shape, generator=gen, device=device, dtype=dt) < p_h0).to(dt)
        p_v1 = torch.sigmoid(h0 @ w_bin.transpose(1, 2) + b_vis[:, None, :])
        v1 = (torch.rand(p_v1.shape, generator=gen, device=device, dtype=dt) < p_v1).to(dt)
        p_h1 = torch.sigmoid(v1 @ w_bin + c_hid[:, None, :])
        g = (v0.transpose(1, 2) @ p_h0 - v1.transpose(1, 2) @ p_h1) / batch_eff
        w_bin.add_(eps_bin * (g - rho_bin * w_bin))

        if step >= start and (step - start) % eval_every == 0:
            b_ev = -0.5 * w_bin.sum(dim=2)
            c_ev = -0.5 * w_bin.sum(dim=1)
            # Evaluate ell on +-1 reconstructed spins v1_pm1 = 2 v1 - 1 via conditional means
            sq = torch.zeros(m, device=device, dtype=torch.float64)
            su = torch.zeros(m, device=device, dtype=torch.float64)
            done = 0
            while done < config.N_REC:
                n = min(1024, config.N_REC - done)
                vd, _ = sample_data(m0, n, nv, gen)
                vd01 = 0.5 * (1.0 + vd * sign[None, None, :])
                ph = torch.sigmoid(vd01 @ w_bin + c_ev[:, None, :])
                hh = (torch.rand(ph.shape, generator=gen, device=device, dtype=dt) < ph).to(dt)
                pv = torch.sigmoid(hh @ w_bin.transpose(1, 2) + b_ev[:, None, :])
                tau_pm1 = (2.0 * pv - 1.0).double()  # E[v1_pm1 | h0]
                ut = tau_pm1 @ u.double()
                sq += (ut * ut - (tau_pm1 ** 2).sum(2) / nv).sum(1)
                su += ut.sum(1)
                done += n
            mean_u = su / config.N_REC
            excess = sq / config.N_REC - mean_u * mean_u
            acc_ell += excess / (lam_m.double() - 1.0)
            # Equivalent +-1 weight scale W_eq = W_bin / 4
            w_eq = (w_bin / 4.0).double()
            x = torch.einsum("i,mia->ma", u.double(), w_eq)
            pu = (x * x).sum(1)
            total = (w_eq * w_eq).sum((1, 2))
            acc_pu += pu
            acc_pt += (total - pu) / (nv - 1)
            count += 1

    ell_pm = (acc_ell / count).reshape(nl, replicas).cpu().numpy()
    pu_pm = (acc_pu / count).reshape(nl, replicas).cpu().numpy()
    pt_pm = (acc_pt / count).reshape(nl, replicas).cpu().numpy()
    sq_r = math.sqrt(replicas)
    return {
        "lambdas": [float(l) for l in lambdas],
        "kappa_eff": eps_eff / batch_eff,
        "rho_bin": rho_bin,
        "eps_bin": eps_bin,
        "eps_eff": eps_eff,
        "batch": batch_eff,
        "replicas": replicas,
        "protocol": "zero-mean alternating spike u_i=(-1)^i/sqrt(N_v); zero-Ising-bias manifold b_bin=-0.5 W_bin 1_h, c_bin=-0.5 W_bin^T 1_v",
        "ell": ell_pm.mean(1).tolist(),
        "ell_se": (ell_pm.std(1, ddof=1) / sq_r).tolist(),
        "Pu": pu_pm.mean(1).tolist(),
        "Pu_se": (pu_pm.std(1, ddof=1) / sq_r).tolist(),
        "Pt": pt_pm.mean(1).tolist(),
        "Pt_se": (pt_pm.std(1, ddof=1) / sq_r).tolist(),
    }


def run_robustness_controls(out: Path, device: str | None = None, skip_existing: bool = False) -> None:
    """Run trained-bias, uncentered {0,1} BE, and smaller weight-decay (rho_W = 0.05) controls."""
    device = device or default_device()
    environment = experiments.environment(device)
    out.mkdir(parents=True, exist_ok=True)
    # 1. Trained biases on cuts at B = 8 (kappa = 2.5e-3) and B = 2 (kappa = 1e-2)
    for est in config.ESTIMATORS:
        for b in (8, 2):
            path = out / f"ctrl_trained_biases_{est}_B{b}_nv12_nh6.json"
            cfg = experiments.reference_config(est, b, experiments.cut_seed(est, b) + 400_000)
            signature = _signature("trained_biases", environment, config=asdict(cfg))
            if skip_existing and artifact_is_current(path, signature):
                continue
            t0 = time.time()
            res = _summarize_kl(train_with_kl(cfg, train_biases=True, device=device), cfg,
                                extra_keys=("b_rms", "c_rms"))
            res["runtime_s"] = time.time() - t0
            res["environment"] = environment
            write_json(path, res, signature=signature)
            print(f"  {path.name}: {res['runtime_s']:.1f} s", flush=True)

    # 2. Uncentered {0, 1} BE positive control at matched kappa = 2.5e-3 (eps_eff=0.005, B=2)
    #    and kappa = 6.25e-4 (eps_eff=0.005, B=8)
    for b_eff, tag in ((2, "kappa2p5e-3"), (8, "kappa6p25e-4")):
        path = out / f"ctrl_uncentered01_BE_{tag}_nv12_nh6.json"
        lambdas = config.cut_lambdas()
        eps_eff, replicas, seed = 0.005, 32, 71_000 + b_eff
        signature = _signature("uncentered", environment, lambdas=lambdas, batch=b_eff,
                               eps_eff=eps_eff, replicas=replicas, seed=seed)
        if skip_existing and artifact_is_current(path, signature):
            continue
        t0 = time.time()
        res = _train_uncentered_01_be(lambdas, b_eff, eps_eff=eps_eff, replicas=replicas,
                                      seed=seed, device=device)
        res["runtime_s"] = time.time() - t0
        res["environment"] = environment
        write_json(path, res, signature=signature)
        print(f"  {path.name}: {res['runtime_s']:.1f} s", flush=True)

    # 3. Smaller weight decay rho_W = 0.05 (lambda_c = 1.05) at B = 32 (kappa = 6.25e-4) and B = 8 (2.5e-3)
    rho_small = 0.05
    lams_small = [round(1.01 + 0.02 * k, 6) for k in range(25)]  # [1.01, 1.49]
    for est in config.ESTIMATORS:
        for b in (32, 8):
            path = out / f"ctrl_rho0p05_{est}_B{b}_nv12_nh6.json"
            cfg = RunConfig(
                estimator=est, n_visible=config.N_V, n_hidden=config.N_H,
                lambdas=lams_small, replicas=config.REPLICAS, eps=config.EPS,
                batch=b, rho=rho_small, steps=config.STEPS, window=config.WINDOW,
                eval_every=config.EVAL_EVERY, n_rec=config.N_REC, sigma0=config.SIGMA0,
                seed=experiments.cut_seed(est, b) + 450_000,
            )
            signature = _signature("low_weight_decay", environment, config=asdict(cfg))
            if skip_existing and artifact_is_current(path, signature):
                continue
            t0 = time.time()
            res = _summarize_kl(train_with_kl(cfg, train_biases=False, device=device), cfg)
            res["runtime_s"] = time.time() - t0
            res["environment"] = environment
            write_json(path, res, signature=signature)
            print(f"  {path.name}: {res['runtime_s']:.1f} s", flush=True)
