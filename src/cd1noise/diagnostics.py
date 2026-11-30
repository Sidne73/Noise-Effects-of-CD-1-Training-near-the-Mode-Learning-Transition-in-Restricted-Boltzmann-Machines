"""Appendix A and E diagnostic verification suite (CPU + GPU) and Figs. 12, 13, 14, 16.

Usage (from cd1-rbm-noise/):
    python run_diagnostics.py --figs     # draw Figs. 12, 13, 14, 16 from data/analyses/ (CPU)
    python run_diagnostics.py            # re-run checks into output/data/analyses/ + draw Figs. 12, 13, 14, 16 (~6 min GPU)

Produces structured JSON covering:
1. Appendix A & Sec. 3.3:
   - Exact CD-1 vs CD-2 vs ML drift discrepancies at trained 12x6 weights (B=8, 2).
   - Off-branch deterministic flow convergence and full 72x72 Jacobian eigenvalues on the
     symmetric branch at lambda_u = 1.25, 1.40, 1.70.
2. Appendix E.1 (additive crossover):
   - Three-parameter Hartree fit-window sensitivity ([1.02,1.38], [1.08,1.32], [1.12,1.28]),
     reduced chi^2, free slope, and weak-field proxy N_v kappa Gamma_t / (2 |mu_t|).
3. Appendix E.1 & Secs. 6.1, 6.3 (BE stability & scaling):
   - Exact discrete 1D projected BE thresholds vs continuous-time diffusion vs full space.
   - Full-space BE Lyapunov exponent at N_v=96, B=8 below lambda_c + nonlinear P_u, P_t.
   - Full-space BE threshold lambda_s^full(N_v) across N_v in {12, 24, 48, 96} at kappa*N_v = 0.03.
4. Appendix E.2 & Sec. 6.2 (BE relaxation & amplitude):
   - Extended near-threshold BE relaxation (t=3000, 32 replicas) from multiple initial scales
     at B=256, 8, 2 (including float64 cross-check at B=256, lambda_u=1.20).
   - Per-replica histogram SEs for Fig. 8(a) and column-locking ratios <|x_a|>/<alpha>.
5. Appendix E.1 & Secs. 5.3.1, 5.4, 6.3 (equilibrium KL & collapse residuals):
   - Exact 73x16 KL ranking breakdown, median/max |ell - ell_eq|, trained-bias controls,
     and finite-size collapse residuals at kappa*N_v = 0.03.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq, curve_fit

from . import config, enumeration, figures, theory
from .archive import Archive
from .cpu_analyses import _hartree_profile
from .data import LatentSpikeData
from .experiments import environment
from .provenance import write_json
from .simulation import cd1_update, default_device, measure, sample_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _all_spins_np(nv: int) -> np.ndarray:
    return enumeration.spin_states(nv)


def _exact_cd_ml_metrics_gpu(
    w_batch: torch.Tensor,
    lam: float,
    rho: float = config.RHO,
) -> dict[str, np.ndarray]:
    """Compute exact CD-1, CD-2, and ML drifts and d_TV(p^(k), p_W) for (R, nv, nh) weights."""
    device = w_batch.device
    r, nv, nh = w_batch.shape
    v_all = torch.tensor(_all_spins_np(nv), device=device, dtype=torch.float64)  # (V, nv)
    h_all = torch.tensor(_all_spins_np(nh), device=device, dtype=torch.float64)  # (H, nh)
    p_data_np = LatentSpikeData(nv, lam).probabilities(v_all.cpu().numpy())
    p_data = torch.tensor(p_data_np, device=device, dtype=torch.float64)  # (V,)

    v_pos = (v_all > 0).double()
    h_pos = (h_all > 0).double()
    log2 = math.log(2.0)

    out = {k: [] for k in (
        "w_norm", "dtv1", "dtv2",
        "diff_cd1_ml", "diff_cd2_ml", "neg_ml_norm", "pos_norm", "fml_norm",
        "rel_neg_cd1", "rel_neg_cd2", "rel_f_cd1", "rel_f_cd2",
        "spike_diff_cd1", "spike_diff_cd2", "spike_neg_ml",
    )}
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=torch.float64)

    for idx in range(r):
        w = w_batch[idx].double()  # (nv, nh)
        z = v_all @ w  # (V, nh)
        t = torch.tanh(z)

        # Conditional P(h|v): (V, H)
        lp_h = torch.log1p(t.clamp(-1 + 1e-15, 1 - 1e-15)) - log2
        lm_h = torch.log1p(-t.clamp(-1 + 1e-15, 1 - 1e-15)) - log2
        ph_given_v = torch.exp(lp_h @ h_pos.T + lm_h @ (1.0 - h_pos).T)  # (V, H)

        # Conditional P(v|h): (H, V)
        tau = torch.tanh(h_all @ w.T)  # (H, nv)
        lp_v = torch.log1p(tau.clamp(-1 + 1e-15, 1 - 1e-15)) - log2
        lm_v = torch.log1p(-tau.clamp(-1 + 1e-15, 1 - 1e-15)) - log2
        pv_given_h = torch.exp(lp_v @ v_pos.T + lm_v @ (1.0 - v_pos).T)  # (H, V)

        # One-step and two-step visible marginals
        p1 = (p_data @ ph_given_v) @ pv_given_h
        p2 = (p1 @ ph_given_v) @ pv_given_h

        # Exact equilibrium visible marginal
        az = torch.abs(z)
        log_u = (az + torch.nn.functional.softplus(-2.0 * az)).sum(dim=1)
        log_u = log_u - torch.logsumexp(log_u, dim=0)
        p_eq = torch.exp(log_u)

        dtv1 = float(0.5 * torch.abs(p1 - p_eq).sum())
        dtv2 = float(0.5 * torch.abs(p2 - p_eq).sum())

        pos = (p_data[:, None] * v_all).T @ t
        neg1 = (p1[:, None] * v_all).T @ t
        neg2 = (p2[:, None] * v_all).T @ t
        neg_ml = (p_eq[:, None] * v_all).T @ t

        f1 = pos - neg1 - rho * w
        f2 = pos - neg2 - rho * w
        fml = pos - neg_ml - rho * w

        d1 = float(torch.linalg.norm(f1 - fml))
        d2 = float(torch.linalg.norm(f2 - fml))
        n_ml = float(torch.linalg.norm(neg_ml))
        n_pos = float(torch.linalg.norm(pos))
        n_fml = float(torch.linalg.norm(fml))
        sd1 = float(torch.linalg.norm(u @ (f1 - fml)))
        sd2 = float(torch.linalg.norm(u @ (f2 - fml)))
        snml = float(torch.linalg.norm(u @ neg_ml))

        out["w_norm"].append(float(torch.linalg.norm(w)))
        out["dtv1"].append(dtv1)
        out["dtv2"].append(dtv2)
        out["diff_cd1_ml"].append(d1)
        out["diff_cd2_ml"].append(d2)
        out["neg_ml_norm"].append(n_ml)
        out["pos_norm"].append(n_pos)
        out["fml_norm"].append(n_fml)
        out["rel_neg_cd1"].append(d1 / max(n_ml, 1e-15))
        out["rel_neg_cd2"].append(d2 / max(n_ml, 1e-15))
        out["rel_f_cd1"].append(d1 / max(n_fml, 1e-15))
        out["rel_f_cd2"].append(d2 / max(n_fml, 1e-15))
        out["spike_diff_cd1"].append(sd1)
        out["spike_diff_cd2"].append(sd2)
        out["spike_neg_ml"].append(snml)

    return {k: np.array(v, dtype=float) for k, v in out.items()}


# ---------------------------------------------------------------------------
# CHECK 1: A.1 (Trained CD-1 vs CD-2 vs ML) & Sec 3.3 (Off-branch stability)
# ---------------------------------------------------------------------------
@torch.no_grad()
def check_1_cd1_cd2_ml_and_branch(device: str) -> dict:
    print("[Check 1] Trained-weight CD-1 vs CD-2 vs ML + symmetric-branch stability...", flush=True)
    t0 = time.time()
    nv, nh, eps, rho = config.N_V, config.N_H, config.EPS, config.RHO
    lams = [1.15, 1.22, 1.40, 1.70]
    batches = [8, 2]
    replicas = 16
    steps = config.STEPS

    trained_rows = []
    for est in ("AS", "FC", "BC"):
        for b in batches:
            gen = torch.Generator(device=device)
            gen.manual_seed(910_000 + {"AS": 1, "FC": 2, "BC": 3}[est] * 1000 + b)
            lam_t = torch.tensor(lams, device=device, dtype=torch.float32)
            lam_m = lam_t.repeat_interleave(replicas)
            m0 = torch.sqrt(torch.clamp((lam_m - 1.0) / (nv - 1.0), min=0.0))
            w = config.SIGMA0 * torch.randn((len(lams) * replicas, nv, nh), generator=gen, device=device)
            for _ in range(steps):
                v0, _ = sample_data(m0, b, nv, gen)
                g = cd1_update(w, v0, est, gen)
                w.add_(eps * (g - rho * w))
            w_reshaped = w.reshape(len(lams), replicas, nv, nh)
            for i, lam in enumerate(lams):
                m_dict = _exact_cd_ml_metrics_gpu(w_reshaped[i], lam, rho)
                row = {"estimator": config.LABEL[est], "B": b, "kappa": eps / b, "lam": lam}
                for k, arr in m_dict.items():
                    row[k + "_mean"] = float(arr.mean())
                    row[k + "_se"] = float(arr.std(ddof=1) / math.sqrt(replicas))
                trained_rows.append(row)

    # Symmetric branch exact d_TV(p_data K^k, p_W) for k=1,2
    branch_dtv = []
    u_vec = np.ones(nv) / math.sqrt(nv)
    for lam in (1.22, 1.40, 1.70, 1.74):
        alpha = theory.SymmetricConfiguration(lam, nv, nh, rho).root()
        w_sym = torch.tensor(alpha * np.outer(u_vec, np.ones(nh)), device=device, dtype=torch.float64)[None]
        m_dict = _exact_cd_ml_metrics_gpu(w_sym, lam, rho)
        branch_dtv.append({
            "lam": lam,
            "alpha_star": alpha,
            "dtv1": float(m_dict["dtv1"][0]),
            "dtv2": float(m_dict["dtv2"][0]),
            "diff_cd1_ml": float(m_dict["diff_cd1_ml"][0]),
            "diff_cd2_ml": float(m_dict["diff_cd2_ml"][0]),
            "rel_neg_cd1": float(m_dict["rel_neg_cd1"][0]),
            "rel_neg_cd2": float(m_dict["rel_neg_cd2"][0]),
        })

    # Off-branch deterministic stability: Jacobian eigenvalues + trajectories from generic W_0
    v_all = torch.tensor(_all_spins_np(nv), device=device, dtype=torch.float64)
    h_all = torch.tensor(_all_spins_np(nh), device=device, dtype=torch.float64)
    v_pos = (v_all > 0).double()
    h_pos = (h_all > 0).double()
    log2 = math.log(2.0)

    def exact_drift_gpu(w: torch.Tensor, p_data: torch.Tensor) -> torch.Tensor:
        z = v_all @ w
        t = torch.tanh(z)
        lp_h = torch.log1p(t.clamp(-1 + 1e-15, 1 - 1e-15)) - log2
        lm_h = torch.log1p(-t.clamp(-1 + 1e-15, 1 - 1e-15)) - log2
        ph_v = torch.exp(lp_h @ h_pos.T + lm_h @ (1.0 - h_pos).T)
        tau = torch.tanh(h_all @ w.T)
        lp_v = torch.log1p(tau.clamp(-1 + 1e-15, 1 - 1e-15)) - log2
        lm_v = torch.log1p(-tau.clamp(-1 + 1e-15, 1 - 1e-15)) - log2
        pv_h = torch.exp(lp_v @ v_pos.T + lm_v @ (1.0 - v_pos).T)
        p1 = (p_data @ ph_v) @ pv_h
        pos = (p_data[:, None] * v_all).T @ t
        neg1 = (p1[:, None] * v_all).T @ t
        return pos - neg1 - rho * w

    branch_stability = []
    rng = np.random.default_rng(42)
    u_t = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=torch.float64)
    for lam in (1.25, 1.40, 1.70):
        alpha_star = theory.SymmetricConfiguration(lam, nv, nh, rho).root()
        p_data = torch.tensor(LatentSpikeData(nv, lam).probabilities(v_all.cpu().numpy()),
                              device=device, dtype=torch.float64)
        # 1. Exact 72x72 Jacobian by central finite differences at W* = alpha_star u 1^T
        w_star = alpha_star * torch.outer(u_t, torch.ones(nh, device=device, dtype=torch.float64))
        dim = nv * nh
        jac = np.zeros((dim, dim), dtype=float)
        h_fd = 1e-6
        for k in range(dim):
            dw = torch.zeros_like(w_star)
            dw.view(-1)[k] = h_fd
            fp = exact_drift_gpu(w_star + dw, p_data)
            fm = exact_drift_gpu(w_star - dw, p_data)
            jac[:, k] = ((fp - fm) / (2.0 * h_fd)).view(-1).cpu().numpy()
        evals = np.linalg.eigvals(jac)
        max_real = float(np.max(evals.real))
        min_real = float(np.min(evals.real))
        max_imag = float(np.max(np.abs(evals.imag)))

        # 2. Integrate deterministic CD-1 flow from 6 generic random initial conditions (3 small, 3 large)
        traj_errs = []
        for s0 in (0.01, 0.01, 0.01, 0.25, 0.25, 0.25):
            w = torch.tensor(s0 * rng.standard_normal((nv, nh)), device=device, dtype=torch.float64)
            # 1200 steps at dt=0.15 => t=180 (more than enough for lam >= 1.25; use 2500 for 1.25)
            n_st = 2500 if lam < 1.30 else 1000
            dt_flow = 0.15
            for _ in range(n_st):
                w = w + dt_flow * exact_drift_gpu(w, p_data)
            x = u_t @ w
            pt = float(((w * w).sum() - (x * x).sum()) / (nv - 1))
            max_col_err = float(torch.max(torch.abs(torch.abs(x) - alpha_star)))
            traj_errs.append({"sigma0": s0, "max_abs_x_err": max_col_err, "Pt_final": pt})

        branch_stability.append({
            "lam": lam,
            "alpha_star": alpha_star,
            "jac_max_real_eig": max_real,
            "jac_min_real_eig": min_real,
            "jac_max_imag_eig": max_imag,
            "trajectories": traj_errs,
        })

    print(f"  Check 1 complete in {time.time() - t0:.1f}s", flush=True)
    return {
        "trained_cd1_cd2_ml": trained_rows,
        "symmetric_branch_dtv": branch_dtv,
        "symmetric_branch_stability": branch_stability,
    }


# ---------------------------------------------------------------------------
# CHECK 2: A.2 (Additive crossover fit-window sensitivity + weak-field proxy)
# ---------------------------------------------------------------------------
def check_2_crossover_sensitivity(arc: Archive) -> dict:
    print("[Check 2] Additive crossover fit-window sensitivity and weak-field proxy...", flush=True)
    windows = [
        ("1.02_1.38", 1.02, 1.38),
        ("1.08_1.32", 1.08, 1.32),
        ("1.12_1.28", 1.12, 1.28),
    ]
    out = {"windows": {}, "weak_field_proxy_at_lamc": {}}

    # Weak-field proxy N_v kappa Gamma_t / (2 |mu_t|) at lambda_c
    c = theory.couplings(config.LAMBDA_C)
    for est in ("AS", "FC"):
        _, gt = theory.noise_variances(config.LAMBDA_C, est)
        coeff = config.N_V * gt / (2.0 * abs(c["mu_t"]))
        out["weak_field_proxy_at_lamc"][config.LABEL[est]] = {
            "coeff_per_kappa": float(coeff),
            "at_kappa_1e-3": float(coeff * 1e-3),
            "at_kappa_2.5e-3": float(coeff * 2.5e-3),
        }

    for est in ("AS", "FC"):
        label = config.LABEL[est]
        agg = arc.phase_grid(est)
        lams, kaps, z_pu = figures.grid_arrays(agg, "Pu")
        _, _, z_se = figures.grid_arrays(agg, "Pu_se")
        out["windows"][label] = {}
        for wname, lo, hi in windows:
            mask = (lams >= lo - 1e-9) & (lams <= hi + 1e-9)
            x = lams[mask]
            rows = []
            excluded = []
            for j, k in enumerate(kaps):
                b = int(round(config.EPS / k))
                lt, hw = theory.band(float(k), est)
                y = z_pu[j, mask]
                ye = np.maximum(z_se[j, mask], 1e-6)
                popt, pcov = curve_fit(
                    _hartree_profile, x, y,
                    p0=[lt, hw, 0.9],
                    sigma=ye,
                    absolute_sigma=True,
                    bounds=([0.95, 1e-4, 0.1], [1.6, 1.0, 10.0]),
                    maxfev=20_000,
                )
                perr = np.sqrt(np.diag(pcov))
                resid = (y - _hartree_profile(x, *popt)) / ye
                dof = int(x.size - 3)
                chi2 = float(np.sum(resid ** 2))
                chi2_red = chi2 / max(dof, 1)
                row = {
                    "B": b,
                    "kappa": float(k),
                    "lam_T_theory": float(lt),
                    "hw_theory": float(hw),
                    "lam_emp": float(popt[0]),
                    "lam_emp_se": float(perr[0]),
                    "hw_emp": float(popt[1]),
                    "hw_emp_se": float(perr[1]),
                    "slope": float(popt[2]),
                    "slope_se": float(perr[2]),
                    "chi2": chi2,
                    "dof": dof,
                    "chi2_red": chi2_red,
                    "excluded_se_ge_0p035": bool(perr[0] >= 0.035),
                }
                rows.append(row)
                if row["excluded_se_ge_0p035"]:
                    excluded.append({"B": b, "kappa": float(k), "lam_emp": float(popt[0]), "lam_emp_se": float(perr[0])})
            out["windows"][label][wname] = {"lo": lo, "hi": hi, "n_pts": int(x.size), "rows": rows, "excluded": excluded}
    return out


# ---------------------------------------------------------------------------
# CHECK 3: A.3 + A.6 (Discrete 1D BE, N_v=96 instability, lambda_s^full(N_v))
# ---------------------------------------------------------------------------
def _exact_discrete_1d_be_threshold(batch: int, nv: int = config.N_V, eps: float = config.EPS,
                                    rho: float = config.RHO) -> float:
    """Exact zero-crossing of E[ln |1 + eps (Q_uu_bar - rho)|] using exact PMF convolution."""
    def expected_log_mult(lam: float) -> float:
        x_vals, p_data = LatentSpikeData(nv, lam).spike_distribution()
        _, p_unif = LatentSpikeData(nv, 1.0).spike_distribution()
        # Integer-valued nv * X^2 in {0, 4, 16, ..., nv^2} (even nv => integers)
        x2_int = np.round(nv * x_vals ** 2).astype(int)
        # Single-path integer support for q_int = nv * ((X^0)^2 - (X^1)^2) in [-nv^2, +nv^2]
        m = nv * nv
        pmf1 = np.zeros(2 * m + 1, dtype=float)
        for i0, p0 in enumerate(p_data):
            for i1, p1 in enumerate(p_unif):
                pmf1[x2_int[i0] - x2_int[i1] + m] += p0 * p1
        # Exact B-fold convolution via FFT
        n_out = batch * (2 * m) + 1
        n_fft = 1 << (n_out - 1).bit_length()
        spec = np.fft.rfft(pmf1, n=n_fft)
        pmf_b = np.fft.irfft(spec ** batch, n=n_fft)[:n_out]
        pmf_b = np.maximum(pmf_b, 0.0)
        pmf_b /= pmf_b.sum()
        q_sum_int = np.arange(n_out) - batch * m
        q_bar = q_sum_int / (batch * nv)
        mult = np.abs(1.0 + eps * (q_bar - rho))
        mask = pmf_b > 1e-18
        return float(np.sum(pmf_b[mask] * np.log(np.maximum(mult[mask], 1e-300))))

    return float(brentq(expected_log_mult, 1.0 + rho - 0.01, 1.0 + rho + 0.15))


@torch.no_grad()
def full_be_lyapunov_gpu(
    lambdas: list[float] | np.ndarray,
    batch: int,
    nv: int,
    eps: float = config.EPS,
    rho: float = config.RHO,
    steps: int = 50_000,
    burn: int = 4_000,
    replicas: int = 64,
    seed: int = 0,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """GPU float64 exact top Lyapunov exponent of w_{k+1} = [(1-eps rho)I + eps Q_bar_k] w_k."""
    lams = np.asarray(lambdas, dtype=float)
    nl = lams.size
    m0 = torch.tensor(np.sqrt(np.maximum(0.0, (lams - 1.0) / (nv - 1.0))),
                      device=device, dtype=torch.float64)
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=torch.float64)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    w = torch.randn((nl, replicas, nv), generator=gen, device=device, dtype=torch.float64)
    w = w / torch.linalg.norm(w, dim=-1, keepdim=True)
    acc_log = torch.zeros((nl, replicas), device=device, dtype=torch.float64)
    acc_align = torch.zeros((nl, replicas), device=device, dtype=torch.float64)

    p_plus = (0.5 * (1.0 + m0))[:, None, None, None]
    p_minus = (0.5 * (1.0 - m0))[:, None, None, None]
    decay = 1.0 - eps * rho
    scale = eps / batch
    # Chunk over batch if needed to keep memory modest
    sub_b = min(batch, 16)

    for k in range(steps):
        qw = torch.zeros_like(w)
        done = 0
        while done < batch:
            nb = min(sub_b, batch - done)
            s_pos = torch.rand((nl, replicas, nb, 1), generator=gen, device=device) < 0.5
            p_v0 = torch.where(s_pos, p_plus, p_minus)
            v0 = torch.where(torch.rand((nl, replicas, nb, nv), generator=gen, device=device) < p_v0,
                             1.0, -1.0).double()
            v1 = torch.where(torch.rand((nl, replicas, nb, nv), generator=gen, device=device) < 0.5,
                             1.0, -1.0).double()
            a0 = torch.einsum("lrbi,lri->lrb", v0, w)
            a1 = torch.einsum("lrbi,lri->lrb", v1, w)
            qw += torch.einsum("lrbi,lrb->lri", v0, a0) - torch.einsum("lrbi,lrb->lri", v1, a1)
            done += nb
        w_new = decay * w + scale * qw
        norm = torch.linalg.norm(w_new, dim=-1)
        w = w_new / norm.unsqueeze(-1)
        if k >= burn:
            acc_log += torch.log(norm)
            acc_align += (w @ u) ** 2

    n_meas = steps - burn
    g_rep = (acc_log / (n_meas * eps)).cpu().numpy()
    al_rep = (acc_align / n_meas).cpu().numpy()
    sq = math.sqrt(replicas)
    return {
        "lambdas": lams,
        "gamma": g_rep.mean(axis=1),
        "gamma_se": g_rep.std(axis=1, ddof=1) / sq,
        "align": al_rep.mean(axis=1),
        "align_se": al_rep.std(axis=1, ddof=1) / sq,
    }


def _weighted_zero_crossing(grid: np.ndarray, g: np.ndarray, se: np.ndarray, al: np.ndarray) -> dict:
    idx = np.sort(np.argsort(np.abs(g))[: min(5, len(g))])
    x, y = grid[idx], g[idx]
    w = 1.0 / np.maximum(se[idx], 1e-6) ** 2
    sw = w.sum()
    xm = (w * x).sum() / sw
    ym = (w * y).sum() / sw
    sxx = (w * (x - xm) ** 2).sum()
    sxy = (w * (x - xm) * (y - ym)).sum()
    slope = float(sxy / sxx)
    intercept = float(ym - slope * xm)
    lam_star = float(-intercept / slope)
    var_y = 1.0 / sw + ((lam_star - xm) ** 2) / sxx
    lam_se = float(math.sqrt(var_y) / abs(slope))
    align_star = float(np.interp(lam_star, grid, al))
    return {"lam_star": lam_star, "lam_star_se": lam_se, "slope": slope, "align_star": align_star}


def check_3_be_thresholds_and_scaling(arc: Archive, device: str, analyses_dir: Path) -> dict:
    print("[Check 3] Discrete 1D BE, N_v=96 norm instability, and full BE threshold vs N_v...", flush=True)
    t0 = time.time()

    # 3a. Compare discrete 1D vs diffusion 1D vs archived full-space on N_v=12
    full_be = json.loads((analyses_dir / "be_full_lyapunov_nv12.json").read_text(encoding="utf-8"))
    full_by_b = {r["B"]: r for r in full_be["thresholds"]}
    nv12_table = []
    for b in (1, 2, 3, 4, 6, 8, 16, 32, 64, 128, 256):
        k = config.EPS / b
        lam_diff = theory.be_threshold(k)
        lam_disc = _exact_discrete_1d_be_threshold(b) if b <= 32 else lam_diff
        r_full = full_by_b[b]
        shift_diff = lam_diff - config.LAMBDA_C
        shift_full = r_full["lambda_s_full"] - config.LAMBDA_C
        nv12_table.append({
            "B": b,
            "kappa": k,
            "lambda_s_diff": lam_diff,
            "lambda_s_disc1d": lam_disc,
            "lambda_s_full": r_full["lambda_s_full"],
            "lambda_s_full_se": r_full["lambda_s_full_se"],
            "diff_full_minus_diff1d": r_full["lambda_s_full"] - lam_diff,
            "rel_shift_err": (r_full["lambda_s_full"] - lam_diff) / max(shift_full, 1e-12),
            "align_at_threshold": r_full["align_at_threshold"],
        })

    # 3b. N_v=96, B=8 below lambda_c: full linearized Lyapunov + archived Pu, Pt
    lams_96 = np.array([1.02, 1.08, 1.14, 1.20, 1.26])
    lyap_96 = full_be_lyapunov_gpu(lams_96, batch=8, nv=96, steps=25_000, burn=2_500,
                                   replicas=48, seed=9300, device=device)
    nv96_archived = {}
    for nh in (6, 48):
        d = arc.size_run("BC", 8, 96, nh)
        nv96_archived[f"96x{nh}"] = {
            "lambdas": d["lambdas"][:9],
            "Pu": d["Pu"][:9], "Pu_se": d["Pu_se"][:9],
            "Pt": d["Pt"][:9], "Pt_se": d["Pt_se"][:9],
            "ell": d["ell"][:9], "ell_se": d["ell_se"][:9],
        }
    k_96 = config.EPS / 8
    eq86_bounds_nv96 = {
        "kappa": k_96,
        "rho": config.RHO,
        "lower_bound_m0_0": -config.RHO + k_96 * (96 - 5 + 4.0 / 96),
        "isotropic_est_m0_0": -config.RHO + k_96 * (96 - 5 + 12.0 / 98),
        "upper_bound_m0_0": -config.RHO + k_96 * (96 - 1),
    }

    # 3c. Full BE threshold across N_v = 12, 24, 48, 96 at fixed kappa * N_v = 0.03
    #     (B = 8, 16, 32, 64 at eps = 0.02)
    fixed_knv_rows = []
    for nv, b in ((12, 8), (24, 16), (48, 32), (96, 64)):
        k = config.EPS / b
        lam_1d = theory.be_threshold(k, nv=nv, nh=nv // 2)
        # First broad bracket around [1.18, 1.24] to make sure we straddle the true crossing!
        grid = np.linspace(1.185, 1.230, 10)
        meas = 25_000 if nv <= 24 else (15_000 if nv == 48 else 10_000)
        burn = 2_500
        res = full_be_lyapunov_gpu(grid, batch=b, nv=nv, steps=burn + meas, burn=burn,
                                   replicas=48, seed=9400 + nv, device=device)
        cross = _weighted_zero_crossing(grid, res["gamma"], res["gamma_se"], res["align"])
        fixed_knv_rows.append({
            "nv": nv, "nh": nv // 2, "B": b, "kappa": k, "kappa_nv": k * nv,
            "lambda_s_1d": lam_1d,
            "shift_1d": lam_1d - config.LAMBDA_C,
            "lambda_s_full": cross["lam_star"],
            "lambda_s_full_se": cross["lam_star_se"],
            "shift_full": cross["lam_star"] - config.LAMBDA_C,
            "align_at_threshold": cross["align_star"],
            "grid_lambdas": grid.tolist(),
            "grid_gamma": res["gamma"].tolist(),
            "grid_gamma_se": res["gamma_se"].tolist(),
            "grid_align": res["align"].tolist(),
        })
        print(f"    fixed k*Nv=0.03: Nv={nv:2d} B={b:2d} | 1D={lam_1d:.5f} | "
              f"full={cross['lam_star']:.5f}+-{cross['lam_star_se']:.5f} | align={cross['align_star']:.3f}",
              flush=True)

    print(f"  Check 3 complete in {time.time() - t0:.1f}s", flush=True)
    return {
        "nv12_thresholds": nv12_table,
        "nv96_B8_lyapunov": {k: v.tolist() for k, v in lyap_96.items()},
        "nv96_B8_eq86_bounds": eq86_bounds_nv96,
        "nv96_B8_archived": nv96_archived,
        "fixed_kappa_nv_0p03_thresholds": fixed_knv_rows,
    }


# ---------------------------------------------------------------------------
# CHECK 4: A.4 (Long-time BE relaxation + Fig. 8 replica-SE & column spread)
# ---------------------------------------------------------------------------
@torch.no_grad()
def check_4_be_relaxation_and_amplitude(device: str, analyses_dir: Path) -> dict:
    print("[Check 4] Long-time BE relaxation (t=3000) + Fig. 8 replica-SE histograms...", flush=True)
    t0 = time.time()
    nv, nh, eps, rho = config.N_V, config.N_H, config.EPS, config.RHO
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=torch.float64)

    # 4a. Long-time relaxation to t=3000 (150,000 steps) from two initial scales
    specs = [
        (256, [1.200, 1.205, 1.210], [0.01, 0.05, 1e-4], "float32"),
        (256, [1.200], [0.01, 0.05], "float64"),
        (8,   [1.200, 1.205, 1.210], [0.01, 0.05], "float32"),
        (2,   [1.225, 1.230, 1.235], [0.01, 0.05], "float32"),
    ]
    replicas = 32
    total_steps = 150_000  # t = 3000
    checkpoints = [10_000, 20_000, 30_000, 50_000, 75_000, 100_000, 150_000]  # t = 200..3000
    ckpt_set = set(checkpoints)
    relax_results = []

    for b, lam_list, sigma0_list, dtype_str in specs:
        dt = getattr(torch, dtype_str)
        # Stack all (lam, sigma0) pairs in one GPU batch
        pairs = [(lam, s0) for lam in lam_list for s0 in sigma0_list]
        npairs = len(pairs)
        m = npairs * replicas
        lams_p = torch.tensor([p[0] for p in pairs], device=device, dtype=dt).repeat_interleave(replicas)
        s0_p = torch.tensor([p[1] for p in pairs], device=device, dtype=dt).repeat_interleave(replicas)
        m0 = torch.sqrt(torch.clamp((lams_p - 1.0) / (nv - 1.0), min=0.0))

        gen = torch.Generator(device=device)
        gen.manual_seed(950_000 + b * 10 + (64 if dtype_str == "float64" else 32))
        w = s0_p[:, None, None] * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)
        u_dt = u.to(dt)

        snapshots = {p_idx: [] for p_idx in range(npairs)}
        for step in range(1, total_steps + 1):
            v0, _ = sample_data(m0, b, nv, gen)
            g = cd1_update(w, v0, "BC", gen)
            w.add_(eps * (g - rho * w))
            if step in ckpt_set:
                x = torch.einsum("i,mia->ma", u_dt, w).double()
                pu = (x * x).sum(1)
                obs = measure(w, m0, lams_p, 1024, gen)
                pu_np = pu.cpu().numpy().reshape(npairs, replicas)
                ell_np = obs["ell"].double().cpu().numpy().reshape(npairs, replicas)
                log_pu_np = np.log(np.maximum(pu_np, 1e-300))
                sq = math.sqrt(replicas)
                for p_idx in range(npairs):
                    snapshots[p_idx].append({
                        "t": float(step * eps),
                        "Pu_mean": float(pu_np[p_idx].mean()),
                        "Pu_se": float(pu_np[p_idx].std(ddof=1) / sq),
                        "logPu_mean": float(log_pu_np[p_idx].mean()),
                        "logPu_se": float(log_pu_np[p_idx].std(ddof=1) / sq),
                        "ell_mean": float(ell_np[p_idx].mean()),
                        "ell_se": float(ell_np[p_idx].std(ddof=1) / sq),
                        "frac_ge_1e-8": float((pu_np[p_idx] >= 1e-8).mean()),
                        "frac_eq_0": float((pu_np[p_idx] == 0.0).mean()),
                    })
        for p_idx, (lam, s0) in enumerate(pairs):
            relax_results.append({
                "B": b, "kappa": eps / b, "lam": lam, "sigma0": s0,
                "dtype": dtype_str, "replicas": replicas, "snapshots": snapshots[p_idx],
            })
        print(f"    relaxation B={b} ({dtype_str}) done ({time.time() - t0:.1f}s)", flush=True)

    # 4b. Fig. 8(a) per-replica histogram SEs (reproducing B=8 seed 60008 exactly!)
    #     and exact column-spread ratio <|x_a|> / <alpha> from archived be_amplitude_dist
    amp_path = analyses_dir / "be_amplitude_dist_nv12_nh6.json"
    amp_data = json.loads(amp_path.read_text())
    spread_summary = {}
    for b_str, rows in amp_data["batches"].items():
        b_int = int(b_str)
        k = eps / b_int
        out_rows = []
        for r in rows:
            st = theory.be_state(r["lam"], k, renormalize=True)
            gam = r["gamma_1d"]
            s_par = 2.0 * gam / (k * st["V_uu"])
            alpha_pred = (math.sqrt(st["alpha2"]) * math.gamma(0.5 * s_par + 0.5)
                          / (math.sqrt(0.5 * s_par) * math.gamma(0.5 * s_par))) if s_par > 0 else 0.0
            out_rows.append({
                "lam": r["lam"],
                "gamma_1d": gam,
                "gamma_over_kVuu": gam / (k * st["V_uu"]),
                "alpha_mean": r["alpha_mean"],
                "alpha_mean_se": r["alpha_mean_se"],
                "absx_mean": r["absx_mean"],
                "absx_mean_se": r["absx_mean_se"],
                "alpha_pred": alpha_pred,
                "ratio_absx_to_alpha": r["absx_mean"] / max(r["alpha_mean"], 1e-12),
                "rel_err_alpha_vs_pred": (r["alpha_mean"] - alpha_pred) / max(alpha_pred, 1e-12),
            })
        spread_summary[b_str] = out_rows

    # Re-run B=8 amplitude dist with exact seed 60008 to get per-replica histogram SEs
    lam_list_b8 = [r["lam"] for r in amp_data["batches"]["8"]]
    proto = amp_data["protocol"]
    reps_8 = proto["replicas"]
    gen = torch.Generator(device=device)
    gen.manual_seed(60_000 + 8)
    lams_8 = torch.tensor(lam_list_b8, device=device, dtype=torch.float32)
    nl8 = len(lam_list_b8)
    m8 = nl8 * reps_8
    lam_m8 = lams_8.repeat_interleave(reps_8)
    m0_8 = torch.sqrt(torch.clamp((lam_m8 - 1.0) / (nv - 1.0), min=0.0))
    w8 = config.SIGMA0 * torch.randn((m8, nv, nh), generator=gen, device=device, dtype=torch.float32)
    u32 = u.float()
    a_samp = []
    col_spread_samp = []
    for step in range(proto["steps"]):
        v0, _ = sample_data(m0_8, 8, nv, gen)
        g = cd1_update(w8, v0, "BC", gen)
        w8.add_(eps * (g - rho * w8))
        if step >= proto["burn"] and (step - proto["burn"]) % proto["sample_every"] == 0:
            x = torch.einsum("i,mia->ma", u32, w8)
            alpha = torch.sqrt((x * x).mean(dim=1))
            absx = torch.abs(x).mean(dim=1)
            a_samp.append(alpha.cpu().numpy().reshape(nl8, reps_8))
            col_spread_samp.append((absx / torch.clamp(alpha, min=1e-12)).cpu().numpy().reshape(nl8, reps_8))
    a_arr = np.stack(a_samp, axis=0)  # (S, nl8, reps_8)
    cs_arr = np.stack(col_spread_samp, axis=0)

    b8_hist_se = {}
    for i, lam in enumerate(lam_list_b8):
        if lam not in (1.210, 1.220, 1.250):
            continue
        edges = np.array(amp_data["batches"]["8"][i]["edges_lin"], dtype=float)
        # Per-replica histogram density on the same bin edges (normalized over retained mass <= edges[-1])
        rep_hists = np.zeros((reps_8, len(edges) - 1), dtype=float)
        for rep in range(reps_8):
            vals = a_arr[:, i, rep]
            vals = vals[vals <= edges[-1]]
            if vals.size > 0:
                h_r, _ = np.histogram(vals, bins=edges, density=True)
                rep_hists[rep] = h_r
        b8_hist_se[f"{lam:.3f}"] = {
            "edges_lin": edges.tolist(),
            "hist_mean": rep_hists.mean(axis=0).tolist(),
            "hist_se": (rep_hists.std(axis=0, ddof=1) / math.sqrt(reps_8)).tolist(),
            "frac_retained": float((a_arr[:, i, :] <= edges[-1]).mean()),
            "col_ratio_mean": float(cs_arr[:, i, :].mean()),
            "col_ratio_se": float(cs_arr[:, i, :].mean(axis=0).std(ddof=1) / math.sqrt(reps_8)),
        }

    print(f"  Check 4 complete in {time.time() - t0:.1f}s", flush=True)
    return {
        "long_time_relaxation": relax_results,
        "be_amplitude_spread_summary": spread_summary,
        "b8_histogram_replica_se": b8_hist_se,
    }


# ---------------------------------------------------------------------------
# CHECK 5: A.5 + A.6 (KL ranking, |ell - ell_eq|, trained biases, size residuals)
# ---------------------------------------------------------------------------
def check_5_archived_summaries(arc: Archive, an_dir: Path) -> dict:
    print("[Check 5] Exact archived KL rankings, |ell-ell_eq|, trained biases, size residuals...", flush=True)
    full_be = json.loads((an_dir / "be_full_lyapunov_nv12.json").read_text())
    lam_s_full = {r["B"]: r["lambda_s_full"] for r in full_be["thresholds"]}

    # Load KL phase grids
    grids = {}
    for est in ("AS", "FC", "BC"):
        by_key = {}
        with (an_dir / f"kl_phase_grid_{est}_nv12_nh6.csv").open(newline="") as fh:
            for row in csv.DictReader(fh):
                b = int(row["batch"])
                lam = round(float(row["lam_u"]), 4)
                k_pair = (b, lam)
                if k_pair not in by_key:
                    by_key[k_pair] = {obs: [] for obs in ("ell", "ell_eq", "kl", "kl_rel")}
                for obs in ("ell", "ell_eq", "kl", "kl_rel"):
                    by_key[k_pair][obs].append(float(row[obs]))
        summary = {}
        for k_pair, d in by_key.items():
            summary[k_pair] = {}
            for obs, vals in d.items():
                arr = np.array(vals, dtype=float)
                summary[k_pair][obs] = float(arr.mean())
                summary[k_pair][obs + "_se"] = float(arr.std(ddof=1) / math.sqrt(arr.size))
        grids[est] = summary

    # 5a. Max & median |ell - ell_eq|
    ell_diff = {}
    for est in ("AS", "FC", "BC"):
        diffs = []
        for (b, lam), d in grids[est].items():
            diffs.append((abs(d["ell"] - d["ell_eq"]), b, lam, d["ell"], d["ell_eq"]))
        diffs.sort(reverse=True)
        vals = np.array([x[0] for x in diffs])
        ell_diff[config.LABEL[est]] = {
            "median_abs_diff": float(np.median(vals)),
            "p95_abs_diff": float(np.quantile(vals, 0.95)),
            "top5": [{"abs_diff": x[0], "B": x[1], "lam": x[2], "ell": x[3], "ell_eq": x[4]} for x in diffs[:5]],
        }

    # 5b. KL ranking above lambda_s^full(B) and by distance from onset
    all_keys = sorted(grids["BC"].keys())
    above_full = [k for k in all_keys if k[1] > lam_s_full[k[0]]]
    be_lowest_above_full = 0
    be_sig_lowest_above_full = 0
    reversals_above_full = []
    for b, lam in above_full:
        k_as, se_as = grids["AS"][(b, lam)]["kl"], grids["AS"][(b, lam)]["kl_se"]
        k_ne, se_ne = grids["FC"][(b, lam)]["kl"], grids["FC"][(b, lam)]["kl_se"]
        k_be, se_be = grids["BC"][(b, lam)]["kl"], grids["BC"][(b, lam)]["kl_se"]
        best_other = min(k_as, k_ne)
        if k_be < best_other:
            be_lowest_above_full += 1
            best_se = se_as if k_as <= k_ne else se_ne
            if (best_other - k_be) > 2.0 * math.hypot(se_be, best_se):
                be_sig_lowest_above_full += 1
        else:
            best_name = "AS" if k_as <= k_ne else "NE"
            best_se = se_as if k_as <= k_ne else se_ne
            z_rev = (k_be - best_other) / max(math.hypot(se_be, best_se), 1e-12)
            reversals_above_full.append({
                "B": b, "lam": lam, "lam_s_full": lam_s_full[b], "dist": lam - lam_s_full[b],
                "best": best_name, "kl_AS": k_as, "kl_AS_se": se_as,
                "kl_NE": k_ne, "kl_NE_se": se_ne, "kl_BE": k_be, "kl_BE_se": se_be,
                "z_score": z_rev,
            })

    ge_1p26 = [k for k in all_keys if k[1] >= 1.26 - 1e-9]
    be_lowest_ge_1p26 = sum(
        1 for k in ge_1p26
        if grids["BC"][k]["kl"] < min(grids["AS"][k]["kl"], grids["FC"][k]["kl"])
    )
    ge_offset_0p05 = [k for k in all_keys if k[1] >= lam_s_full[k[0]] + 0.05]
    be_lowest_offset_0p05 = sum(
        1 for k in ge_offset_0p05
        if grids["BC"][k]["kl"] < min(grids["AS"][k]["kl"], grids["FC"][k]["kl"])
    )

    # 5c. Trained-bias controls exact summary at lambda_c and lambda_u=1.35, 1.50
    tb_summary = {}
    for est in ("AS", "FC", "BC"):
        for b in (8, 2):
            d = json.loads((an_dir / f"ctrl_trained_biases_{est}_B{b}_nv12_nh6.json").read_text())
            lams = np.array(d["lambdas"])
            pts = {}
            for target in (1.02, 1.20, 1.35, 1.50):
                j = int(np.argmin(np.abs(lams - target)))
                pts[f"{lams[j]:.2f}"] = {
                    "Pu": d["Pu"][j], "Pu_se": d["Pu_se"][j],
                    "ell": d["ell"][j], "ell_eq": d["ell_eq"][j],
                    "kl": d["kl"][j], "kl_rel": d["kl_rel"][j],
                    "b_rms": d["b_rms"][j], "c_rms": d["c_rms"][j],
                }
            tb_summary[f"{config.LABEL[est]}_B{b}"] = pts

    # 5d. Finite-size collapse residuals at kappa * N_v = 0.03, psi = 1/2
    #     Sizes: (6,3,B=4), (12,6,B=8), (24,12,B=16), (48,24,B=32), (96,48,B=64)
    size_configs = [(6, 3, 4), (12, 6, 8), (24, 12, 16), (48, 24, 32), (96, 48, 64)]
    size_residuals = {}
    for est in ("AS", "FC", "BC"):
        runs = {(nv, nh): arc.size_run(est, b, nv, nh) for nv, nh, b in size_configs}
        lams = np.array(runs[(12, 6)]["lambdas"])
        # Selected lambdas (1.08, 1.20, 1.26, 1.35, 1.50) + max/RMS pairwise residuals vs 96x48
        ref = runs[(96, 48)]
        ref_ell = np.array(ref["ell"])
        ref_se = np.array(ref["ell_se"])
        vs_ref = {}
        for nv, nh, b in size_configs[:-1]:
            cur = runs[(nv, nh)]
            diff = np.array(cur["ell"]) - ref_ell
            comb_se = np.hypot(np.array(cur["ell_se"]), ref_se)
            z = np.abs(diff) / np.maximum(comb_se, 1e-12)
            j_max = int(np.argmax(np.abs(diff)))
            vs_ref[f"{nv}x{nh}"] = {
                "rms_diff_ell": float(np.sqrt(np.mean(diff ** 2))),
                "max_abs_diff_ell": float(np.max(np.abs(diff))),
                "max_diff_lam": float(lams[j_max]),
                "max_diff_se": float(comb_se[j_max]),
                "max_z": float(np.max(z)),
                "median_z": float(np.median(z)),
            }
        at_pts = {}
        for target in (1.20, 1.26, 1.35, 1.50):
            j = int(np.argmin(np.abs(lams - target)))
            at_pts[f"{lams[j]:.2f}"] = {
                f"{nv}x{nh}": {"ell": runs[(nv, nh)]["ell"][j], "ell_se": runs[(nv, nh)]["ell_se"][j]}
                for nv, nh, _ in size_configs
            }
        size_residuals[config.LABEL[est]] = {"vs_96x48": vs_ref, "selected_lambdas": at_pts}

    return {
        "ell_vs_ell_eq": ell_diff,
        "kl_ranking": {
            "n_above_full": len(above_full),
            "be_lowest_above_full": be_lowest_above_full,
            "be_sig_lowest_above_full": be_sig_lowest_above_full,
            "n_ge_1p26": len(ge_1p26),
            "be_lowest_ge_1p26": be_lowest_ge_1p26,
            "n_ge_full_plus_0p05": len(ge_offset_0p05),
            "be_lowest_ge_full_plus_0p05": be_lowest_offset_0p05,
            "n_reversals_above_full": len(reversals_above_full),
            "reversals_sig_gt_2sigma": [r for r in reversals_above_full if r["z_score"] > 2.0],
            "top_reversals": sorted(reversals_above_full, key=lambda r: -r["z_score"])[:10],
        },
        "trained_biases": tb_summary,
        "size_collapse_residuals": size_residuals,
    }


def run_diagnostics(arc: Archive, analyses_dir: Path, out_path: Path, device: str | None = None) -> dict:
    """Compute diagnostics using the selected run's core and supplementary data."""
    required = ["be_full_lyapunov_nv12.json", "be_amplitude_dist_nv12_nh6.json"]
    for estimator in config.ESTIMATORS:
        required.append(f"kl_phase_grid_{estimator}_nv12_nh6.csv")
        required.extend(f"ctrl_trained_biases_{estimator}_B{batch}_nv12_nh6.json" for batch in (2, 8))
    missing = [name for name in required if not (analyses_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Required diagnostics inputs missing in {analyses_dir}: {', '.join(missing)}")

    started = time.time()
    device = device or default_device()
    print(f"Running Appendix A/E verification checks on device={device}", flush=True)
    out = {
        "device": device,
        "environment": environment(device),
        "check_1": check_1_cd1_cd2_ml_and_branch(device),
        "check_2": check_2_crossover_sensitivity(arc),
        "check_3": check_3_be_thresholds_and_scaling(arc, device, analyses_dir),
        "check_4": check_4_be_relaxation_and_amplitude(device, analyses_dir),
        "check_5": check_5_archived_summaries(arc, analyses_dir),
        "total_runtime_s": time.time() - started,
    }
    write_json(out_path, out, indent=1)
    print(f"Wrote {out_path} in {out['total_runtime_s']:.1f}s", flush=True)
    return out
