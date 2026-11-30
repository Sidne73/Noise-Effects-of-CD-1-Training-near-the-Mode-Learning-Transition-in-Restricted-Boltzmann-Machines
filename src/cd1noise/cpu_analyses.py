"""CPU-only analyses for the paper (no GPU or PyTorch required).

Provides:
- ``run_full_be_lyapunov``: top Lyapunov exponent and spike alignment of the full
  N_v x N_v linearized discrete BE update w_{k+1} = [(1 - eps rho) I + eps Q_bar_k] w_k
  across the Fig. 7 grid and across all 16 FINE_BATCHES to locate the zero-crossing
  lambda_s^full(kappa) (Sec. 6.1, Fig. 9(a)).
- ``run_cd1_vs_ml_scaling``: exact 12 x 6 enumeration showing ||F_CD - F_ML||_F = O(||W||^5)
  for generic random weight matrices and symmetric spike matrices (Appendix A, Fig. 11).
- ``extract_empirical_crossover``: weighted Hartree-profile fit to archived phase_grid
  P_u(lambda_u) to extract empirical crossover centers and half-widths (Fig. 2(c,d)).
- ``bootstrap_threshold_exponents``: replica-bootstrap uncertainties for the Fig. 1(b)
  kappa^{1/2} static inverse-variance scale exponents (Sec. 5.1, Appendix E.1).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from . import config, enumeration, figures, theory
from .archive import Archive
from .provenance import write_json


# ---------------------------------------------------------------------------
# Full-space linearized BE Lyapunov exponent and zero-crossing (Sec. 6.1)
# ---------------------------------------------------------------------------
def full_be_lyapunov_batch(
    lambdas: np.ndarray,
    batch: int,
    nv: int = config.N_V,
    eps: float = config.EPS,
    rho: float = config.RHO,
    steps: int = 80_000,
    burn: int = 5_000,
    replicas: int = 64,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Top Lyapunov exponent and mean squared spike alignment <(w_hat . u)^2>
    for the full N_v-dimensional linearized discrete BE update at fixed ``batch``
    across all ``lambdas`` simultaneously.
    """
    lams = np.asarray(lambdas, dtype=float)
    nl = lams.size
    m0 = np.sqrt(np.maximum(0.0, (lams - 1.0) / (nv - 1.0)))  # (nl,)
    u = np.ones(nv, dtype=float) / np.sqrt(nv)

    rng = np.random.default_rng(seed)
    w = rng.standard_normal((nl, replicas, nv))
    w /= np.linalg.norm(w, axis=-1, keepdims=True)

    acc_log = np.zeros((nl, replicas), dtype=float)
    acc_align = np.zeros((nl, replicas), dtype=float)
    p_plus_pos = (0.5 * (1.0 + m0)).astype(np.float32)[:, None, None, None]  # (nl, 1, 1, 1)
    p_plus_neg = (0.5 * (1.0 - m0)).astype(np.float32)[:, None, None, None]

    inv_b = 1.0 / batch
    decay = 1.0 - eps * rho
    sub_b = min(batch, 32)  # keep per-step temp array small in cache

    for k in range(steps):
        qw = np.zeros_like(w)
        done = 0
        while done < batch:
            nb = min(sub_b, batch - done)
            s_pos = rng.random((nl, replicas, nb, 1), dtype=np.float32) < 0.5
            p_v0 = np.where(s_pos, p_plus_pos, p_plus_neg)
            v0 = np.where(rng.random((nl, replicas, nb, nv), dtype=np.float32) < p_v0, 1.0, -1.0)
            v1 = np.where(rng.random((nl, replicas, nb, nv), dtype=np.float32) < 0.5, 1.0, -1.0)
            a0 = np.einsum("lrbi,lri->lrb", v0, w)
            a1 = np.einsum("lrbi,lri->lrb", v1, w)
            qw += np.einsum("lrbi,lrb->lri", v0, a0) - np.einsum("lrbi,lrb->lri", v1, a1)
            done += nb
        w_new = decay * w + (eps * inv_b) * qw
        norm = np.linalg.norm(w_new, axis=-1)
        w = w_new / norm[..., None]
        if k >= burn:
            acc_log += np.log(norm)
            acc_align += (w @ u) ** 2

    n_meas = steps - burn
    g_rep = acc_log / (n_meas * eps)
    al_rep = acc_align / n_meas
    sq = np.sqrt(replicas)
    return {
        "lambdas": lams,
        "gamma": g_rep.mean(axis=1),
        "gamma_se": g_rep.std(axis=1, ddof=1) / sq,
        "align": al_rep.mean(axis=1),
        "align_se": al_rep.std(axis=1, ddof=1) / sq,
    }


def run_full_be_lyapunov(out_path: Path) -> dict:
    """Compute full-space BE Lyapunov curves for Fig. 7 and exact zero-crossings for Fig. 9(a)."""
    t0 = time.time()
    # 1. Curves for Fig. 7: B = 1, 2, 4, 8, 16 on lambda grid covering Fig. 7 [-0.07, 0.11] in delta/lam_c
    fig5_lams = np.round(np.linspace(1.12, 1.34, 12), 4)
    fig5_curves = {}
    for b in (1, 2, 4, 8, 16):
        burn = 3_000 if b <= 4 else 1_500
        meas = max(4_000, int(60_000 // b))
        res = full_be_lyapunov_batch(fig5_lams, b, steps=burn + meas, burn=burn, replicas=32, seed=5100 + b)
        fig5_curves[str(b)] = {
            "B": b,
            "kappa": config.EPS / b,
            "lambdas": res["lambdas"].tolist(),
            "gamma": res["gamma"].tolist(),
            "gamma_se": res["gamma_se"].tolist(),
            "align": res["align"].tolist(),
            "align_se": res["align_se"].tolist(),
        }
        print(f"  BE full Lyapunov curve B={b} done ({time.time()-t0:.1f}s)", flush=True)

    # 2. High-precision zero crossings lambda_s^full(kappa) across all 16 FINE_BATCHES
    thresholds = []
    for b in config.FINE_BATCHES:
        kappa = config.EPS / b
        lam_1d = theory.be_threshold(kappa)
        if b == 1:
            grid = np.linspace(1.210, 1.250, 9)
            burn, meas, reps = 4_000, 100_000, 48
        elif b == 2:
            grid = np.linspace(1.220, 1.250, 7)
            burn, meas, reps = 4_000, 80_000, 48
        elif b == 3:
            grid = np.linspace(1.210, 1.238, 7)
            burn, meas, reps = 3_000, 50_000, 40
        elif b == 4:
            grid = np.linspace(1.204, 1.224, 6)
            burn, meas, reps = 2_500, 35_000, 36
        elif b <= 16:
            hw = 0.012
            grid = np.linspace(max(1.190, lam_1d - hw), lam_1d + hw, 5)
            burn, meas, reps = 2_000, int(80_000 // b), 32
        else:
            hw = 0.020
            grid = np.linspace(lam_1d - hw, lam_1d + hw, 5)
            burn, meas, reps = 1_500, max(1_500, int(60_000 // b)), 32

        res = full_be_lyapunov_batch(grid, b, steps=burn + meas, burn=burn, replicas=reps, seed=5200 + b)
        g, se, al = res["gamma"], res["gamma_se"], res["align"]
        # Weighted linear fit gamma(lam) = a + slope * (lam - lam_mid) near crossing
        # Pick 4 points closest to zero crossing if more than 4
        idx = np.argsort(np.abs(g))[: min(5, len(g))]
        idx = np.sort(idx)
        x = grid[idx]
        y = g[idx]
        w = 1.0 / np.maximum(se[idx], 1e-6) ** 2
        # Weighted linear regression y = c0 + c1 * x
        sw = w.sum()
        xm = (w * x).sum() / sw
        ym = (w * y).sum() / sw
        sxx = (w * (x - xm) ** 2).sum()
        sxy = (w * (x - xm) * (y - ym)).sum()
        slope = sxy / sxx
        intercept = ym - slope * xm
        lam_star = -intercept / slope
        # Propagated uncertainty on x-intercept: var(y_hat at lam_star) / slope^2
        var_y_at_star = 1.0 / sw + ((lam_star - xm) ** 2) / sxx
        lam_star_se = float(np.sqrt(var_y_at_star) / abs(slope))
        align_star = float(np.interp(lam_star, grid, al))
        thresholds.append({
            "B": b,
            "kappa": kappa,
            "lambda_s_1d": float(lam_1d),
            "lambda_s_full": float(lam_star),
            "lambda_s_full_se": lam_star_se,
            "slope": float(slope),
            "align_at_threshold": align_star,
            "grid_lambdas": grid.tolist(),
            "grid_gamma": g.tolist(),
            "grid_gamma_se": se.tolist(),
            "grid_align": al.tolist(),
        })
        print(
            f"  BE full threshold B={b:3d} (k={kappa:.2e}): "
            f"1D={lam_1d:.4f}, full={lam_star:.4f} +- {lam_star_se:.4f}, align={align_star:.3f}",
            flush=True,
        )

    # 3. Direct check at reviewer benchmark points (B=1, lam=1.24; B=2, lam=1.225)
    bench = {}
    for b, lam in ((1, 1.24), (2, 1.225)):
        res = full_be_lyapunov_batch(np.array([lam]), b, steps=120_000, burn=5_000, replicas=64, seed=5900 + b)
        bench[f"B{b}_lam{lam}"] = {
            "B": b,
            "lam": lam,
            "gamma_full": float(res["gamma"][0]),
            "gamma_full_se": float(res["gamma_se"][0]),
            "align": float(res["align"][0]),
            "gamma_1d": float(theory.lyapunov_exponent(lam, config.EPS / b)),
        }

    data = {
        "protocol": "Full 12x12 linearized discrete BE update w <- [(1 - eps rho)I + eps Q_bar]w, normalized every step",
        "fig5_curves": fig5_curves,
        "thresholds": thresholds,
        "benchmarks": bench,
        "runtime_s": time.time() - t0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, data, indent=1)
    return data


# ---------------------------------------------------------------------------
# Exact 12x6 enumeration of ||F_CD - F_ML||_F = O(||W||^5) (Appendix A)
# ---------------------------------------------------------------------------
def exact_ml_drift(chain: enumeration.ExactChain, weights: np.ndarray, rho: float = config.RHO) -> np.ndarray:
    """Exact maximum-likelihood weight drift (at b = c = 0) by enumeration over all 2^{N_v} states."""
    z = chain.visible @ weights
    t = np.tanh(z)
    pos = (chain.data_probability[:, None] * chain.visible).T @ t
    # Exact visible marginal p_Theta(v) proportional to prod_a 2 cosh(z_a(v))
    log_u = np.sum(np.logaddexp(z, -z), axis=1)
    log_u -= log_u.max()
    p_eq = np.exp(log_u)
    p_eq /= p_eq.sum()
    neg = (p_eq[:, None] * chain.visible).T @ t
    return pos - neg - rho * weights


def run_cd1_vs_ml_scaling(out_path: Path, lam: float = 1.22, nv: int = config.N_V, nh: int = config.N_H) -> dict:
    """Compute ||F_CD - F_ML||_F against ||W||_F on the exact 12 x 6 machine (Appendix A)."""
    chain = enumeration.ExactChain.latent_spike(nv, nh, lam)
    scales = np.geomspace(0.005, 0.5, 25)
    rng = np.random.default_rng(2026)

    # Generic random matrices (5 draws) + symmetric spike configuration W = alpha u sigma^T
    n_rand = 5
    rand_dirs = []
    for _ in range(n_rand):
        w0 = rng.standard_normal((nv, nh))
        w0 /= np.linalg.norm(w0)
        rand_dirs.append(w0)

    u = np.ones(nv) / np.sqrt(nv)
    sym_dir = np.outer(u, np.ones(nh))
    sym_dir /= np.linalg.norm(sym_dir)

    diff_rand = np.zeros((n_rand, scales.size))
    rel_rand = np.zeros((n_rand, scales.size))
    diff_sym = np.zeros(scales.size)
    rel_sym = np.zeros(scales.size)
    cov_diff_sym = np.zeros(scales.size)

    for j, s in enumerate(scales):
        for r, w0 in enumerate(rand_dirs):
            w = s * w0
            f_cd = chain.drift(w, config.RHO)
            f_ml = exact_ml_drift(chain, w, config.RHO)
            d = float(np.linalg.norm(f_cd - f_ml))
            diff_rand[r, j] = d
            rel_rand[r, j] = d / float(np.linalg.norm(f_ml))

        ws = s * sym_dir
        f_cd_s = chain.drift(ws, config.RHO)
        f_ml_s = exact_ml_drift(chain, ws, config.RHO)
        diff_sym[j] = float(np.linalg.norm(f_cd_s - f_ml_s))
        rel_sym[j] = diff_sym[j] / float(np.linalg.norm(f_ml_s))

        # Also check ||C^(1) - Cov_eq||_F = O(||W||^4)
        st = chain.statistics(ws, np.zeros(nv), np.zeros(nh), with_covariance=False)
        p1 = st["reconstruction"]
        z = chain.visible @ ws
        log_u = np.sum(np.logaddexp(z, -z), axis=1)
        log_u -= log_u.max()
        peq = np.exp(log_u)
        peq /= peq.sum()
        c1 = (p1[:, None] * chain.visible).T @ chain.visible
        ceq = (peq[:, None] * chain.visible).T @ chain.visible
        cov_diff_sym[j] = float(np.linalg.norm(c1 - ceq))

    # Fit log-log slopes on small-W region (s <= 0.05)
    small = scales <= 0.05 + 1e-12
    slope_rand = float(np.polyfit(np.log(scales[small]), np.log(diff_rand.mean(0)[small]), 1)[0])
    slope_sym = float(np.polyfit(np.log(scales[small]), np.log(diff_sym[small]), 1)[0])
    slope_cov = float(np.polyfit(np.log(scales[small]), np.log(cov_diff_sym[small]), 1)[0])

    data = {
        "nv": nv,
        "nh": nh,
        "lam": lam,
        "rho": config.RHO,
        "scales": scales.tolist(),
        "diff_rand_mean": diff_rand.mean(0).tolist(),
        "diff_rand_std": diff_rand.std(0, ddof=1).tolist(),
        "rel_rand_mean": rel_rand.mean(0).tolist(),
        "diff_sym": diff_sym.tolist(),
        "rel_sym": rel_sym.tolist(),
        "cov_diff_sym": cov_diff_sym.tolist(),
        "slope_rand_small": slope_rand,
        "slope_sym_small": slope_sym,
        "slope_cov_small": slope_cov,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, data, indent=1)
    print(
        f"  CD-1 vs ML O(W^5) check: slope_rand={slope_rand:.4f}, slope_sym={slope_sym:.4f}, "
        f"slope_cov={slope_cov:.4f}",
        flush=True,
    )
    return data


# ---------------------------------------------------------------------------
# Empirical crossover center and half-width from phase_grid P_u (Fig. 2(c,d))
# ---------------------------------------------------------------------------
def _hartree_profile(lam, lam_emp, w_emp, slope):
    d = lam - lam_emp
    return 0.5 * slope * (d + np.sqrt(d * d + 4.0 * w_emp * w_emp))


def extract_empirical_crossover(arc: Archive, out_path: Path, lam_max: float = 1.38) -> dict:
    """Fit the 3-parameter Hartree profile to unsmoothed P_u(lambda_u) on [1.02, lam_max]
    for every kappa row of the AS and NE phase diagrams."""
    out = {"lam_max": lam_max, "estimators": {}}
    for est in ("AS", "FC"):
        agg = arc.phase_grid(est)
        lams, kaps, z_pu = figures.grid_arrays(agg, "Pu")
        _, _, z_se = figures.grid_arrays(agg, "Pu_se")
        mask = lams <= lam_max + 1e-9
        x = lams[mask]
        rows = []
        for j, k in enumerate(kaps):
            lt, hw = theory.band(float(k), est)
            y = z_pu[j, mask]
            ye = np.maximum(z_se[j, mask], 1e-6)
            popt, pcov = curve_fit(
                _hartree_profile,
                x,
                y,
                p0=[lt, hw, 0.9],
                sigma=ye,
                absolute_sigma=True,
                bounds=([0.95, 1e-4, 0.1], [1.6, 1.0, 10.0]),
                maxfev=10_000,
            )
            perr = np.sqrt(np.diag(pcov))
            rows.append({
                "B": int(round(config.EPS / k)),
                "kappa": float(k),
                "lam_T_theory": float(lt),
                "hw_theory": float(hw),
                "lam_emp": float(popt[0]),
                "lam_emp_se": float(perr[0]),
                "hw_emp": float(popt[1]),
                "hw_emp_se": float(perr[1]),
                "slope": float(popt[2]),
            })
        out["estimators"][config.LABEL[est]] = rows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, out, indent=1)
    return out


# ---------------------------------------------------------------------------
# Replica-bootstrap uncertainties on the Fig. 1(b) kappa^{1/2} exponents (App. E.1)
# ---------------------------------------------------------------------------
def bootstrap_threshold_exponents(arc: Archive, out_path: Path, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Replica-bootstrap standard errors of the log-log slopes of |delta_eff| vs kappa at lambda_c."""
    rng = np.random.default_rng(seed)
    res = {}
    for est in ("AS", "FC"):
        g0 = config.LAMBDA_C + 1.0 if est == "AS" else config.LAMBDA_C
        for k_max_label, k_max in (("le_5e-3", 5e-3), ("le_2.5e-3", 2.5e-3)):
            ks, reps = [], []
            for b in sorted(config.BATCHES, reverse=True):
                k = config.EPS / b
                if k <= k_max + 1e-12:
                    d = arc.cut(est, b)
                    j = int(np.argmin(np.abs(np.array(d["lambdas"]) - config.LAMBDA_C)))
                    ks.append(k)
                    reps.append(np.array(d["Pu_rep"][j], dtype=float))
            ks_arr = np.array(ks)
            reps_arr = np.array(reps)
            rates = config.N_H * ks_arr * g0 / (2.0 * reps_arr.mean(axis=1))
            slope = float(np.polyfit(np.log(ks_arr), np.log(rates), 1)[0])
            idx = rng.integers(0, reps_arr.shape[1], size=(n_boot, reps_arr.shape[0], reps_arr.shape[1]))
            pu_b = np.take_along_axis(reps_arr[None, :, :], idx, axis=2).mean(axis=2)
            r_b = config.N_H * ks_arr[None, :] * g0 / (2.0 * pu_b)
            # Vectorized OLS slope
            lx = np.log(ks_arr)
            lx_c = lx - lx.mean()
            ly = np.log(r_b)
            slopes_b = ((ly - ly.mean(axis=1, keepdims=True)) * lx_c[None, :]).sum(axis=1) / (lx_c ** 2).sum()
            res[f"{config.LABEL[est]}_{k_max_label}"] = {
                "slope": slope,
                "slope_se": float(slopes_b.std(ddof=1)),
                "n_points": int(ks_arr.size),
                "kappas": ks_arr.tolist(),
            }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(out_path, res, indent=1)
    return res


def run_all_cpu_analyses(data_dir: Path | None = None, *, arc: Archive | None = None) -> dict:
    """Write CPU analyses into ``data_dir``, using the selected core results."""
    out_dir = Path(data_dir) if data_dir is not None else config.OUTPUT_DIR / "data" / "analyses"
    out_dir.mkdir(parents=True, exist_ok=True)
    arc = arc if arc is not None else Archive()
    print("=== Running CPU analyses ===", flush=True)
    cd1_ml = run_cd1_vs_ml_scaling(out_dir / "cd1_vs_ml_scaling.json")
    crossover = extract_empirical_crossover(arc, out_dir / "empirical_crossover.json")
    exponents = bootstrap_threshold_exponents(arc, out_dir / "threshold_exponents_bootstrap.json")
    be_lyap = run_full_be_lyapunov(out_dir / "be_full_lyapunov_nv12.json")
    print("=== All CPU analyses complete ===", flush=True)
    return {"cd1_vs_ml": cd1_ml, "crossover": crossover, "exponents": exponents, "be_lyapunov": be_lyap}
