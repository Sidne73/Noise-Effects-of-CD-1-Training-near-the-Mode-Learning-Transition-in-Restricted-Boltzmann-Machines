"""Checks of the analytic coefficients against the exactly enumerated CD-1 path (Appendix D.1).

All checks run on the CPU in seconds to minutes and need no simulation output:

* :func:`unlearned_covariances`  Gamma_0 and Gamma_t of Eq. (Gamma0-Gammat) at W = 0;
* :func:`cubic_couplings_fd`     g_s, g_c, chi1, chi2 of Eq. (cubic-couplings);
* :func:`be_noise_fd`            V_uu and V_tu of Eqs. (v2) and (be-eta);
* :func:`transverse_closure_fd`  the coefficients K and 1 - N_v lambda_t - K of the dressed
                                 transverse rate, Eq. (mu-dressed);
* :func:`be_renorm_bracket`      the bracket of Eq. (be-renorm) (columns sharing one
                                 transverse direction, as under BE);
* :func:`fd_convergence`         the above at three step sizes: the error falls by about
                                 four per halving (central differences);
* :func:`be_norm_growth`         the norm growth rate of Eq. (be-growth), by Monte Carlo and
                                 by direct simulation of the linearized BE update.
"""
from __future__ import annotations

import numpy as np

from . import config, theory
from .enumeration import VARIANT, ExactChain, path_statistics

NV, NH, RHO = config.N_V, config.N_H, config.RHO


def transverse_basis(nv: int, rng: np.random.Generator):
    """Spike direction u and an orthonormal basis T (nv x (nv-1)) of its complement."""
    u = np.ones(nv) / np.sqrt(nv)
    a = rng.standard_normal((nv, nv))
    a[:, 0] = u
    q, _ = np.linalg.qr(a)
    q[:, 0] *= np.sign(q[:, 0] @ u)
    return u, q[:, 1:]


def mixed_coefficient(f, x: float, y: float) -> float:
    """Coefficient c of x y^2 in f(x, y), from a combination odd in x and even in y.

    Terms of other parities (for instance y^3 feeding the carrier direction) cancel exactly,
    so only the step size limits the accuracy (error O(x^2, y^2)).
    """
    num = (f(x, y) + f(x, -y) - f(-x, y) - f(-x, -y)) - 2.0 * (f(x, 0.0) - f(-x, 0.0))
    return num / (4.0 * x * y * y)


# ---------------------------------------------------------------------------
# Noise at the unlearned point
# ---------------------------------------------------------------------------
def unlearned_covariances(lam: float = 1.22, nv: int = NV, nh: int = NH) -> dict[str, dict]:
    """Gamma_0 = Var(u.g_a) and Gamma_t = Var(e.g_a) at W = 0 for AS, NE and BE, by enumeration."""
    chain = ExactChain.latent_spike(nv, nh, lam)
    u, t = transverse_basis(nv, np.random.default_rng(0))
    out = {}
    for est, variant in VARIANT.items():
        cov = path_statistics(chain, np.zeros((nv, nh)), np.zeros(nv), np.zeros(nh),
                              variant)["covariance"][: nv * nh, : nv * nh]
        e_u = np.zeros(nv * nh)
        e_u[:nv] = u                                   # column a = 0 in column-major vec W
        e_t = np.zeros(nv * nh)
        e_t[:nv] = t[:, 0]
        g0, gt = theory.noise_variances(lam, est, nv)
        out[config.LABEL[est]] = {"Gamma_0": float(e_u @ cov @ e_u), "Gamma_0_theory": g0,
                                  "Gamma_t": float(e_t @ cov @ e_t), "Gamma_t_theory": gt}
    return out


# ---------------------------------------------------------------------------
# Cubic couplings of the spike drift
# ---------------------------------------------------------------------------
def cubic_couplings_fd(lam: float = 1.22, step: float = 0.03, nv: int = NV, nh: int = NH,
                       rho: float = RHO, n_transverse: int = 3, seed: int = 0) -> dict[str, float]:
    """g_s, g_c, chi1, chi2 by central finite differences of the enumerated drift.

    chi1 and chi2 are averaged over ``n_transverse`` directions of a random orthonormal
    basis of the transverse space (the analytic expressions are isotropic averages).
    """
    chain = ExactChain.latent_spike(nv, nh, lam)
    u, t = transverse_basis(nv, np.random.default_rng(seed))
    delta = lam - 1.0 - rho
    zero = np.zeros((nv, nh))
    x = y = step

    def spike_drift(w: np.ndarray) -> float:
        return float(u @ chain.drift(w, rho)[:, 0])

    def g_s_at(xx: float) -> float:
        w = zero.copy()
        w[:, 0] = xx * u
        return -(spike_drift(w) / xx - delta) / xx ** 2

    g_s = (4.0 * g_s_at(x / 2.0) - g_s_at(x)) / 3.0          # Richardson extrapolation

    def f_gc(xa: float, xb: float) -> float:
        w = zero.copy()
        w[:, 0], w[:, 1] = xa * u, xb * u
        return spike_drift(w)

    g_c = -mixed_coefficient(f_gc, x, y)
    chi1, chi2 = [], []
    for k in range(min(n_transverse, nv - 1)):
        def f_chi1(xa, yy, k=k):
            w = zero.copy()
            w[:, 0] = xa * u + yy * t[:, k]
            return spike_drift(w)

        def f_chi2(xa, yy, k=k):
            w = zero.copy()
            w[:, 0], w[:, 1] = xa * u, yy * t[:, k]
            return spike_drift(w)

        chi1.append(mixed_coefficient(f_chi1, x, y))
        chi2.append(mixed_coefficient(f_chi2, x, y))
    c = theory.couplings(lam, nv, nh, rho)
    return {"step": step, "g_s": g_s, "g_c": g_c, "chi1": float(np.mean(chi1)),
            "chi2": float(np.mean(chi2)), "g_s_closed": c["g_s"], "g_c_closed": c["g_c"],
            "chi1_closed": c["chi1"], "chi2_closed": c["chi2"]}


# ---------------------------------------------------------------------------
# BE noise coefficients
# ---------------------------------------------------------------------------
def be_noise_fd(lam: float = 1.22, amp: float = 0.05, nv: int = NV, nh: int = NH,
                n_transverse: int = 5, seed: int = 0) -> dict[str, float]:
    """V_uu and V_tu as the curvatures of the BE noise along u, Var(u.g_a), at W = 0.

    Var(u.g_a) = V_uu x_a^2 + V_tu |w_perp,a|^2 + ... for a column with spike amplitude x_a
    and transverse part w_perp,a (Sec. 6).
    """
    chain = ExactChain.latent_spike(nv, nh, lam)
    rng = np.random.default_rng(seed)
    u = np.ones(nv) / np.sqrt(nv)
    a = rng.standard_normal((nv, nv))
    a[:, 0] = u
    t = np.linalg.qr(a)[0][:, 1:]
    zero = np.zeros((nv, nh))
    e = np.zeros(nv * nh)
    e[:nv] = u

    def var_u(w: np.ndarray) -> float:
        cov = path_statistics(chain, w, np.zeros(nv), np.zeros(nh), VARIANT["BC"])["covariance"]
        return float(e @ cov[: nv * nh, : nv * nh] @ e)

    g0 = var_u(zero)

    def curvature(make) -> float:
        return (var_u(make(amp)) + var_u(make(-amp)) - 2.0 * g0) / (2.0 * amp ** 2)

    def spike(s):
        w = zero.copy()
        w[:, 0] = s * u
        return w

    v_uu = curvature(spike)
    v_tu = []
    for k in range(n_transverse):
        def transverse(s, k=k):
            w = zero.copy()
            w[:, 0] = s * t[:, k]
            return w
        v_tu.append(curvature(transverse))
    c = theory.couplings(lam, nv, nh)
    return {"step": amp, "V_uu": v_uu, "V_tu": float(np.mean(v_tu)),
            "V_uu_closed": c["V_uu"], "V_tu_closed": c["V_tu"], "Gamma_0_BE": g0}


# ---------------------------------------------------------------------------
# Gaussian closure of the transverse drift
# ---------------------------------------------------------------------------
def transverse_closure_fd(lam: float = 1.22, step: float = 0.03, nv: int = NV, nh: int = NH,
                          rho: float = RHO, seed: int = 0) -> dict[str, float]:
    """Coefficients of sigma_x^2 and sigma_perp^2 in the dressed transverse rate, Eq. (mu-dressed).

    Under the Gaussian closure of Appendix C.3, the linear coefficient of zeta_a = e.w_a in
    the transverse drift e.F_a is mu_t + sum_k sigma_k^2 c_k, where c_k is the coefficient of
    zeta_a W_k^2 (k running over every weight entry, in the basis u, e_1, ..., e_{N_v-1} of
    every column) and the carrier entry itself enters as 3 c_self, from <zeta^3>.  Summing
    the c_k measured by finite differences over the spike entries gives K, and over the
    transverse entries 1 - N_v lambda_t - K.
    """
    chain = ExactChain.latent_spike(nv, nh, lam)
    u, t = transverse_basis(nv, np.random.default_rng(seed))
    zero = np.zeros((nv, nh))
    e = t[:, 0]                                            # carrier direction, column a = 0
    mu_t = (1.0 - (lam - 1.0) / (nv - 1.0)) - 1.0 - rho

    def carrier_drift(w: np.ndarray) -> float:
        return float(e @ chain.drift(w, rho)[:, 0])

    def entry(b: int, direction: np.ndarray):
        def with_entry(z: float, s: float) -> np.ndarray:
            w = zero.copy()
            w[:, 0] += z * e
            w[:, b] += s * direction
            return w
        return with_entry

    coeff_x = 0.0
    for b in range(nh):                                     # spike entries x_b
        make = entry(b, u)
        coeff_x += mixed_coefficient(lambda z, s, make=make: carrier_drift(make(z, s)), step, step)
    coeff_perp = 0.0
    for b in range(nh):                                     # transverse entries of every column
        for k in range(nv - 1):
            if b == 0 and k == 0:
                def f_self(z):
                    w = zero.copy()
                    w[:, 0] = z * e
                    return carrier_drift(w)
                c_self = (f_self(step) - f_self(-step) - 2.0 * mu_t * step) / (2.0 * step ** 3)
                coeff_perp += 3.0 * c_self
                continue
            make = entry(b, t[:, k])
            coeff_perp += mixed_coefficient(lambda z, s, make=make: carrier_drift(make(z, s)),
                                            step, step)
    c = theory.couplings(lam, nv, nh, rho)
    return {"step": step, "K": coeff_x, "K_closed": c["K"],
            "Q": coeff_perp, "Q_closed": 1.0 - nv * c["lam_t"] - c["K"]}


# ---------------------------------------------------------------------------
# BE cubic renormalization
# ---------------------------------------------------------------------------
def be_renorm_bracket(lam: float = 1.22, alpha: float = 0.03, s: float = 0.3, nv: int = NV,
                      nh: int = NH, rho: float = RHO, n_transverse: int = 4,
                      seed: int = 3) -> dict[str, float]:
    """Bracket of Eq. (be-renorm), chi1 + (N_h - 1)(chi2 - 1 + 2/N_v), from the enumerated drift.

    All columns are w_a = alpha (u + s e) with one shared transverse direction e, as under
    BE; the alpha^3 s^2 coefficient of u.F_a is extracted by central differences in s and
    averaged over ``n_transverse`` directions e.
    """
    chain = ExactChain.latent_spike(nv, nh, lam)
    u, t = transverse_basis(nv, np.random.default_rng(seed))
    values = []
    for k in range(n_transverse):
        def spike_drift(ss, k=k):
            w = np.outer(alpha * (u + ss * t[:, k]), np.ones(nh))
            return float(np.mean(u @ chain.drift(w, rho)))
        values.append((spike_drift(s) + spike_drift(-s) - 2.0 * spike_drift(0.0))
                      / (2.0 * s * s * alpha ** 3))
    c = theory.couplings(lam, nv, nh, rho)
    return {"lam": lam, "alpha": alpha, "s": s, "enumerated": float(np.mean(values)),
            "closed": c["chi1"] + (nh - 1) * (c["chi2"] - 1.0 + 2.0 / nv)}


def fd_convergence(lam: float = 1.22) -> dict[str, list]:
    """All finite-difference checks at three step sizes (quadratic convergence)."""
    return {
        "lam": lam,
        "cubic": [cubic_couplings_fd(lam, h) for h in (0.06, 0.03, 0.015)],
        "be_noise": [be_noise_fd(lam, a) for a in (0.05, 0.025, 0.0125)],
        "transverse_closure": [transverse_closure_fd(lam, h) for h in (0.06, 0.03, 0.015)],
        "be_renorm": [be_renorm_bracket(lam, a, s) for a, s in ((0.03, 0.3), (0.015, 0.2))],
    }


# ---------------------------------------------------------------------------
# BE norm growth at large kappa
# ---------------------------------------------------------------------------
def be_norm_growth(seed: int = 1) -> dict[str, list]:
    """Check of Eq. (be-growth) on isotropic data (lambda_u = 1).

    (1) Monte Carlo of the bracket E|(A - EA) w|^2 - 2 Var(w.A w) for w = u and for a random
        direction, against 2(N_v - 5) + 8 sum_i w_i^4;
    (2) the asymptotic growth rate of ln|w| under the linearized BE update
        w <- w + eps (A_bar - rho) w for one column, against
        -rho + kappa (N_v - 5 + 4 <sum_i w_i^4>).
    """
    rng = np.random.default_rng(seed)

    def sample_v0(n, nv, m0):
        s = np.where(rng.random((n, 1)) < 0.5, -1.0, 1.0)
        return np.where(rng.random((n, nv)) < 0.5 * (1 + m0 * s), 1.0, -1.0)

    def bracket(nv, w, n=400_000):
        v0 = sample_v0(n, nv, 0.0)
        v1 = np.where(rng.random((n, nv)) < 0.5, 1.0, -1.0)
        a0, a1 = v0 @ w, v1 @ w
        aw = v0 * a0[:, None] - v1 * a1[:, None]
        t1 = np.mean(((aw - aw.mean(0)) ** 2).sum(1))
        return t1 - 2.0 * np.var(a0 ** 2 - a1 ** 2)

    def growth(nv, rho, eps, batch, steps=60_000, burn=5_000):
        w = rng.standard_normal(nv)
        w /= np.linalg.norm(w)
        acc, s4, count = 0.0, 0.0, 0
        for k in range(steps):
            v0 = sample_v0(batch, nv, 0.0)
            v1 = np.where(rng.random((batch, nv)) < 0.5, 1.0, -1.0)
            aw = (v0.T @ (v0 @ w) - v1.T @ (v1 @ w)) / batch
            w_new = w + eps * (aw - rho * w)
            norm = np.linalg.norm(w_new)
            if k >= burn:
                acc += np.log(norm)
                s4 += (w ** 4).sum()
                count += 1
            w = w_new / norm
        return acc / count / eps, s4 / count

    out = {"bracket": [], "growth": []}
    for nv in (12, 24, 48):
        u = np.ones(nv) / np.sqrt(nv)
        z = rng.standard_normal(nv)
        z -= (z @ u) * u
        z /= np.linalg.norm(z)
        for name, w in (("u", u), ("random", z)):
            out["bracket"].append({"nv": nv, "w": name, "monte_carlo": float(bracket(nv, w)),
                                   "closed": float(2 * (nv - 5) + 8 * (w ** 4).sum())})
    for nv, batch in ((12, 1), (24, 2), (48, 4)):
        eps, rho = config.EPS, config.RHO
        kappa = eps / batch
        g, s4 = growth(nv, rho, eps, batch)
        out["growth"].append({"nv": nv, "B": batch, "measured": float(g),
                              "closed": float(-rho + kappa * (nv - 5 + 4 * s4))})
    return out
