"""Analytic results of the paper.

Everything in this module is algebraic in the data moments of :mod:`cd1noise.data`, except
the deterministic learnability, which needs the root of a finite binomial sum.  No
simulation output and no enumeration enters.  Equation names refer to the labels of the
paper's LaTeX source.

Notation (Secs. 3-6):

=================  =========================================================================
``delta``          lambda_u - lambda_c, linear growth rate of the spike amplitudes
``mu_t``           lambda_t - lambda_c < 0, linear growth rate of the transverse weights
``g_s``, ``g_c``   self- and cross-column cubic couplings of the spike drift, Eq. (cubic-couplings)
``chi1``, ``chi2`` transverse feedback couplings, Eq. (cubic-couplings)
``K``              chi1 + (N_h - 1) chi2, Eq. (mu-dressed)
``Lambda_H``       Hartree stiffness 3 g_s + (N_h - 1) g_c, Eq. (effective-ou)
``Lambda_3``       cubic restoring coefficient g_s + (N_h - 1) g_c, Eq. (landau-branch)
``V_uu``           BE multiplicative noise along u, Eq. (v2)
``V_tu``           BE off-diagonal noise, Eq. (be-eta)
``Gamma_0/t``      unlearned noise variances along u / transverse, Eq. (Gamma0-Gammat)
=================  =========================================================================

Estimators are given by their archive keys "AS", "FC" (= NE) and "BC" (= BE); the paper
names are accepted as well.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq

from . import __version__, config
from .data import (LatentSpikeData, binomial_probabilities, mixed_fourth_moment,
                   m0_squared, spike_fourth_moment)
from .provenance import source_hash, write_json

NV, NH, RHO, LAMC = config.N_V, config.N_H, config.RHO, config.LAMBDA_C


# ---------------------------------------------------------------------------
# Couplings of the cubic drift and noise coefficients
# ---------------------------------------------------------------------------
def couplings(lam: float, nv: int = NV, nh: int = NH, rho: float = RHO) -> dict[str, float]:
    """All coefficients of Secs. 4-6 at mode strength ``lam``.

    The cubic couplings were checked against finite differences of the exactly enumerated
    drift (:func:`cd1noise.checks.cubic_couplings_fd`).
    """
    m2 = m0_squared(nv, lam)
    lam_t = 1.0 - m2
    mu4 = spike_fourth_moment(nv, lam)
    x2y2 = mixed_fourth_moment(nv, lam)
    g_s = mu4 / 3.0 - 1.0 / (3.0 * nv)
    g_c = 1.0 - 1.0 / nv
    chi1 = 1.0 / nv - x2y2
    chi2 = 1.0 / nv
    return {
        "delta": lam - 1.0 - rho,
        "mu_t": lam_t - 1.0 - rho,
        "lam_t": lam_t,
        "mu4": mu4,
        "g_s": g_s,
        "g_c": g_c,
        "chi1": chi1,
        "chi2": chi2,
        "K": chi1 + (nh - 1) * chi2,
        "Lambda_H": 3.0 * g_s + (nh - 1) * g_c,
        "Lambda_3": g_s + (nh - 1) * g_c,
        "V_uu": mu4 - lam ** 2 + 2.0 - 2.0 / nv,
        "V_tu": x2y2 + 1.0 - 2.0 / nv,
    }


def noise_variances(lam: float, estimator: str, nv: int = NV) -> tuple[float, float]:
    """Unlearned noise variances (Gamma_0, Gamma_t) of Eq. (Gamma0-Gammat).

    AS: (lambda_u + 1, lambda_t + 1); NE: (lambda_u, lambda_t); BE: (0, 0).
    """
    key = config.to_key(estimator)
    lam_t = 1.0 - m0_squared(nv, lam)
    if key == "AS":
        return lam + 1.0, lam_t + 1.0
    if key == "FC":
        return lam, lam_t
    return 0.0, 0.0


def temperatures(lam: float, kappa: float, estimator: str, nv: int = NV) -> tuple[float, float]:
    """Effective temperatures T_u = kappa Gamma_0 / 2 and T_t = kappa Gamma_t / 2."""
    g0, gt = noise_variances(lam, estimator, nv)
    return kappa * g0 / 2.0, kappa * gt / 2.0


# ---------------------------------------------------------------------------
# Additive noise (AS, NE): Hartree theory of Sec. 5
# ---------------------------------------------------------------------------
def hartree_root(d: float, stiffness: float, t_u: float) -> tuple[float, float]:
    """Negative root of Eq. (hartree): returns (sigma_x^2, delta_eff).

    delta_eff = (d - sqrt(d^2 + 4 Lambda_H T_u)) / 2 < 0 and sigma_x^2 = -T_u / delta_eff,
    with ``d`` the bare (Sec. 5.1) or dressed (Sec. 5.2) linear growth rate.
    """
    delta_eff = 0.5 * (d - math.sqrt(d * d + 4.0 * stiffness * t_u))
    return -t_u / delta_eff, delta_eff


def transverse_variance(lam: float, kappa: float, estimator: str, nv: int = NV,
                        nh: int = NH, rho: float = RHO) -> float:
    """Hartree transverse variance sigma_perp^2 per entry, the explicit root Eq. (s2-hartree)."""
    c = couplings(lam, nv, nh, rho)
    _, t_t = temperatures(lam, kappa, estimator, nv)
    mut = abs(c["mu_t"])
    q = nv * c["lam_t"] - 1.0
    return (math.sqrt(mut * mut + 4.0 * q * t_t) - mut) / (2.0 * q)


def hartree_spike_power(lam: float, kappa: float, estimator: str, nv: int = NV,
                        nh: int = NH, rho: float = RHO) -> float:
    """Sec. 5.1: P_u = N_h sigma_x^2 with the transverse weights neglected."""
    c = couplings(lam, nv, nh, rho)
    t_u, _ = temperatures(lam, kappa, estimator, nv)
    return nh * hartree_root(c["delta"], c["Lambda_H"], t_u)[0]


def additive_state(lam: float, kappa: float, estimator: str, nv: int = NV, nh: int = NH,
                   rho: float = RHO) -> dict[str, float]:
    """Sec. 5.2: dressed Hartree state and the truncation ell_trunc of Eq. (ell-as-ne-theory).

    Returns P_u, P_t, sigma_perp^2 ("s2"), the noise-induced shift Delta-delta of
    Eq. (delta-shift), delta_eff and ell_trunc ("ell").
    """
    c = couplings(lam, nv, nh, rho)
    t_u, _ = temperatures(lam, kappa, estimator, nv)
    s2 = transverse_variance(lam, kappa, estimator, nv, nh, rho)
    shift = c["K"] * (nv - 1) * s2
    sigma_x2, delta_eff = hartree_root(c["delta"] + shift, c["Lambda_H"], t_u)
    ell = (1.0 - 1.0 / nv) * nh * (sigma_x2 - s2) / (lam - 1.0)
    return {"P_u": nh * sigma_x2, "P_t": nh * s2, "s2": s2, "delta_shift": shift,
            "delta_eff": delta_eff, "ell": ell}


def band(kappa: float, estimator: str, nv: int = NV, nh: int = NH,
         rho: float = RHO) -> tuple[float, float]:
    """Crossover band center lambda_T(kappa), Eq. (lambda-T), and half-width sqrt(Lambda_H T_u).

    Both are evaluated with the couplings and noise variances at lambda_c.
    """
    lam_c = 1.0 + rho
    c = couplings(lam_c, nv, nh, rho)
    t_u, _ = temperatures(lam_c, kappa, estimator, nv)
    s2 = transverse_variance(lam_c, kappa, estimator, nv, nh, rho)
    return lam_c - c["K"] * (nv - 1) * s2, math.sqrt(c["Lambda_H"] * t_u)


def linear_spike_floor(lam, kappa: float, estimator: str, nh: int = NH, rho: float = RHO):
    """Linear Ornstein-Uhlenbeck floor P_u^lin = N_h kappa Gamma_0 / (2 |delta|), Eq. (linear-floor)."""
    lam = np.asarray(lam, dtype=float)
    gamma0 = lam + 1.0 if config.to_key(estimator) == "AS" else lam
    return nh * kappa * gamma0 / (2.0 * np.abs(lam - 1.0 - rho))


def weak_signal_plateau(kappa: float, estimator: str, nh: int = NH, rho: float = RHO) -> float:
    """Sub-threshold plateau of ell as lambda_u -> 1, Eq. (ell-plateau)."""
    gamma0 = 2.0 if config.to_key(estimator) == "AS" else 1.0
    return nh * kappa * (gamma0 + rho) / (2.0 * rho ** 2)


# ---------------------------------------------------------------------------
# Multiplicative noise (BE): Sec. 6
# ---------------------------------------------------------------------------
def lyapunov_exponent(lam: float, kappa: float, nv: int = NV, nh: int = NH,
                      rho: float = RHO) -> float:
    """Top Lyapunov exponent of the spike amplitude, gamma = delta - kappa V_uu / 2, Eq. (lyapunov)."""
    c = couplings(lam, nv, nh, rho)
    return c["delta"] - kappa * c["V_uu"] / 2.0


def be_threshold(kappa: float, nv: int = NV, nh: int = NH, rho: float = RHO) -> float:
    """Delayed threshold lambda_s solving lambda_s = lambda_c + kappa V_uu(lambda_s)/2, Eq. (be-threshold)."""
    lam_c = 1.0 + rho
    return brentq(lambda lam: lyapunov_exponent(lam, kappa, nv, nh, rho), lam_c, lam_c + 2.0)


def be_state(lam: float, kappa: float, nv: int = NV, nh: int = NH, rho: float = RHO,
             renormalize: bool = True) -> dict[str, float]:
    """Sec. 6.2: stationary BE state and the truncation ell_trunc^BE of Eq. (ell-be-theory).

    <alpha^2> = gamma / (Lambda_3 + Delta_3) above lambda_s and 0 below, with E|eta|^2 of
    Eq. (be-eta) and Delta_3 of Eq. (be-renorm).  ``renormalize=False`` drops Delta_3.
    """
    c = couplings(lam, nv, nh, rho)
    eta2 = (nv - 1) * kappa * c["V_tu"] / (2.0 * abs(c["mu_t"]))
    delta3 = (eta2 * (-c["chi1"] + (nh - 1) * (1.0 - c["chi2"] - 2.0 / nv))
              if renormalize else 0.0)
    gamma = c["delta"] - kappa * c["V_uu"] / 2.0
    alpha2 = max(gamma, 0.0) / (c["Lambda_3"] + delta3)
    ell = nh * (1.0 - 1.0 / nv) * (1.0 - eta2 / (nv - 1)) * alpha2 / (lam - 1.0)
    return {"ell": ell, "alpha2": alpha2, "P_u": nh * alpha2,
            "P_t": nh * eta2 * alpha2 / (nv - 1), "gamma": gamma, "Lambda_3": c["Lambda_3"],
            "Delta_3": delta3, "eta2": eta2, "V_uu": c["V_uu"]}


# ---------------------------------------------------------------------------
# Deterministic learnability (Sec. 3.3 and Appendix B.3), exact binomial sums
# ---------------------------------------------------------------------------
class SymmetricConfiguration:
    """Noiseless CD-1 dynamics in the symmetric configuration W = alpha u sigma^T.

    Every column amplitude obeys d alpha/dt = phi(alpha) with the amplitude drift of
    Eq. (branch-drift), evaluated exactly as a finite sum over the binomial counts of
    Appendix B.3.
    """

    def __init__(self, lam: float, nv: int = NV, nh: int = NH, rho: float = RHO):
        self.lam, self.nv, self.nh, self.rho = lam, nv, nh, rho
        self.x, self.prob = LatentSpikeData(nv, lam).spike_distribution()

    def phi(self, alpha: float) -> float:
        """Amplitude drift phi(alpha), Eq. (branch-drift)."""
        nv, nh, x, p = self.nv, self.nh, self.x, self.prob
        positive = np.sum(p * x * np.tanh(alpha * x))
        s0 = 2 * np.arange(nh + 1) - nh                                  # hidden sums S^0
        p_hidden = binomial_probabilities(nh, 0.5 * (1.0 + np.tanh(alpha * x)))
        x1 = (2.0 * np.arange(nv + 1) - nv) / np.sqrt(nv)                 # reconstructed X^1
        p_visible = binomial_probabilities(nv, 0.5 * (1.0 + np.tanh(alpha * s0 / np.sqrt(nv))))
        negative_given_hidden = p_visible @ (x1 * np.tanh(alpha * x1))
        negative = np.sum(p[:, None] * p_hidden * negative_given_hidden[None, :])
        return float(positive - negative - self.rho * alpha)

    def reconstruction_excess(self, alpha: float) -> float:
        """E[(u.v1)^2] - 1 = (N_v - 1) E[tanh^2(alpha S^0 / sqrt N_v)], Eq. (ell-mean)."""
        nv, nh = self.nv, self.nh
        s0 = 2 * np.arange(nh + 1) - nh
        p_hidden = binomial_probabilities(nh, 0.5 * (1.0 + np.tanh(alpha * self.x)))
        t2 = np.tanh(alpha * s0 / np.sqrt(nv)) ** 2
        return float((nv - 1) * np.sum(self.prob[:, None] * p_hidden * t2[None, :]))

    def learnability(self, alpha: float) -> float:
        """Learnability of the configuration with amplitude ``alpha``."""
        return self.reconstruction_excess(alpha) / (self.lam - 1.0)

    def root(self, alpha_max: float = 4.0) -> float:
        """Stable positive root alpha_star of phi, or 0 if phi has none."""
        grid = np.geomspace(1e-6, alpha_max, 400)
        values = np.array([self.phi(a) for a in grid])
        crossing = np.flatnonzero((values[:-1] > 0) & (values[1:] < 0))
        if crossing.size == 0:
            return 0.0
        i = int(crossing[0])
        return float(brentq(self.phi, grid[i], grid[i + 1]))


def deterministic_learnability(lam: float, nv: int = NV, nh: int = NH,
                               rho: float = RHO) -> float:
    """ell_mean of Eq. (ell-mean): the learnability reached by the noiseless flow."""
    if lam <= 1.0 + rho:
        return 0.0
    conf = SymmetricConfiguration(lam, nv, nh, rho)
    return conf.learnability(conf.root())


def deterministic_learnability_curve(cache: Path | None = None, n: int = 121,
                                     nv: int = NV, nh: int = NH, rho: float = RHO):
    """Return ell_mean on a grid including lambda_c, with an optional JSON cache keyed by the inputs."""
    lams = np.unique(np.concatenate((np.linspace(1.0, 1.80, n), [1.0 + rho])))
    if cache is not None:
        cache = Path(cache)
        cache_key = {"schema": 1, "cd1noise": __version__, "source_sha256": source_hash(),
                     "numpy": np.__version__, "scipy": scipy.__version__,
                     "n": int(n), "nv": int(nv), "nh": int(nh), "rho": float(rho)}
        try:
            record = json.loads(cache.read_text(encoding="utf-8"))
            if record["key"] == cache_key and np.array_equal(record["lambdas"], lams):
                values = np.asarray(record["ell_mean"], dtype=float)
                if values.shape == lams.shape and np.all(np.isfinite(values)):
                    return lams, values
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            # Legacy, malformed, or incomplete cache entries are regenerated.
            pass
    values = np.array([deterministic_learnability(l, nv, nh, rho) for l in lams])
    if cache is not None:
        write_json(cache, {"key": cache_key, "lambdas": lams.tolist(), "ell_mean": values.tolist()})
    return lams, values


# ---------------------------------------------------------------------------
# Gibbs density of the spike sector (Appendix D.4): the 6.6% offset of the Hartree closure
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _angular_samples(nh: int, n: int = 20_000, seed: int = 11) -> np.ndarray:
    """q = sum_a theta_a^4 for directions theta drawn uniformly on the unit sphere."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, nh))
    theta = z / np.linalg.norm(z, axis=1, keepdims=True)
    return (theta ** 4).sum(1)


def gibbs_spike_power(lam: float, kappa: float, estimator: str, quartic: bool = True,
                      nv: int = NV, nh: int = NH, rho: float = RHO, n_radial: int = 1200) -> float:
    """P_u = <|x|^2> under the stationary density exp(-U(x)/T_u) of Eq. (gibbs-x).

    The integral is done in polar coordinates, x = r theta: a radial quadrature on 1200
    points and an average over 60 quantiles of q = sum_a theta_a^4, the only angular
    variable of U.  With ``quartic=True`` the potential is the quartic one of Eq. (potential);
    otherwise the exact potential of the symmetric configuration (integral of phi) replaces
    its isotropic part.  At lambda_c the ratio to the Hartree power is kappa-independent.
    """
    c = couplings(lam, nv, nh, rho)
    t_u, _ = temperatures(lam, kappa, estimator, nv)
    conf = SymmetricConfiguration(lam, nv, nh, rho)
    a_det = conf.root() if lam > 1.0 + rho else 0.0
    r_noise = math.sqrt(nh * max(t_u, 1e-12)) * 6.0 / max(abs(c["delta"]), 0.02) ** 0.5
    r_max = max(3.0 * math.sqrt(nh) * a_det, r_noise, 1e-3)
    r = np.linspace(r_max / n_radial, r_max, n_radial)
    alpha = r / math.sqrt(nh)
    if quartic:
        v = -c["delta"] * alpha ** 2 / 2.0 + c["Lambda_3"] * alpha ** 4 / 4.0
    else:
        v = -cumulative_trapezoid([conf.phi(a) for a in alpha], alpha, initial=0.0)
    anisotropy = (c["g_s"] - c["g_c"]) / 4.0
    qs = np.quantile(_angular_samples(nh), np.linspace(0.005, 0.995, 60))
    log_w = (-(nh * v[None, :] + anisotropy * (qs[:, None] - 1.0 / nh) * r[None, :] ** 4) / t_u
             + (nh - 1) * np.log(r[None, :]))
    w = np.exp(log_w - log_w.max())
    z = np.trapezoid(w, r, axis=1)
    r2 = np.trapezoid(w * r[None, :] ** 2, r, axis=1)
    return float(r2.sum() / z.sum())
