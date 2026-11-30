"""Analytic results: values quoted in the paper and limiting behavior."""
import math

import numpy as np
import pytest

from cd1noise import config, theory
from cd1noise.data import LatentSpikeData, mixed_fourth_moment, spike_fourth_moment


def test_quoted_couplings():
    c = theory.couplings(1.22)
    assert c["V_uu"] == pytest.approx(4.385, abs=5e-4)            # Sec. 6.1
    assert c["V_tu"] == pytest.approx(1.797, abs=5e-4)            # Sec. 6.2
    c = theory.couplings(config.LAMBDA_C)
    assert c["K"] == pytest.approx(-0.45, abs=5e-3)               # Sec. 5.2
    assert c["Lambda_3"] / c["Lambda_H"] == pytest.approx(0.70, abs=5e-3)


def test_moments_against_sampling():
    rng = np.random.default_rng(0)
    data = LatentSpikeData(12, 1.4)
    v = data.sample(400_000, rng)
    x = v.sum(1) / math.sqrt(12)
    e = np.zeros(12)
    e[0], e[1] = 1 / math.sqrt(2), -1 / math.sqrt(2)            # unit vector orthogonal to u
    assert np.mean(x ** 4) == pytest.approx(spike_fourth_moment(12, 1.4), rel=1e-2)
    assert np.mean(x ** 2 * (v @ e) ** 2) == pytest.approx(mixed_fourth_moment(12, 1.4), rel=1e-2)


def test_unlearned_noise_variances():
    assert theory.noise_variances(1.3, "AS") == pytest.approx((2.3, 2.0 - 0.3 / 11))
    assert theory.noise_variances(1.3, "NE") == pytest.approx((1.3, 1.0 - 0.3 / 11))
    assert theory.noise_variances(1.3, "BE") == (0.0, 0.0)


def test_hartree_root_limits():
    stiffness, t_u = 7.0, 1e-4
    s2, d_eff = theory.hartree_root(-0.5, stiffness, t_u)          # deep below threshold
    assert d_eff < 0 and s2 == pytest.approx(t_u / 0.5, rel=1e-2)
    s2, d_eff = theory.hartree_root(0.5, stiffness, t_u)           # well above threshold
    assert d_eff < 0 and s2 == pytest.approx(0.5 / stiffness, rel=1e-2)
    s2, d_eff = theory.hartree_root(0.0, stiffness, t_u)           # at threshold, Eq. (rate-threshold)
    assert d_eff == pytest.approx(-math.sqrt(stiffness * t_u))


def test_truncation_finite_at_isotropy():
    # Both sectors dressed at the same level: ell_trunc stays finite as lambda_u -> 1.
    for est in ("AS", "NE"):
        ell = [theory.additive_state(1.0 + d, 0.01, est)["ell"] for d in (1e-3, 1e-5)]
        assert np.all(np.isfinite(ell)) and ell[0] == pytest.approx(ell[1], rel=1e-2)


def test_be_threshold():
    lam_s = [theory.be_threshold(k) for k in (1e-4, 1e-3, 1e-2)]
    assert config.LAMBDA_C < lam_s[0] < lam_s[1] < lam_s[2]
    assert theory.lyapunov_exponent(lam_s[2], 1e-2) == pytest.approx(0.0, abs=1e-10)
    assert theory.be_state(lam_s[2] - 1e-3, 1e-2)["ell"] == 0.0
    assert theory.be_state(lam_s[2] + 0.05, 1e-2)["ell"] > 0.0


def test_deterministic_learnability():
    assert theory.deterministic_learnability(1.15) == 0.0
    near, far = theory.deterministic_learnability(1.21), theory.deterministic_learnability(1.6)
    assert 0.0 < near < far < 1.0
    # Linear onset, Eq. (ell-mean) expanded: ell ~ N_h (1 - 1/N_v) delta / (Lambda_3 (lambda_u - 1))
    c = theory.couplings(1.201)
    onset = config.N_H * (1 - 1 / config.N_V) * c["delta"] / (c["Lambda_3"] * 0.201)
    assert theory.deterministic_learnability(1.201) == pytest.approx(onset, rel=2e-2)


def test_gibbs_offset():
    # Appendix D.4: the Hartree closure underestimates P_u at lambda_c by a kappa-independent 6.6%.
    for kappa in (1e-4, 1e-3):
        ratio = (theory.gibbs_spike_power(config.LAMBDA_C, kappa, "AS")
                 / theory.hartree_spike_power(config.LAMBDA_C, kappa, "AS"))
        assert ratio == pytest.approx(1.066, abs=1.5e-3)
