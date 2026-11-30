"""Exact enumeration on small machines: the statements of Sec. 2 and Sec. 4.1."""
import numpy as np
import pytest

from cd1noise import checks, theory
from cd1noise.enumeration import VARIANT, ExactChain, path_statistics

NV, NH, LAM = 6, 3, 1.5


@pytest.fixture(scope="module")
def chain():
    return ExactChain.latent_spike(NV, NH, LAM)


def _stats(chain, w, est):
    return path_statistics(chain, w, np.zeros(NV), np.zeros(NH), VARIANT[est])


def test_same_mean_drift(chain):
    w = 0.3 * np.random.default_rng(1).standard_normal((NV, NH))
    means = [_stats(chain, w, est)["mean"] for est in ("AS", "FC", "BC")]
    assert np.allclose(means[0], means[1]) and np.allclose(means[0], means[2])
    drift = chain.statistics(w, np.zeros(NV), np.zeros(NH), with_covariance=False)["drift_W"]
    assert np.allclose(means[0][: NV * NH], drift.reshape(-1, order="F"))


def test_covariance_ordering(chain):
    # Eq. (psd-order): Gamma_AS - Gamma_NE is positive semidefinite at any parameter value.
    w = 0.4 * np.random.default_rng(2).standard_normal((NV, NH))
    diff = _stats(chain, w, "AS")["covariance"] - _stats(chain, w, "FC")["covariance"]
    assert np.linalg.eigvalsh(diff).min() > -1e-12


def test_as_covariance_matches_blocks(chain):
    w = 0.2 * np.random.default_rng(3).standard_normal((NV, NH))
    blocks = chain.statistics(w, np.zeros(NV), np.zeros(NH))
    cov = _stats(chain, w, "AS")["covariance"]
    gamma_ww = np.transpose(blocks["gamma_WW"], (1, 0, 3, 2)).reshape(NV * NH, NV * NH)
    assert np.allclose(cov[: NV * NH, : NV * NH], gamma_ww)


def test_unlearned_point(chain):
    # Eq. (Gamma-zero): finite additive noise under AS and NE, none under BE.
    zero = np.zeros((NV, NH))
    cov = _stats(chain, zero, "BC")["covariance"]
    nw = NV * NH
    assert np.allclose(cov[:nw, :], 0.0)                     # weights: no noise at all
    assert np.allclose(cov[nw + NV:, nw + NV:], 0.0)         # hidden biases: none either
    assert np.trace(cov[nw:nw + NV, nw:nw + NV]) > 0.0      # visible biases: v0 - v1 fluctuates
    res = checks.unlearned_covariances(LAM, NV, NH)
    for est in ("AS", "NE", "BE"):
        assert res[est]["Gamma_0"] == pytest.approx(res[est]["Gamma_0_theory"], abs=1e-12)
        assert res[est]["Gamma_t"] == pytest.approx(res[est]["Gamma_t_theory"], abs=1e-12)


def test_cubic_couplings():
    r = checks.cubic_couplings_fd(LAM, 0.02, NV, NH)
    for k in ("g_s", "g_c", "chi1", "chi2"):
        assert r[k] == pytest.approx(r[k + "_closed"], abs=5e-3)


def test_transverse_closure():
    r = checks.transverse_closure_fd(LAM, 0.02, NV, NH)
    assert r["K"] == pytest.approx(r["K_closed"], abs=5e-3)
    assert r["Q"] == pytest.approx(r["Q_closed"], abs=2e-2)


def test_be_noise():
    r = checks.be_noise_fd(LAM, 0.02, NV, NH, n_transverse=3)
    assert r["V_uu"] == pytest.approx(r["V_uu_closed"], rel=2e-3)
    assert r["V_tu"] == pytest.approx(r["V_tu_closed"], rel=2e-3)
    assert r["Gamma_0_BE"] == pytest.approx(0.0, abs=1e-14)
    assert theory.couplings(LAM, NV, NH)["V_uu"] == pytest.approx(r["V_uu_closed"])
