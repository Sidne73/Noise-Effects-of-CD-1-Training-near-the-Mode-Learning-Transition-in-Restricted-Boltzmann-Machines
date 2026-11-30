"""The PyTorch simulator on the CPU: shapes, invariances and a short training run."""
from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch

from cd1noise import config, equilibrium_and_controls, experiments, simulation
from cd1noise.equilibrium_and_controls import _measure_with_biases
from cd1noise.simulation import RunConfig


def _gen(seed=0):
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return g


def test_be_update_vanishes_at_zero_weights():
    gen = _gen()
    m0 = torch.full((4,), 0.2, dtype=torch.float64)
    v0, _ = simulation.sample_data(m0, 8, 12, gen)
    w = torch.zeros((4, 12, 6), dtype=torch.float64)
    assert torch.count_nonzero(simulation.cd1_update(w, v0, "BC", gen)) == 0
    assert torch.count_nonzero(simulation.cd1_update(w, v0, "AS", gen)) > 0


def test_data_magnetization():
    gen = _gen(1)
    m0 = torch.tensor([0.3], dtype=torch.float64)
    v, s = simulation.sample_data(m0, 200_000, 5, gen)
    assert abs(float((v * s).mean()) - 0.3) < 5e-3


def test_short_run_format():
    cfg = RunConfig(estimator="FC", n_visible=8, n_hidden=4, lambdas=[1.1, 1.5], replicas=3,
                    eps=0.02, batch=4, steps=400, window=200, eval_every=50, n_rec=128, seed=5)
    per = simulation.train(cfg, device="cpu")
    assert per["ell"].shape == (2, 3) and per["n_eval"] == 4
    out = simulation.summarize(per, cfg)
    for k in simulation.OBSERVABLES:
        assert len(out[k]) == 2 and len(out[k + "_rep"][0]) == 3
        assert np.all(np.isfinite(out[k]))
    # same seed, same result
    again = simulation.summarize(simulation.train(cfg, device="cpu"), cfg)
    assert again["ell"] == out["ell"]


def test_measure_small_weights_matches_expansion():
    # Eq. (ell-small): u^T C1 u - 1 = (1 - 1/N_v)(P_u - P_t) + O(W^4).
    gen = _gen(2)
    nv, nh = 10, 3
    w = 0.01 * torch.randn((1, nv, nh), generator=gen, dtype=torch.float64)
    m0 = torch.tensor([0.2], dtype=torch.float64)
    lam = 1.0 + (nv - 1) * 0.04
    obs = simulation.measure(w, m0, torch.tensor([lam], dtype=torch.float64), 200_000, gen)
    expected = (1 - 1 / nv) * float(obs["Pu"] - obs["Pt"])
    assert math.isclose(float(obs["excess"]), expected, rel_tol=0.1, abs_tol=2e-6)


def test_growth_rate_runs():
    res = simulation.be_growth_rate(8, 3, [1.3], 4, 0.02, 8, steps=300, burn=100, seed=0,
                                    device="cpu")
    assert len(res["gamma"]) == 1 and np.isfinite(res["gamma"][0])


@pytest.fixture
def tiny_config():
    return RunConfig(estimator="NE", n_visible=3, n_hidden=2, lambdas=[1.2], replicas=1,
                     eps=0.02, batch=2, steps=2, window=2, eval_every=3, n_rec=8, seed=7)


@pytest.mark.parametrize("overrides,error", [
    ({"lambdas": [1.0]}, "lambdas"),
    ({"lambdas": [1.0 + 1e-9]}, "lambdas"),
    ({"lambdas": [4.0]}, "lambdas"),
    ({"window": 0}, "window"),
    ({"window": 3}, "window"),
    ({"eval_every": 0}, "eval_every"),
    ({"batch": 0}, "batch"),
    ({"n_rec": 0}, "n_rec"),
    ({"eps": float("nan")}, "eps"),
])
def test_invalid_config_rejected(tiny_config, overrides, error):
    with pytest.raises(ValueError, match=error):
        simulation.train(replace(tiny_config, **overrides), device="cpu")


def test_unsampled_half_and_single_replica_se_are_null(tiny_config):
    result = simulation.train(tiny_config, device="cpu")
    reference = simulation.train(replace(tiny_config, estimator="FC"), device="cpu")
    out = simulation.summarize(result, tiny_config)
    trace = simulation.train_traced(tiny_config, device="cpu")
    assert result["n_eval"] == 1
    assert out["ell"] == trace["ell"] == reference["ell"].mean(1).tolist()
    assert out["ell_se"] == trace["ell_se"] == [None]
    assert out["Pu_half1"] == [None]
    assert trace["Pu_half1_rep"] == [[None]]
    json.dumps(out, allow_nan=False)
    json.dumps(trace, allow_nan=False)


def test_cd1_rejects_broadcast_across_machines():
    with pytest.raises(ValueError, match="same M"):
        simulation.cd1_update(torch.zeros(1, 3, 2), torch.ones(2, 1, 3), "NE", _gen())


def test_trained_bias_observables_measure_values_without_sampling_extra_paths():
    w = torch.tensor([[[.20, -.10], [-.15, .10], [.35, -.20]]], dtype=torch.float64)
    b = torch.tensor([[.12, -.20, .15]], dtype=w.dtype)
    c = torch.tensor([[.01, .06]], dtype=w.dtype)
    m0 = torch.tensor([.25], dtype=w.dtype)
    lam = 1 + 2 * m0.square()
    gen = _gen(31)
    obs = _measure_with_biases(w, b, c, m0, lam, 64, gen)

    reference = _gen(31)
    v0, latent = simulation.sample_data(m0, 64, 3, reference)
    h0 = simulation.sample_spins(torch.sigmoid(2 * (v0 @ w + c[:, None, :])), reference)
    v1_mean = (h0 @ w.transpose(1, 2) + b[:, None, :]).tanh()
    eigvals, eigvecs = torch.linalg.eigh(w @ w.transpose(1, 2))
    expected_tau = (v1_mean.sum(2) * latent[..., 0]).mean(1) / (3 * m0)
    torch.testing.assert_close(obs["top"], eigvals[:, -1])
    torch.testing.assert_close(obs["ov"], eigvecs[:, :, -1].sum(1).square() / 3)
    torch.testing.assert_close(obs["tau"], expected_tau)
    assert torch.equal(gen.get_state(), reference.get_state())


def test_kl_grid_imports_only_a_completed_cut(tiny_config, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "N_V", 3)
    monkeypatch.setattr(config, "N_H", 2)
    monkeypatch.setattr(config, "ESTIMATORS", ("FC",))
    monkeypatch.setattr(config, "BATCHES", (2,))
    monkeypatch.setattr(config, "FINE_BATCHES", (2,))
    monkeypatch.setattr(config, "cut_lambdas", lambda: [1.2])
    monkeypatch.setattr(config, "fine_lambdas", lambda: [1.2, 1.4])

    def reference_run(est, batch, seed, lambdas=None):
        return replace(tiny_config, estimator=est, batch=batch, seed=seed,
                       lambdas=config.cut_lambdas() if lambdas is None else lambdas)

    monkeypatch.setattr(experiments, "reference_config", reference_run)
    equilibrium_and_controls.run_kl_cuts(tmp_path, batches=(2,), device="cpu", skip_existing=True)
    equilibrium_and_controls.run_kl_phase_grid(tmp_path, device="cpu", estimators=("FC",), require_cuts=True)
    cut = tmp_path / "kl_cuts_FC_B2_nv3_nh2.json"
    grid = tmp_path / "kl_phase_grid_FC_nv3_nh2.csv"
    original = grid.read_text()
    assert len(original.splitlines()) == 3
    cut.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="missing or unverified"):
        equilibrium_and_controls.run_kl_phase_grid(tmp_path, device="cpu", estimators=("FC",), require_cuts=True)

    equilibrium_and_controls.run_kl_cuts(tmp_path, batches=(2,), device="cpu", skip_existing=True)
    equilibrium_and_controls.run_kl_phase_grid(tmp_path, device="cpu", estimators=("FC",), require_cuts=True)
    assert grid.read_text() == original
