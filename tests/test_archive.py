"""The shipped archive: completeness, provenance, and two figures as a smoke test."""
import json

import pytest

from cd1noise import config
from cd1noise.archive import Archive
from cd1noise.experiments import CONSTANT_NOISE_RUNS, KAPPA_TESTS, SIZE_CONFIGS, cut_seed


@pytest.fixture(scope="module")
def arc():
    return Archive()


def test_files_present(arc):
    for est in config.ESTIMATORS:
        for b in config.BATCHES:
            assert arc.has(f"heatmap_{est}_B{b}_nv12_nh6.json")
            assert arc.has(f"traces_{est}_B{b}_nv12_nh6.json")
        for _, nv, nh, b in SIZE_CONFIGS:
            assert arc.has(f"sizes_{est}_B{b}_nv{nv}_nh{nh}.json")
        for eps, b, _ in KAPPA_TESTS:
            assert arc.has(f"kappatest_eps{eps}_{est}_B{b}_nv12_nh6.json")
        assert arc.has(f"phase_grid_{est}_nv12_nh6.csv")
    for est, nv, b in CONSTANT_NOISE_RUNS:
        assert arc.has(f"constnoise_{est}_B{b}_nv{nv}_nh6.json")
        assert arc.has(f"constnoise_spike_{est}_B{b}_nv{nv}_nh6.json")


def test_seeds_and_protocol(arc):
    for est in config.ESTIMATORS:
        for b in config.BATCHES:
            c = arc.cut(est, b)["config"]
            assert c["seed"] == cut_seed(est, b)
            assert (c["steps"], c["window"], c["n_rec"], c["replicas"]) == (30_000, 10_000, 2048, 16)


def test_phase_grid_complete(arc):
    agg = arc.phase_grid("BE")
    assert len(agg["n"]) == 73 * 16 and int(agg["n"].min()) == 16


def test_analyses_archive_present():
    an_dir = config.ANALYSES_DIR
    for name in (
        "be_full_lyapunov_nv12.json",
        "cd1_vs_ml_scaling.json",
        "empirical_crossover.json",
        "threshold_exponents_bootstrap.json",
        "be_amplitude_dist_nv12_nh6.json",
        "kl_phase_grid_AS_nv12_nh6.csv",
        "kl_phase_grid_FC_nv12_nh6.csv",
        "kl_phase_grid_BC_nv12_nh6.csv",
        "diagnostics.json",
    ):
        assert (an_dir / name).exists(), f"missing {an_dir / name}"


def test_threshold_rates(arc):
    rows = {r["B"]: r for r in arc.threshold_rates("AS")}
    # rate = N_h kappa Gamma_0 / (2 P_u) at lambda_c
    assert rows[256]["rate"] == pytest.approx(0.0248353390, rel=1e-8)


def test_two_figures(arc, tmp_path):
    from cd1noise import figures
    paths = figures.make_figures(arc, tmp_path, only={"fig07", "fig18"})
    assert len(paths) == 4 and all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_numbers_row_count(arc):
    from cd1noise.summaries import paper_numbers
    rows = paper_numbers(arc)
    assert len(rows) >= 20
    json.dumps(rows)
