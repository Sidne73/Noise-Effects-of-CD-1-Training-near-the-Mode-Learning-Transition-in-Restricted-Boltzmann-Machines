"""Regression checks for figure input provenance, selection, and rendering."""

import json
import re
from shutil import copyfile

import numpy as np
import pytest

from cd1noise import config, paper_figures, summaries, theory
from cd1noise.archive import Archive


@pytest.mark.parametrize("selection", [set(), {""}, {"fig01", "fig99"}])
def test_invalid_figure_selection_fails_before_writing(tmp_path, selection):
    with pytest.raises(ValueError, match="figure select"):
        paper_figures.make_all_figures(Archive(), config.ANALYSES_DIR, tmp_path, only=selection)
    assert not list(tmp_path.iterdir())


def test_figures_and_numbers_require_explicit_diagnostic_input(tmp_path):
    bootstrap = "threshold_exponents_bootstrap.json"
    copyfile(config.ANALYSES_DIR / bootstrap, tmp_path / bootstrap)
    with pytest.raises(FileNotFoundError, match="diagnostics.json"):
        paper_figures.fig_cd1_cd2_trained(tmp_path, tmp_path / "figures")
    with pytest.raises(FileNotFoundError, match="diagnostics.json"):
        summaries.paper_numbers(Archive(), analyses_dir=tmp_path)

    fresh_path = tmp_path / "fresh_diagnostics.json"
    copyfile(config.ANALYSES_DIR / "diagnostics.json", fresh_path)
    paths = paper_figures.fig_cd1_cd2_trained(tmp_path, tmp_path / "figures", diagnostics_path=fresh_path)
    assert all(path.is_file() for path in paths)


def test_kl_phase_grid_rejects_missing_machines(tmp_path):
    path = tmp_path / "phase_grid.csv"
    path.write_text("batch,lam_u,replica,kl\n8,1.2,0,0.01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete paper phase grid"):
        paper_figures._read_kl_phase_csv(path)


def test_amplitude_figure_rejects_missing_batch(tmp_path):
    name = "be_amplitude_dist_nv12_nh6.json"
    data = json.loads((config.ANALYSES_DIR / name).read_text(encoding="utf-8"))
    del data["batches"]["32"]
    (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    copyfile(config.ANALYSES_DIR / "diagnostics.json", tmp_path / "diagnostics.json")
    out = tmp_path / "figures"
    with pytest.raises(ValueError, match="missing batches 32"):
        paper_figures.fig_be_amplitude_dist(tmp_path, out)
    assert not out.exists()


def test_learnability_cache_is_keyed_by_protocol(tmp_path, monkeypatch):
    cache = tmp_path / "learnability.json"
    cache.write_text('{"lambdas": [1.2], "ell_mean": [99]}', encoding="utf-8")
    calls = []

    def evaluate(lam, nv, nh, rho):
        calls.append(lam)
        return lam + nv + nh + rho

    monkeypatch.setattr(theory, "deterministic_learnability", evaluate)
    lams, values = theory.deterministic_learnability_curve(cache, n=3, nv=6, nh=3, rho=0.2)
    np.testing.assert_allclose(values, lams + 9.2)
    calls.clear()
    theory.deterministic_learnability_curve(cache, n=3, nv=6, nh=3, rho=0.2)
    assert not calls

    lams, values = theory.deterministic_learnability_curve(cache, n=3, nv=6, nh=4, rho=0.3)
    np.testing.assert_allclose(values, lams + 10.3)
    assert calls == list(lams)
    assert json.loads(cache.read_text(encoding="utf-8"))["key"]["nh"] == 4


def test_be_phase_pdf_embeds_full_size_heatmap(tmp_path):
    pdf, _ = paper_figures.fig09_learnability_be(Archive(), config.ANALYSES_DIR, tmp_path)
    images = re.findall(rb"/Subtype /Image\s+/Width (\d+)\s+/Height (\d+)", pdf.read_bytes())
    assert any(int(width) > 500 and int(height) > 600 for width, height in images)
