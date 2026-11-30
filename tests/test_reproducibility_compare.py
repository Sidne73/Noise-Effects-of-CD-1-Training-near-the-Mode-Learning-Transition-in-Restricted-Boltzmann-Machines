"""Regression cases for artifact coverage, numeric tolerances and legacy missing values."""

import json
import math
import sys

import pytest

from cd1noise.archive import Archive
from cd1noise.compare import compare_directories


@pytest.fixture
def directories(tmp_path):
    candidate, reference = tmp_path / "candidate", tmp_path / "reference"
    candidate.mkdir()
    reference.mkdir()
    return candidate, reference


def test_compare_requires_inventory_and_schema(directories):
    candidate, reference = directories
    (reference / "run.json").write_text('{"ell": [0.1]}')
    (candidate / "extra.json").write_text('{"ell": [0.1]}')
    result = compare_directories(candidate, reference)
    assert not result.passed
    assert result.missing_files == ["run.json"]
    assert result.extra_files == ["extra.json"]

    (candidate / "run.json").write_text('{"unrelated": true}')
    assert not compare_directories(candidate, reference).passed
    (candidate / "run.json").write_text('{"ell": [0.1]}')
    assert compare_directories(candidate, reference).passed


@pytest.mark.parametrize("rows", ["4,1.20,0,0.1\n", "2,1.20,0,NaN\n", "2,1.20,0,0.1\n2,1.20,0,0.1\n", ""])
def test_compare_rejects_invalid_csv_rows(directories, rows):
    candidate, reference = directories
    header = "batch,lam_u,replica,ell\n"
    (reference / "grid.csv").write_text(header + "2,1.20,0,0.1\n")
    (candidate / "grid.csv").write_text(header + rows)
    assert not compare_directories(candidate, reference).passed


def test_compare_tolerance_applies_only_to_observables(directories):
    candidate, reference = directories
    path = candidate / "run.json"
    (reference / "run.json").write_text('{"config": {"seed": 5}, "ell": [0.1]}')
    path.write_text('{"config": {"seed": 5}, "ell": [0.101]}')
    assert not compare_directories(candidate, reference).passed
    assert compare_directories(candidate, reference, rtol=0.02).passed
    path.write_text('{"config": {"seed": 6}, "ell": [0.101]}')
    assert not compare_directories(candidate, reference, atol=2).passed


def test_compare_provenance_content_with_volatile_metadata(directories):
    candidate, reference = directories
    stable = {"estimator": "AS", "batch": 8, "seed": 500, "replicas": 2,
              "lambdas": [1.2], "source": "fine_grid", "protocol": {"eps": 0.02}}
    (reference / "grid.jsonl").write_text(json.dumps({**stable, "runtime_s": 5}) + "\n")
    path = candidate / "grid.jsonl"
    path.write_text(json.dumps({**stable, "runtime_s": 8, "environment": {"device": "cpu"}}) + "\n")
    assert compare_directories(candidate, reference).passed
    path.write_text(json.dumps({**stable, "seed": 501}) + "\n")
    assert not compare_directories(candidate, reference).passed


def test_legacy_missing_trace_values_are_position_specific(directories):
    candidate, reference = directories
    name = "traces_BC_B8_nv12_nh6.json"
    (reference / name).write_text('{"Pu_tau_int_t": [NaN, 1.0], "ell": [0.1]}')
    path = candidate / name
    path.write_text('{"Pu_tau_int_t": [null, 1.0], "ell": [0.1]}')
    assert math.isnan(Archive(candidate).trace("BE", 8)["Pu_tau_int_t"][0])
    assert compare_directories(candidate, reference).passed
    path.write_text('{"Pu_tau_int_t": [1.0, null], "ell": [0.1]}')
    assert not compare_directories(candidate, reference).passed
    path.write_text('{"Pu_tau_int_t": [NaN, 1.0], "ell": [NaN]}')
    with pytest.raises(ValueError, match="ell.*finite"):
        Archive(candidate).trace("BE", 8)


@pytest.mark.parametrize("with_pandas", [True, False])
def test_archive_requires_complete_grid_unless_requested(tmp_path, monkeypatch, with_pandas):
    if with_pandas:
        pytest.importorskip("pandas")
    else:
        monkeypatch.setitem(sys.modules, "pandas", None)
    path = tmp_path / "phase_grid_AS_nv12_nh6.csv"
    header = "eps,rho,batch,lam_u,replica,ell,Pu,Pt\n"
    row = "0.02,0.20,8,1.20,0,0.5,0.2,0.01\n"
    path.write_text(header + row)
    arc = Archive(tmp_path)
    with pytest.raises(ValueError, match="invalid phase-grid header"):
        arc.phase_grid("AS")
    assert arc.phase_grid("AS", require_complete=False)["ell"][0] == 0.5
    path.write_text(header + row * 2)
    with pytest.raises(ValueError, match="duplicate phase-grid machine key"):
        arc.phase_grid("AS", require_complete=False)


def test_paper_phase_grid_detects_missing_machine(tmp_path):
    reference = Archive().dir / "phase_grid_AS_nv12_nh6.csv"
    rows = reference.read_text().splitlines()
    (tmp_path / reference.name).write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="1 missing keys"):
        Archive(tmp_path).phase_grid("AS")
