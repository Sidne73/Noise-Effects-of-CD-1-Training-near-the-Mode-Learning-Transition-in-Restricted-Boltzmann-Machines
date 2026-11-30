"""Small CPU regressions for the run dependency and completion contracts."""
import csv
import json

import pytest

from cd1noise import cli, config, cpu_analyses, diagnostics, equilibrium_and_controls, experiments
from cd1noise.provenance import write_json


@pytest.mark.parametrize("from_core", [False, True])
def test_all_renders_selected_core_and_fresh_analyses(tmp_path, monkeypatch, from_core):
    out = tmp_path / "rerun"
    core = tmp_path / "existing-core" if from_core else out / "data"
    analyses = out / "data" / "analyses"
    stages = []

    def simulate(args):
        assert args.out / "data" == core
        assert args.dependencies is None
        core.mkdir(parents=True)
        stages.append("simulate")

    def cpu_stage(path, *, arc):
        assert path == analyses and arc.dir == core
        stages.append("cpu")

    def equilibrium_stage(name, **expected):
        def run(path, *, device, skip_existing, **kwargs):
            assert path == analyses and device == "cpu" and not skip_existing
            assert kwargs == expected
            stages.append(name)
        return run

    def diagnostic_stage(arc, path, result, *, device):
        assert arc.dir == core and path == analyses and device == "cpu"
        assert result == analyses / "diagnostics.json"
        stages.append("diagnostics")

    def report_stage(name):
        def run(args):
            assert args.data == core and args.analyses == analyses and args.out == out
            stages.append(name)
        return run

    def manifest_stage(path, core_path, analysis_path, *, environment):
        assert (path, core_path, analysis_path) == (out, core, analyses)
        assert environment["device"] == "cpu"
        stages.append("manifest")

    monkeypatch.setattr(cli, "cmd_simulate", simulate)
    monkeypatch.setattr(cpu_analyses, "run_all_cpu_analyses", cpu_stage)
    monkeypatch.setattr(equilibrium_and_controls, "run_kl_cuts", equilibrium_stage("kl_cuts"))
    monkeypatch.setattr(equilibrium_and_controls, "run_kl_phase_grid", equilibrium_stage("kl_grid", require_cuts=True))
    monkeypatch.setattr(equilibrium_and_controls, "run_be_amplitude_dist", equilibrium_stage("amplitude"))
    monkeypatch.setattr(equilibrium_and_controls, "run_robustness_controls", equilibrium_stage("controls"))
    monkeypatch.setattr(diagnostics, "run_diagnostics", diagnostic_stage)
    monkeypatch.setattr(cli, "cmd_checks", lambda args: stages.append("checks"))
    monkeypatch.setattr(cli, "cmd_numbers", report_stage("numbers"))
    monkeypatch.setattr(cli, "cmd_figures", report_stage("figures"))
    monkeypatch.setattr(cli, "_write_manifest", manifest_stage)

    args = ["all", "--out", str(out), "--device", "cpu"]
    expected = ["simulate"]
    if from_core:
        core.mkdir()
        args += ["--from-core", str(core)]
        expected = []
    cli.main(args)
    assert stages == expected + ["cpu", "kl_cuts", "kl_grid", "amplitude", "controls", "diagnostics",
                                 "checks", "numbers", "figures", "manifest"]


def test_small_core_grid_records_dependencies_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "ESTIMATORS", ("AS",))
    monkeypatch.setattr(experiments, "BATCHES", (1,))
    monkeypatch.setattr(experiments, "FINE_BATCHES", (1, 2))
    monkeypatch.setattr(config, "cut_lambdas", lambda: [1.1])
    monkeypatch.setattr(config, "fine_lambdas", lambda: [1.1, 1.2])
    for name, value in {"STEPS": 4, "WINDOW": 4, "EVAL_EVERY": 2, "N_REC": 4, "REPLICAS": 2}.items():
        monkeypatch.setattr(config, name, value)

    experiments.run_cuts(tmp_path, device="cpu")
    experiments.run_phase_grid(tmp_path, device="cpu", estimators=("AS",))
    table = tmp_path / "phase_grid_AS_nv12_nh6.csv"
    log = tmp_path / "phase_grid_runs_AS.jsonl"
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    initial_log = log.read_bytes()
    records = [json.loads(line) for line in initial_log.splitlines()]
    assert [record["lambdas"] for record in records] == [[1.2], [1.1, 1.2]]
    assert records[0]["environment"]["device"] == "cpu"
    assert len(records[0]["cut_inputs_sha256"]) == 1

    experiments.run_phase_grid(tmp_path, device="cpu", estimators=("AS",), skip_existing=True)
    assert initial_log == log.read_bytes()
    cut = tmp_path / "heatmap_AS_B1_nv12_nh6.json"
    cut.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Cut input is stale"):
        experiments.run_phase_grid(tmp_path, device="cpu", estimators=("AS",), skip_existing=True)


def test_invalid_json_serialization_preserves_previous_output(tmp_path):
    destination = tmp_path / "artifact.json"
    write_json(destination, {"estimate": 1.0})
    initial = destination.read_bytes()
    with pytest.raises(ValueError):
        write_json(destination, {"estimate": float("nan")})
    assert destination.read_bytes() == initial
    assert list(tmp_path.iterdir()) == [destination]
