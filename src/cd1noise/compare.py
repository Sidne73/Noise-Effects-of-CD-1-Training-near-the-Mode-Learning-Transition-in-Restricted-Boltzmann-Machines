"""Compare regenerated numerical artifacts and per-run protocols with a reference directory."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .archive import _TRACE_MISSING, _unique_json_object, validate_phase_grid_keys
from .experiments import PHASE_GRID_COLUMNS, PHASE_GRID_HALVES


_ARTIFACT_SUFFIXES = {".json", ".csv", ".jsonl"}
_RUN_METADATA = {"runtime_s", "total_runtime_s", "environment", "date", "device", "cut_inputs_sha256", "cut_sha256",
                 "max_abs_diff_vs_archive", "max_abs_gamma_diff_vs_archive"}
_PROTOCOL_FIELDS = {
    "B", "batch", "seed", "replica", "replicas", "lam", "lam_u", "lambdas", "kappa", "kappa_eff",
    "eps", "rho", "eps_bin", "eps_eff", "rho_bin", "n_visible", "n_hidden", "n_rec", "steps", "window",
    "eval_every", "sigma0", "n_eval", "drift_batch", "pu_every", "window_start_t", "window_mid_t",
    "t_pu", "t_eval", "Pu_block_t", "ell_block_t",
}
_BIAS_PLACEHOLDERS = {f"{name}{suffix}" for name in ("ov", "top", "tau") for suffix in ("", "_se", "_rep")}
_CSV_TEXT = {"source", "estimator", "label", "dtype"}
_CSV_KEYS = ("batch", "lam_u", "replica")
_LOG_KEYS = {"estimator", "batch", "seed", "replicas", "lambdas", "source", "protocol"}


@dataclass
class FileComparison:
    """Coverage and discrepancies for one artifact."""

    name: str
    compared_values: int = 0
    max_abs_difference: float = 0.0
    mismatch_count: int = 0
    examples: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.compared_values > 0 and self.mismatch_count == 0

    def mismatch(self, message: str) -> None:
        self.mismatch_count += 1
        if len(self.examples) < 3:
            self.examples.append(message)


@dataclass
class ComparisonResult:
    """The complete expected inventory and the outcome of comparison."""

    files: list[FileComparison]
    missing_files: list[str]
    extra_files: list[str]

    @property
    def passed(self) -> bool:
        return bool(self.files) and not self.missing_files and all(item.passed for item in self.files)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)


def _read_phase_logs(path: Path) -> dict[int, dict]:
    rows = {}
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            row = json.loads(line, object_pairs_hook=_unique_json_object)
            if not isinstance(row, dict) or not _LOG_KEYS <= row.keys():
                raise ValueError(f"{path}:{line_number}: incomplete phase-grid provenance")
            batch = row["batch"]
            if type(batch) is not int or batch <= 0 or batch in rows:
                raise ValueError(f"{path}:{line_number}: invalid or duplicate batch {batch!r}")
            rows[batch] = row
    if not rows:
        raise ValueError(f"{path}: empty phase-grid provenance")
    if path.name.startswith("phase_grid_runs_") and rows.keys() != set(config.FINE_BATCHES):
        raise ValueError(f"{path}: incomplete phase-grid provenance for minibatches {sorted(rows)}")
    return rows


def _csv_rows(path: Path) -> tuple[set[str], dict[tuple[int, float, int], dict]]:
    rows = {}
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        if path.name.startswith("phase_grid_"):
            required = set(PHASE_GRID_COLUMNS)
        elif path.name.startswith("kl_phase_grid_"):
            required = {*_CSV_KEYS, "estimator", "label", "seed", "kappa", "Pu", "Pt", "ell", "ell_eq", "kl",
                        "kl_unif", "kl_rel"}
        else:
            required = {*_CSV_KEYS, "ell"}
        columns = set(header)
        if not required <= columns or len(header) != len(columns):
            raise ValueError(f"{path}: invalid CSV header, missing fields {sorted(required - columns)}")
        for raw in reader:
            try:
                if None in raw or None in raw.values():
                    raise ValueError("row width differs from header")
                row = {}
                for name in header:
                    value = raw[name]
                    if name in _CSV_TEXT:
                        if not value:
                            raise ValueError(f"missing {name}")
                        row[name] = value
                    elif name in PHASE_GRID_HALVES and not value and raw.get("source") == "heatmap_v1":
                        row[name] = None
                    else:
                        value = float(value)
                        if not math.isfinite(value):
                            raise ValueError(f"{name} must be finite")
                        row[name] = value
                batch, lam, replica = (row[key] for key in _CSV_KEYS)
                if not batch.is_integer() or not replica.is_integer():
                    raise ValueError("batch and replica must be integers")
                key = (int(batch), lam, int(replica))
                if key in rows:
                    raise ValueError(f"duplicate machine key {key}")
                rows[key] = row
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    validate_phase_grid_keys(path, rows, require_complete=path.name.startswith(("phase_grid_", "kl_phase_grid_")))
    return columns, rows


def _is_undefined(value) -> bool:
    return value is None or type(value) is float and math.isnan(value)


def _compare_value(actual, expected, path: str, outcome: FileComparison, atol: float, rtol: float,
                   *, exact: bool = False, allow_undefined: bool = False, placeholder: bool = False) -> None:
    if isinstance(expected, dict) and isinstance(actual, dict):
        required = expected.keys() - _RUN_METADATA
        found = actual.keys() - _RUN_METADATA
        if required != found:
            outcome.mismatch(f"{path}: missing keys {sorted(required - found)}, unexpected keys {sorted(found - required)}")
        for key in expected:
            if key not in required or key not in actual:
                continue
            root = path == "$"
            _compare_value(
                actual[key], expected[key], f"{path}.{key}", outcome, atol, rtol,
                exact=exact or key in _PROTOCOL_FIELDS or key in {"config", "protocol"},
                allow_undefined=(root and outcome.name.startswith("traces_BC_") and key in _TRACE_MISSING),
                placeholder=(root and outcome.name.startswith("ctrl_trained_biases_") and key in _BIAS_PLACEHOLDERS),
            )
        return
    if isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            outcome.mismatch(f"{path}: expected {len(expected)} entries, found {len(actual)}")
            return
        for i, (a, b) in enumerate(zip(actual, expected)):
            _compare_value(a, b, f"{path}[{i}]", outcome, atol, rtol, exact=exact,
                           allow_undefined=allow_undefined, placeholder=placeholder)
        return
    if allow_undefined and _is_undefined(expected) and _is_undefined(actual):
        return
    outcome.compared_values += 1
    if type(expected) in (int, float) and type(actual) in (int, float):
        if not math.isfinite(expected) or not math.isfinite(actual):
            outcome.mismatch(f"{path}: expected finite values, found {actual!r} and {expected!r}")
            return
        if placeholder and expected == 0:
            # Historical trained-bias archives did not calculate these fields.
            return
        diff = abs(actual - expected)
        outcome.max_abs_difference = max(outcome.max_abs_difference, diff)
        if diff > (0.0 if exact else atol + rtol * abs(expected)):
            outcome.mismatch(f"{path}: {actual!r} differs from {expected!r}")
    elif type(actual) is not type(expected) or actual != expected or expected is None:
        outcome.mismatch(f"{path}: {actual!r} differs from or is invalid for {expected!r}")


def _compare_file(data: Path, reference: Path, outcome: FileComparison, atol: float, rtol: float) -> None:
    if data.suffix == ".csv":
        actual_columns, actual = _csv_rows(data)
        expected_columns, expected = _csv_rows(reference)
        if actual_columns != expected_columns:
            outcome.mismatch(f"CSV columns: missing {sorted(expected_columns - actual_columns)}, "
                             f"unexpected {sorted(actual_columns - expected_columns)}")
            return
        missing, extra = expected.keys() - actual.keys(), actual.keys() - expected.keys()
        if missing or extra:
            outcome.mismatch(f"CSV machine keys: {len(missing)} missing {sorted(missing)[:3]}, "
                             f"{len(extra)} unexpected {sorted(extra)[:3]}")
            return
        for key, row in expected.items():
            for column, value in row.items():
                _compare_value(actual[key][column], value, f"{key}.{column}", outcome, atol, rtol,
                               exact=column in _PROTOCOL_FIELDS, allow_undefined=column in PHASE_GRID_HALVES)
    elif data.suffix == ".jsonl":
        actual, expected = _read_phase_logs(data), _read_phase_logs(reference)
        if actual.keys() != expected.keys():
            outcome.mismatch(f"JSONL batch keys {sorted(actual)} differ from {sorted(expected)}")
            return
        for batch, row in expected.items():
            _compare_value(actual[batch], row, f"batch={batch}", outcome, atol, rtol, exact=True)
    else:
        actual, expected = _read_json(data), _read_json(reference)
        if data.name.startswith("constnoise_") and isinstance(actual, dict) and isinstance(expected, dict):
            # Older full-control files imply this flag via the filename.
            if not data.name.startswith("constnoise_spike_"):
                expected.setdefault("spike_only", False)
                actual.setdefault("spike_only", False)
        _compare_value(actual, expected, "$", outcome, atol, rtol)


def _artifacts(directory: Path) -> set[str]:
    if not directory.is_dir():
        return set()
    return {path.name for path in directory.iterdir() if path.is_file() and path.suffix in _ARTIFACT_SUFFIXES}


def compare_directories(data: Path, reference: Path, *, atol: float = 0.0, rtol: float = 0.0) -> ComparisonResult:
    """Compare all reference artifacts, including the stable fields of phase-grid JSONL logs.

    Observables default to exact numeric comparison. ``atol`` and ``rtol`` apply to values
    only, with tolerance ``atol + rtol * abs(reference)``. Machine keys, schema and
    protocols must agree exactly. Extra candidate artifacts and volatile metadata do
    not affect the outcome. The reference directory defines the expected inventory.
    """
    if any(not math.isfinite(tol) or tol < 0 for tol in (atol, rtol)):
        raise ValueError("comparison tolerances must be finite and nonnegative")
    data, reference = Path(data), Path(reference)
    expected, available = _artifacts(reference), _artifacts(data)
    result = ComparisonResult([], sorted(expected - available), sorted(available - expected))
    if not expected:
        print(f"FAIL: no reference artifacts in {reference}")
    if result.missing_files:
        print(f"FAIL: {len(result.missing_files)} required artifacts missing from {data}: "
              f"{', '.join(result.missing_files[:8])}" + (", …" if len(result.missing_files) > 8 else ""))
    if result.extra_files:
        print(f"Extra artifacts outside reference inventory: {', '.join(result.extra_files)}")
    for name in sorted(expected & available):
        item = FileComparison(name)
        try:
            _compare_file(data / name, reference / name, item, atol, rtol)
        except (OSError, ValueError, OverflowError) as exc:
            item.mismatch(str(exc))
        if not item.passed:
            print(f"FAIL {name}: " + ("; ".join(item.examples) or "no comparable values"))
        elif item.max_abs_difference > 0:
            print(f"Within tolerance {name}: maximum absolute difference {item.max_abs_difference:.3g}")
        result.files.append(item)
    passed = sum(item.passed for item in result.files)
    print(f"{'PASS' if result.passed else 'FAIL'}: {passed}/{len(expected)} expected artifacts matched "
          f"(including {sum(name.endswith('.jsonl') for name in expected)} provenance logs)")
    return result
