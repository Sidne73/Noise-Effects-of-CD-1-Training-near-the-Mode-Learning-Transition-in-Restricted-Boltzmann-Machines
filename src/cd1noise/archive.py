"""Read access to simulation results, archived or regenerated.

:class:`Archive` wraps a directory with the files written by :mod:`cd1noise.experiments`
(by default the read-only archive ``data/archive`` shipped with the repository).  Figures
and summaries only talk to this class, so the same code draws the paper's figures from the
archive and from freshly regenerated data.  The file formats are documented in
``data/README.md``.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config
from .config import EPS, LAMBDA_C, N_H, N_V, RHO
from .experiments import PHASE_GRID_COLUMNS, PHASE_GRID_HALVES


_TRACE_MISSING = {"Pu_block_norm_mean", "Pu_block_norm_se", "Pu_tau_int_t"}


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key {name!r}")
        result[name] = value
    return result


def _validate_archive_value(value, path: str, *, allow_missing: bool = False):
    if isinstance(value, dict):
        return {key: _validate_archive_value(child, f"{path}.{key}") for key, child in value.items()}
    if isinstance(value, list):
        return [_validate_archive_value(child, f"{path}[{i}]", allow_missing=allow_missing)
                for i, child in enumerate(value)]
    if allow_missing and (value is None or type(value) is float and math.isnan(value)):
        return math.nan
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{path}: expected a finite value, found {value!r}")
    return value


def validate_phase_grid_keys(
    path: Path, keys: Iterable[tuple[int, float, int]], *, require_complete: bool = True
) -> None:
    """Check unique machine keys and, by default, the complete manuscript grid."""
    seen = set()
    for batch, lam, replica in keys:
        key = (batch, lam, replica)
        if (not math.isfinite(batch) or batch <= 0 or batch != int(batch) or not math.isfinite(lam)
                or not math.isfinite(replica) or replica < 0 or replica != int(replica)):
            raise ValueError(f"{path}: invalid phase-grid machine key {key}")
        if key in seen:
            raise ValueError(f"{path}: duplicate phase-grid machine key {key}")
        seen.add(key)
    if not seen:
        raise ValueError(f"{path}: no phase-grid rows")
    if require_complete:
        expected = {(b, lam, r) for b in config.FINE_BATCHES for lam in config.fine_lambdas()
                    for r in range(config.REPLICAS)}
        missing, unexpected = expected - seen, seen - expected
        if missing or unexpected:
            raise ValueError(
                f"{path}: incomplete paper phase grid: {len(missing)} missing keys "
                f"{sorted(missing)[:3]}; {len(unexpected)} unexpected keys {sorted(unexpected)[:3]}"
            )


_GRID_TEXT = {"source", "estimator", "label", "dtype"}
_GRID_INTS = {"n_visible", "n_hidden", "batch", "steps", "window", "eval_every", "n_rec", "seed", "replica"}
_GRID_NUMBERS = set(PHASE_GRID_COLUMNS) - _GRID_TEXT - set(PHASE_GRID_HALVES)
_GRID_MINIMUM = {"eps", "rho", "batch", "lam_u", "replica", "ell", "Pu", "Pt"}
_PAPER_PROTOCOL = {
    "n_visible": N_V, "n_hidden": N_H, "steps": config.STEPS, "window": config.WINDOW,
    "eval_every": config.EVAL_EVERY, "n_rec": config.N_REC, "sigma0": config.SIGMA0,
    "dtype": "float32",
}


def _read_phase_grid(path: Path, estimator: str, require_complete: bool) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = reader.fieldnames or []
        required = set(PHASE_GRID_COLUMNS) if require_complete else _GRID_MINIMUM
        missing = required - set(columns)
        if missing or len(columns) != len(set(columns)):
            raise ValueError(f"{path}: invalid phase-grid header (missing fields: {sorted(missing)})")
        cut_lambdas = set(config.cut_lambdas())
        number_fields = [name for name in columns if name in _GRID_NUMBERS]
        for raw in reader:
            try:
                if None in raw or None in raw.values():
                    raise ValueError("row width differs from header")
                row = raw.copy()
                for name in number_fields:
                    value = float(raw[name])
                    if not math.isfinite(value):
                        raise ValueError(f"{name} must be finite")
                    if name in _GRID_INTS:
                        if not value.is_integer():
                            raise ValueError(f"{name} must be an integer")
                        value = int(value)
                    row[name] = value
                if abs(row["eps"] - EPS) > 1e-12 or abs(row["rho"] - RHO) > 1e-12:
                    if require_complete:
                        raise ValueError("eps or rho differs from the paper protocol")
                    continue
                if require_complete:
                    for name, expected in _PAPER_PROTOCOL.items():
                        if row[name] != expected:
                            raise ValueError(f"{name} must be {expected!r}")
                    if row["estimator"] != estimator or row["label"] != config.LABEL[estimator]:
                        raise ValueError(f"estimator and label must match {estimator}")
                    if not row["source"].strip():
                        raise ValueError("source must be present")
                    if row["batch"] <= 0 or not math.isclose(row["kappa"], EPS / row["batch"], rel_tol=1e-8):
                        raise ValueError("kappa must equal eps / batch")
                imported_cut = (row.get("source") == "heatmap_v1" and row["batch"] in config.BATCHES
                                and row["lam_u"] in cut_lambdas)
                for name in PHASE_GRID_HALVES:
                    if not raw.get(name) and (imported_cut or not require_complete):
                        row[name] = math.nan
                    else:
                        value = float(raw[name])
                        if not math.isfinite(value):
                            raise ValueError(f"{name} must be finite")
                        row[name] = value
                rows.append(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
    validate_phase_grid_keys(path, ((r["batch"], r["lam_u"], r["replica"]) for r in rows),
                             require_complete=require_complete)
    return rows


class Archive:
    """Simulation results in one directory (see ``data/README.md`` for the formats)."""

    def __init__(self, directory: Path | str | None = None):
        self.dir = Path(directory) if directory is not None else config.ARCHIVE_DIR
        if not self.dir.is_dir():
            raise FileNotFoundError(f"no data directory {self.dir}")

    def __repr__(self) -> str:
        return f"Archive({str(self.dir)!r})"

    # -- helpers ------------------------------------------------------------
    @lru_cache(maxsize=None)
    def _json(self, name: str):
        path = self.dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; regenerate it with reproduce.py simulate")
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        if name.startswith("traces_BC_") and isinstance(data, dict):
            # Paper-era BE traces wrote NaN tokens in undefined normalized quantities.
            return {k: _validate_archive_value(v, f"{path}:{k}", allow_missing=k in _TRACE_MISSING)
                    for k, v in data.items()}
        return _validate_archive_value(data, str(path))

    def has(self, name: str) -> bool:
        """Whether the data directory contains the file ``name``."""
        return (self.dir / name).exists()

    # -- runs ---------------------------------------------------------------
    def cut(self, est: str, batch: int) -> dict:
        """25-point cut run of the 12 x 6 machine (archive prefix ``heatmap``)."""
        return self._json(f"heatmap_{config.to_key(est)}_B{batch}_nv{N_V}_nh{N_H}.json")

    def size_run(self, est: str, batch: int, nv: int, nh: int) -> dict:
        """Size-scan run; the 12 x 6 machine at B = 8 is the cut run."""
        name = f"sizes_{config.to_key(est)}_B{batch}_nv{nv}_nh{nh}.json"
        if not self.has(name) and (nv, nh) == (N_V, N_H):
            return self.cut(est, batch)
        return self._json(name)

    def kappa_run(self, est: str, batch: int, eps: float) -> dict:
        """Run at learning rate ``eps`` (eps = 0.02 is the cut run)."""
        if abs(eps - EPS) < 1e-12:
            return self.cut(est, batch)
        return self._json(f"kappatest_eps{eps}_{config.to_key(est)}_B{batch}_nv{N_V}_nh{N_H}.json")

    def trace(self, est: str, batch: int) -> dict:
        """Time traces of a cut run (Fig. 15 and Appendix E.2)."""
        return self._json(f"traces_{config.to_key(est)}_B{batch}_nv{N_V}_nh{N_H}.json")

    def constant_noise(self, est: str, batch: int, spike_only: bool = False,
                       nv: int = N_V) -> dict:
        """Constant-noise control (``spike_only``: transverse weights held at zero)."""
        tag = "constnoise_spike" if spike_only else "constnoise"
        return self._json(f"{tag}_{config.to_key(est)}_B{batch}_nv{nv}_nh{N_H}.json")

    def lyapunov(self) -> list[dict]:
        """BE growth rates of Fig. 7, one row per (B, lambda_u)."""
        return self._json(f"lyapunov_bc_nv{N_V}_nh{N_H}.json")

    def lyapunov_controls(self) -> dict:
        """Spike-only, aligned and isotropic controls of the BE growth rates (Sec. 6.1)."""
        return self._json(f"lyapunov_bc_controls_nv{N_V}_nh{N_H}.json")

    def lyapunov_max_pu(self) -> dict:
        """Largest final P_u of the growth-rate runs per B (caption of Fig. 7)."""
        return self._json(f"lyapunov_bc_maxPu_nv{N_V}_nh{N_H}.json")

    def spike_sector(self) -> dict:
        """Quartic Metropolis and cubic Langevin checks of the Hartree closure at lambda_c."""
        return self._json(f"cubic_langevin_lamc_nv{N_V}_nh{N_H}.json")

    # -- phase grid ---------------------------------------------------------
    def phase_grid_rows(self, est: str, *, require_complete: bool = True):
        """Read validated machine rows as a pandas DataFrame or a list of dictionaries.

        Set ``require_complete=False`` to inspect a partial grid without using it for paper figures.
        """
        estimator = config.to_key(est)
        path = self.dir / f"phase_grid_{estimator}_nv{N_V}_nh{N_H}.csv"
        rows = _read_phase_grid(path, estimator, require_complete)
        try:
            import pandas as pd
        except ImportError:
            return rows
        return pd.DataFrame(rows)

    def phase_grid(self, est: str, *, require_complete: bool = True):
        """Mean and standard error over the machines of every (B, lambda_u) point."""
        df = self.phase_grid_rows(est, require_complete=require_complete)
        if not isinstance(df, list):
            agg = df.groupby(["batch", "lam_u"]).agg(
                n=("ell", "size"), ell=("ell", "mean"), ell_sd=("ell", "std"), Pu=("Pu", "mean"),
                Pu_sd=("Pu", "std"), Pt=("Pt", "mean"), Pt_sd=("Pt", "std")).reset_index()
            for k in ("ell", "Pu", "Pt"):
                agg[k + "_se"] = agg.pop(k + "_sd").fillna(0.0) / np.sqrt(agg["n"])
            agg["kappa"] = EPS / agg["batch"]
            return agg
        groups = defaultdict(list)
        for row in df:
            groups[(row["batch"], row["lam_u"])].append(row)
        keys = sorted(groups)
        out = {k: [] for k in ("batch", "lam_u", "n", "ell", "ell_se", "Pu", "Pu_se", "Pt", "Pt_se", "kappa")}
        for b, lam in keys:
            g = groups[(b, lam)]
            n = len(g)
            out["batch"].append(b)
            out["lam_u"].append(lam)
            out["n"].append(n)
            out["kappa"].append(EPS / b)
            for k in ("ell", "Pu", "Pt"):
                vals = np.array([r[k] for r in g], dtype=float)
                out[k].append(float(np.mean(vals)))
                out[k + "_se"].append(float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0)
        return {k: np.array(v) for k, v in out.items()}

    # -- derived ------------------------------------------------------------
    def threshold_rates(self, est: str) -> list[dict]:
        """Damping rate N_h kappa Gamma_0 / (2 P_u) at lambda_u = lambda_c, Fig. 1(b).

        One row per cut minibatch size, from the spike power of the cut run at lambda_c.
        """
        gamma0 = LAMBDA_C + 1.0 if config.to_key(est) == "AS" else LAMBDA_C
        rows = []
        for b in sorted(config.BATCHES, reverse=True):
            d = self.cut(est, b)
            j = int(np.argmin(np.abs(np.array(d["lambdas"]) - LAMBDA_C)))
            kappa = EPS / b
            pu, se = d["Pu"][j], d["Pu_se"][j]
            rate = N_H * kappa * gamma0 / (2.0 * pu)
            rows.append({"B": b, "kappa": kappa, "P_u": pu, "P_u_se": se, "rate": rate,
                         "rate_se": rate * se / pu})
        return rows
