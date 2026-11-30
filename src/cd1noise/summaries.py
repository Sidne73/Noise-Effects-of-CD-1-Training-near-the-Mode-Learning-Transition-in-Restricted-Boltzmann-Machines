"""The numbers quoted in the paper, recomputed from the simulation results and the theory.

:func:`paper_numbers` returns one row per quoted number: where it appears, the value as
written in the paper, the recomputed value and the recipe.  :func:`write_report` writes the
rows as ``numbers.md`` (human readable) and ``numbers.json`` together with the detailed
summaries of each part of the paper (``summary_*.json``).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import checks, config, theory
from .archive import Archive
from .config import BATCHES, EPS, LAMBDA_C, N_H, N_V
from .figures import (KAPPA_TESTS, first_above, grid_arrays, smooth_grid,
                      stationarity_z_scores)

LAMC = LAMBDA_C


# ---------------------------------------------------------------------------
# Detailed summaries, one per part of the paper
# ---------------------------------------------------------------------------
def phase_grid_summary(arc: Archive) -> dict:
    """Smoothing of the phase diagrams and stationarity of the machines with window halves
    (Appendices E.1 and E.2). Works with or without pandas installed."""
    from collections import defaultdict
    from scipy import stats
    out, z_all = {}, []
    for est in config.ESTIMATORS:
        agg = arc.phase_grid(est)
        lams, kap, z = grid_arrays(agg)
        zs = smooth_grid(lams, kap, z)
        bs = np.round(EPS / kap).astype(int)
        sm = {(int(b), float(l)): float(zs[j, i]) for j, b in enumerate(bs) for i, l in enumerate(lams)}
        batch_vals = np.asarray(agg["batch"], dtype=int)
        lam_vals = np.asarray(agg["lam_u"], dtype=float)
        ell_vals = np.asarray(agg["ell"], dtype=float)
        ell_se = np.asarray(agg["ell_se"], dtype=float)
        n_vals = np.asarray(agg["n"], dtype=int)
        ell_sm = np.array([sm[(b, l)] for b, l in zip(batch_vals, lam_vals)], dtype=float)
        change = np.abs(ell_sm - ell_vals)
        if est == "BC":
            # Below lambda_s the BE learnability vanishes (zero standard error): the smoothing
            # statistics are taken above the threshold, where it is learned.
            lam_s = np.array([theory.be_threshold(EPS / b) for b in batch_vals])
            sel = lam_vals > lam_s + 1e-9
            gap = (lam_vals > LAMC + 1e-9) & (lam_vals <= lam_s + 1e-9)
        else:
            sel = np.ones(len(ell_vals), dtype=bool)
        dev = change[sel] / ell_se[sel]
        s = {"points": int(len(ell_vals)), "lambdas": int(lams.size), "replicas_min": int(n_vals.min()),
             "replicas_max": int(n_vals.max()),
             "median_abs_change": float(np.median(change[sel])),
             "frac_change_within_2se": float(np.mean(dev <= 2))}
        if est == "BC":
            s["max_smoothed_ell_in_gap"] = float(ell_sm[gap].max())
            s["max_raw_ell_in_gap"] = float(ell_vals[gap].max())
        df = arc.phase_grid_rows(est)
        if isinstance(df, list):
            groups = defaultdict(list)
            for row in df:
                h0, h1 = row.get("Pu_half0", float("nan")), row.get("Pu_half1", float("nan"))
                if math.isfinite(h0) and math.isfinite(h1):
                    groups[(row["batch"], row["lam_u"])].append((row["Pu"], h1 - h0))
            for pts in groups.values():
                pu_arr = np.array([p[0] for p in pts], dtype=float)
                d_arr = np.array([p[1] for p in pts], dtype=float)
                if pu_arr.mean() < 1e-8 or len(d_arr) < 2:
                    continue
                se = d_arr.std(ddof=1) / np.sqrt(len(d_arr))
                if se > 0:
                    z_all.append(float(d_arr.mean() / se))
        else:
            df = df.dropna(subset=["Pu_half0", "Pu_half1"])
            df = df.assign(d=df["Pu_half1"] - df["Pu_half0"])
            for (b, l), g in df.groupby(["batch", "lam_u"]):
                if g["Pu"].mean() < 1e-8 or len(g) < 2:
                    continue
                se = g["d"].std(ddof=1) / np.sqrt(len(g))
                if se > 0:
                    z_all.append(float(g["d"].mean() / se))
        out[est] = s
    z = np.array(z_all)
    out["stationarity_new_points"] = {
        "n_points": int(z.size), "mean_z": float(z.mean()), "std_z": float(z.std(ddof=1)),
        "frac_abs_z_gt3": float(np.mean(np.abs(z) > 3)),
        "expected_t15_gt3": float(2 * stats.t.sf(3, 15))}
    return out


def additive_summary(arc: Archive) -> dict:
    """Numbers of Secs. 5.1-5.3: Hartree power at B = 32, the band, the AS/NE ratios."""
    from scipy.optimize import brentq
    out = {"hartree_over_sim_B32": {}, "band": {}}
    for est in ("AS", "FC"):
        d = arc.cut(est, 32)
        lam, pu = np.array(d["lambdas"]), np.array(d["Pu"])
        ratio = np.array([theory.hartree_spike_power(l, EPS / 32, est) for l in lam]) / pu
        out["hartree_over_sim_B32"][est] = {f"{l:.2f}": float(x) for l, x in zip(lam, ratio) if l <= 1.321}
        for b in BATCHES:
            lt, hw = theory.band(EPS / b, est)
            out["band"][f"{est}_B{b}"] = {"lam_T": lt, "half_width": hw}

        def lower_edge(lk, x0, est=est):
            lt, hw = theory.band(10 ** lk, est)
            return (lt - hw - LAMC) / LAMC - x0

        # left boundary of the phase diagrams: lambda_u = 1.02, delta/lambda_c = -0.15
        out["band"][f"{est}_kappa_lower_edge_at_left_boundary"] = 10 ** brentq(
            lower_edge, -5, -1, args=((1.02 - LAMC) / LAMC,))
    out["band"]["NE_over_AS_shift"] = {str(b): (theory.band(EPS / b, "FC")[0] - LAMC)
                                       / (theory.band(EPS / b, "AS")[0] - LAMC) for b in BATCHES}
    out["band"]["NE_over_AS_width_at_lamc"] = math.sqrt(LAMC / (LAMC + 1.0))
    return out


def threshold_rate_fit(arc: Archive, kappa_max: float = 5e-3) -> dict:
    """Power-law exponent of the damping rate at lambda_c over kappa <= ``kappa_max`` (Fig. 1(b))."""
    out = {}
    for est in ("AS", "FC"):
        rows = [r for r in arc.threshold_rates(est) if r["kappa"] <= kappa_max + 1e-12]
        slope = np.polyfit(np.log([r["kappa"] for r in rows]), np.log([r["rate"] for r in rows]), 1)[0]
        out[config.LABEL[est]] = float(slope)
    return out


def lyapunov_summary(arc: Archive) -> dict:
    """Deviations of the BE growth rates from Eq. (lyapunov) (Sec. 6.1) and of the controls."""
    rows = arc.lyapunov()
    out = {}
    for b in (1, 2, 4, 8, 16):
        sel = [r for r in rows if r["B"] == b]
        ls = theory.be_threshold(EPS / b)
        dev = [{"lam": r["lam"], "diff": r["gamma"] - theory.lyapunov_exponent(r["lam"], EPS / b),
                "z": (r["gamma"] - theory.lyapunov_exponent(r["lam"], EPS / b)) / r["gamma_se"],
                "below_lambda_s": r["lam"] <= ls} for r in sel]
        out[f"B{b}"] = dev
    ctrl = arc.lyapunov_controls()
    out["spike_control_max_abs_z"] = {}
    for b in (1, 2, 4):
        zs = [abs(q["gamma"] - theory.lyapunov_exponent(q["lam"], EPS / b)) / q["se"]
              for q in ctrl[f"spike_B{b}"]]
        out["spike_control_max_abs_z"][f"B{b}"] = float(max(zs))
    out["max_final_Pu"] = {k: v["max_final_Pu"] for k, v in arc.lyapunov_max_pu().items()}
    return out


def kappa_summary(arc: Archive) -> dict:
    """Agreement of the learnability at fixed kappa across learning rates (Appendix D.3)."""
    out = {}
    for kappa, tests in KAPPA_TESTS.items():
        ref_b = tests[1][1]
        for est in config.ESTIMATORS:
            ref = arc.cut(est, ref_b)
            lam, r, rse = np.array(ref["lambdas"]), np.array(ref["ell"]), np.array(ref["ell_se"])
            for eps, b in (tests[0], tests[2]):
                d = arc.kappa_run(est, b, eps)
                e, se = np.array(d["ell"]), np.array(d["ell_se"])
                s = np.hypot(se, rse)
                z = np.where(s > 0, (e - r) / np.where(s > 0, s, 1.0), 0.0)
                out[f"kappa{kappa:g}_{config.LABEL[est]}_eps{eps}"] = {
                    "frac_within_2se": float(np.mean(abs(z) <= 2)),
                    "onset_lam": float(lam[np.argmax(e > 0.01)]),
                    "onset_lam_ref": float(lam[np.argmax(r > 0.01)])}
    return out


def stationarity_summary(arc: Archive) -> dict:
    """Window-half test and autocorrelation times of the 27 traced runs (Appendix D.2)."""
    from scipy import stats
    z = np.array(stationarity_z_scores(arc))
    taus, learned = [], []
    for est in config.ESTIMATORS:
        for b in BATCHES:
            d = arc.trace(est, b)
            lam_s = theory.be_threshold(EPS / b) if est == "BC" else None
            for k, lam in enumerate(d["lambdas"]):
                if d["Pu"][k] < 1e-8:
                    continue
                taus.append(d["Pu_tau_int_t"][k])
                # "learned points": every AS/NE point, and BE points above lambda_s
                learned.append(est != "BC" or lam > lam_s + 1e-9)
    taus, learned = np.array(taus, dtype=float), np.array(learned)
    return {"n_points": int(z.size), "mean_z": float(z.mean()), "std_z": float(z.std(ddof=1)),
            "frac_abs_z_gt3": float(np.mean(abs(z) > 3)),
            "expected_t15_gt3": float(2 * stats.t.sf(3, 15)),
            "tau_median_t": float(np.nanmedian(taus)),
            "tau_max_learned_t": float(np.nanmax(taus[learned])),
            "tau_max_all_t": float(np.nanmax(taus))}


def constant_noise_summary(arc: Archive) -> dict:
    """P_u at lambda_c for the full, constant-noise and spike-only runs, and the Gibbs integrals."""
    out = {}
    for est in ("AS", "FC"):
        for b in (1, 2, 4, 8):
            full, cn = arc.cut(est, b), arc.constant_noise(est, b)
            sp = arc.constant_noise(est, b, spike_only=True)
            j = int(np.argmin(abs(np.array(full["lambdas"]) - LAMC)))
            k = EPS / b
            hart = theory.hartree_spike_power(LAMC, k, est)
            out[f"{config.LABEL[est]}_B{b}"] = {
                "full_over_hartree": full["Pu"][j] / hart, "const_over_hartree": cn["Pu"][j] / hart,
                "spike_only_over_hartree": sp["Pu"][j] / hart,
                "gibbs_quartic_over_hartree": theory.gibbs_spike_power(LAMC, k, est, True) / hart}
    return out


# ---------------------------------------------------------------------------
# The quoted numbers
# ---------------------------------------------------------------------------
def paper_numbers(arc: Archive, analyses_dir: Path | None = None) -> list[dict]:
    """One row per number quoted in the paper: section, paper value, recomputed value, recipe."""
    analyses_dir = Path(analyses_dir) if analyses_dir is not None else config.ANALYSES_DIR
    boot = json.loads((analyses_dir / "threshold_exponents_bootstrap.json").read_text(encoding="utf-8"))
    diag = json.loads((analyses_dir / "diagnostics.json").read_text(encoding="utf-8"))
    rows = []

    def add(where, quantity, paper, value, recipe):
        rows.append({"where": where, "quantity": quantity, "paper": paper,
                     "computed": value, "recipe": recipe})

    c_lc, c_122 = theory.couplings(LAMC), theory.couplings(1.22)
    stiffness_ratio = c_lc["Lambda_3"] / c_lc["Lambda_H"]
    add("App. E.1", "K at lambda_c (12 x 6)", "-0.45", f"{c_lc['K']:.2f}", "theory.couplings")
    add("App. E.1", "Lambda_3 / Lambda_H at lambda_c", "0.70",
        f"{stiffness_ratio:.2f}", "theory.couplings")
    add("Sec. 5.3, App. E.1, Fig. 13(b)", "sqrt(Lambda_3 / Lambda_H) at lambda_c", "0.834",
        f"{math.sqrt(stiffness_ratio):.3f}", "theory.couplings")
    add("App. E.1", "V_uu at lambda_u = 1.22", "4.385", f"{c_122['V_uu']:.3f}", "Eq. (v2)")
    add("App. E.1", "V_tu at lambda_u = 1.22", "1.797", f"{c_122['V_tu']:.3f}", "Eq. (be-eta)")
    br = checks.be_renorm_bracket(1.22, 0.015, 0.2)
    add("App. E.1", "bracket of Eq. (be-renorm), analytic vs finite differences", "4.630 vs 4.634",
        f"{-br['closed']:.3f} vs {-br['enumerated']:.3f}", "checks.be_renorm_bracket")
    g = theory.gibbs_spike_power(LAMC, EPS / 32, "AS") / theory.hartree_spike_power(LAMC, EPS / 32, "AS")
    add("Sec. 5.1, App. E.4", "exact quartic vs Hartree P_u at lambda_c", "+6.6%",
        f"+{100 * (g - 1):.1f}%", "theory.gibbs_spike_power")
    fit = threshold_rate_fit(arc)
    add("App. E.1", "log-log slope of static scale |delta_eff| (kappa <= 5e-3)", "0.513 (AS), 0.486 (NE)",
        f"{fit['AS']:.3f} (AS), {fit['NE']:.3f} (NE)", "fit of Fig. 1(b)")
    add("App. E.1", "narrowest crossover half-width (NE, kappa = 7.8e-5)", "0.020",
        f"{theory.band(EPS / 256, 'FC')[1]:.3f}", "theory.band")
    ly = lyapunov_summary(arc)
    add("App. E.1", "spike-only BE Lyapunov controls, B = 1, 2, 4", "within 2.3 s.e.",
        f"{max(ly['spike_control_max_abs_z'].values()):.1f} s.e.", "lyapunov controls")
    pg = phase_grid_summary(arc)
    add("App. E.1", "smoothing: values changed by less than 2 s.e. (AS, NE, BE above lambda_s)",
        "93%", ", ".join(f"{100 * pg[e]['frac_change_within_2se']:.1f}%" for e in config.ESTIMATORS),
        "phase grid")
    add("App. E.1", "smoothing: median change of ell (AS, NE, BE above lambda_s)", "below 0.004",
        ", ".join(f"{pg[e]['median_abs_change']:.4f}" for e in config.ESTIMATORS), "phase grid")
    add("App. E.1, Fig. 9(a)", "smoothed ell inside the BE noise-induced gap", "below 0.014",
        f"{pg['BC']['max_smoothed_ell_in_gap']:.4f}", "phase grid")
    st = stationarity_summary(arc)
    add("App. E.2", "traced runs: points, mean z, s.d. z, |z| > 3",
        "623, -0.09, 1.07, 1.0% (0.9% expected)",
        f"{st['n_points']}, {st['mean_z']:.2f}, {st['std_z']:.2f}, {100 * st['frac_abs_z_gt3']:.1f}% "
        f"({100 * st['expected_t15_gt3']:.1f}% expected)", "traces")
    sn = pg["stationarity_new_points"]
    add("App. E.2", "other phase-grid points: points, mean z, s.d. z, |z| > 3",
        "2611, -0.01, 1.10, 1.3%",
        f"{sn['n_points']}, {sn['mean_z']:.2f}, {sn['std_z']:.2f}, {100 * sn['frac_abs_z_gt3']:.1f}%",
        "phase grid")
    add("App. E.2", "integrated autocorrelation time of P_u: median, max over learned points",
        "1.6, below 13", f"{st['tau_median_t']:.1f}, {st['tau_max_learned_t']:.1f}", "traces")
    ks = kappa_summary(arc)
    fr = [v["frac_within_2se"] for v in ks.values()]
    onsets = {v["onset_lam"] for k, v in ks.items() if "BE" in k}
    add("App. E.3", "grid points agreeing within 2 s.e. at fixed kappa", "88-100%",
        f"{100 * min(fr):.0f}-{100 * max(fr):.0f}%", "kappa test")
    add("App. E.3", "first sampled learned BE point on Fig. 17 cuts", "1.23",
        ", ".join(f"{x:.2f}" for x in sorted(onsets)), "kappa test")

    b_as, b_ne = boot["AS_le_5e-3"], boot["NE_le_5e-3"]
    add("App. E.1", "replica-bootstrapped Fig. 1(b) slopes (AS, NE)",
        "0.513 +/- 0.007, 0.486 +/- 0.010",
        f"{b_as['slope']:.3f} +/- {b_as['slope_se']:.3f}, "
        f"{b_ne['slope']:.3f} +/- {b_ne['slope_se']:.3f}",
        "threshold_exponents_bootstrap.json")

    jac = {r["lam"]: r["jac_max_real_eig"] for r in diag["check_1"]["symmetric_branch_stability"]}
    add("Sec. 3.3, App. E.1", "symmetric-branch 72x72 Jacobian max Re at 1.25, 1.40, 1.70",
        "-0.0059, -0.020, -0.037",
        f"{jac[1.25]:.4f}, {jac[1.40]:.3f}, {jac[1.70]:.3f}", "diagnostics.json")
    d1d = diag["check_3"]["nv12_thresholds"]
    max_disc = max(abs(r["lambda_s_disc1d"] - r["lambda_s_diff"]) for r in d1d)
    add("Sec. 6.1, App. E.1", "max |lambda_s^disc - lambda_s| across B = 1..256",
        "<= 2.64e-04", f"{max_disc:.2e}", "diagnostics.json")
    c5 = diag["check_5"]
    ev = c5["ell_vs_ell_eq"]
    add("Sec. 5.3.1, App. E.1", "median / max |ell - ell_eq| (AS, NE, BE)",
        "0.0059/0.054, 0.0056/0.037, 0.0049/0.030",
        ", ".join(f"{ev[k]['median_abs_diff']:.4f}/{ev[k]['top5'][0]['abs_diff']:.3f}" for k in ("AS", "NE", "BE")),
        "diagnostics.json")
    kl = c5["kl_ranking"]
    add("Sec. 6.3, App. E.1", "BE lowest mean D_KL for lam >= lam_s^full + 0.05",
        "772/777 (>99%)",
        f"{kl['be_lowest_ge_full_plus_0p05']}/{kl['n_ge_full_plus_0p05']}", "diagnostics.json")
    add("Sec. 6.3, App. E.1", "near-onset KL reversals above lam_s^full (total / >2 s.e.)",
        "52 / 41",
        f"{kl['n_reversals_above_full']} / {len(kl['reversals_sig_gt_2sigma'])}", "diagnostics.json")
    return rows


def write_report(arc: Archive, out: Path, analyses_dir: Path | None = None) -> Path:
    """Write numbers.md, numbers.json and the detailed summaries into ``out``."""
    analyses_dir = Path(analyses_dir) if analyses_dir is not None else config.ANALYSES_DIR
    rows = paper_numbers(arc, analyses_dir=analyses_dir)
    detail = {"phase_grid": phase_grid_summary(arc), "additive": additive_summary(arc),
              "lyapunov": lyapunov_summary(arc), "kappa_test": kappa_summary(arc),
              "stationarity": stationarity_summary(arc), "constant_noise": constant_noise_summary(arc),
              "threshold_rate_fit": threshold_rate_fit(arc)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for name, d in detail.items():
        (out / f"summary_{name}.json").write_text(json.dumps(d, indent=1, default=float))
    lines = ["# Numbers quoted in the paper, recomputed", "",
             f"Core data directory is `{arc.dir}`.", "",
             f"Analyses directory is `{analyses_dir}`.", "",
             "| where | quantity | paper | recomputed | from |", "|---|---|---|---|---|"]
    columns = ("where", "quantity", "paper", "computed", "recipe")
    for row in rows:
        fields = [str(row[column]).replace("|", "\\|") for column in columns]
        lines.append("| " + " | ".join(fields) + " |")
    path = out / "numbers.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
