"""Shared plotting helpers and archive-only figure builders (Figs. 6, 10, 17, 18).

For the complete 19-figure suite of the paper (Figs. 1-19), see :mod:`cd1noise.paper_figures`
or call :func:`make_figures` (which delegates to :func:`cd1noise.paper_figures.make_all_figures`).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import config, theory
from .archive import Archive
from .config import BATCHES, CUT_BATCHES, EPS, LABEL, LAMBDA_C, N_H, NAME
from .plotting import COLORS, ECOL, EMARK, apply_style, panel_label, save

LAMC = LAMBDA_C
VMAX = 0.70                                # color scale of every phase diagram
XLIM = (-0.165, 0.465)                     # delta / lambda_c over the mode strengths
LAM_FINE = np.linspace(1.004, 1.758, 190)  # x range of the analytic curves along the cuts
KAPPA_TEX = {128: r"1.6\times10^{-4}", 32: r"6.25\times10^{-4}", 8: r"2.5\times10^{-3}",
             2: r"10^{-2}"}
# Smoothing of the phase diagrams (Appendix E.1)
SMOOTH_SD_LAM = 0.01                       # kernel s.d. in lambda_u: one grid step
SMOOTH_SD_LOG2K = 0.5                      # in log2 kappa: half an octave (one sqrt 2 step in B)
SMOOTH_CUT = 2.0                           # truncation at two standard deviations

TRACE_ADDITIVE = {"AS": (2, 8, 32), "FC": (2, 8, 32)}   # Fig. 15(a): additive at lambda_c
TRACE_BE = (1, 2, 8, 32)                                # Fig. 15(a,b): BE above lambda_s


def _dl(lam):
    """delta / lambda_c."""
    return (np.asarray(lam, dtype=float) - LAMC) / LAMC


def _ell_mean_curve(out: Path):
    """ell_mean on a fine grid, cached next to the figures (it depends on nothing simulated)."""
    return theory.deterministic_learnability_curve(cache=out / "cache" / "ell_mean_fine.json")


# ---------------------------------------------------------------------------
# Phase-diagram grid and smoothing helpers (Figs. 2, 5, 9(a))
# ---------------------------------------------------------------------------
def grid_arrays(agg, key: str = "ell"):
    """lambda_u (ascending), kappa (ascending) and the value on that grid (NaN where missing)."""
    lams = np.sort(np.unique(agg["lam_u"]))
    bs = np.sort(np.unique(agg["batch"]))[::-1]
    z = np.full((bs.size, lams.size), np.nan)
    ib = {b: j for j, b in enumerate(bs)}
    il = {l: i for i, l in enumerate(lams)}
    for b, l, v in zip(agg["batch"], agg["lam_u"], agg[key]):
        z[ib[b], il[l]] = v
    return lams, EPS / bs, z


def smooth_grid(lams, kaps, z, sd_lam=SMOOTH_SD_LAM, sd_log2k=SMOOTH_SD_LOG2K, cut=SMOOTH_CUT):
    """Gaussian kernel average over neighbouring grid points (Nadaraya-Watson).

    Weights exp(-(dlam/sd_lam)^2/2 - (dlog2k/sd_log2k)^2/2), truncated at ``cut`` standard
    deviations and renormalized over the points present (one-sided at the borders).
    """
    dl = (lams[None, :] - lams[:, None]) / sd_lam
    dk = (np.log2(kaps)[None, :] - np.log2(kaps)[:, None]) / sd_log2k
    wl = np.exp(-0.5 * dl ** 2) * (np.abs(dl) <= cut + 1e-9)
    wk = np.exp(-0.5 * dk ** 2) * (np.abs(dk) <= cut + 1e-9)
    have = np.isfinite(z)
    return (wk @ np.where(have, z, 0.0) @ wl.T) / (wk @ have.astype(float) @ wl.T)


def dense_raster(lams, kap, zs, nx: int = 700, ny: int = 500):
    """Bilinear interpolation of the smoothed grid in (delta/lambda_c, log kappa) on a dense
    raster, drawn cell by cell (this avoids the seams of Gouraud shading)."""
    from scipy.interpolate import RegularGridInterpolator
    dl, lk = _dl(lams), np.log(kap)
    xe = np.linspace(dl[0], dl[-1], nx + 1)
    ye = np.linspace(lk[0], lk[-1], ny + 1)
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    f = RegularGridInterpolator((lk, dl), zs, method="linear")
    yy, xx = np.meshgrid(yc, xc, indexing="ij")
    return xe, np.exp(ye), f(np.stack([yy.ravel(), xx.ravel()], axis=1)).reshape(ny, nx)


# ---------------------------------------------------------------------------
# Common pieces of the cut and stationarity panels
# ---------------------------------------------------------------------------
def _deterministic(ax, out: Path) -> None:
    lam_d, det = _ell_mean_curve(out)
    ax.plot(_dl(lam_d), det, color="black", ls="--", lw=0.9,
            label=r"deterministic $\ell_{\rm mean}$", zorder=1)


def _truncation_curve(ax, est: str, batch: int, lw: float = 1.2, label: str | None = None) -> None:
    kappa = EPS / batch
    ell = [theory.additive_state(l, kappa, est)["ell"] for l in LAM_FINE]
    ax.plot(_dl(LAM_FINE), ell, color=ECOL[est], lw=lw, zorder=2,
            label=label if label is not None else fr"{LABEL[est]} $\ell_{{\rm trunc}}$")


def _sim_points(ax, d: dict, est: str, filled: bool = False, dx: float = 0.0,
                label: str | None = None, ms: float = 3.0) -> None:
    ax.errorbar(_dl(d["lambdas"]) + dx, d["ell"], yerr=d["ell_se"], fmt=EMARK[est], ms=ms,
                color=ECOL[est], mfc=ECOL[est] if filled else "white", mew=0.9, capsize=1.2,
                elinewidth=0.6, label=label if label is not None else f"{LABEL[est]} simulation",
                zorder=3)


def _kappa_label(ax, batch: int, loc=(0.04, 0.95), prefix: str = "") -> None:
    ax.text(*loc, prefix + fr"$\kappa={KAPPA_TEX[batch]}$" + "\n" + fr"($B={batch}$)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.3)


def first_above(lams, lam0: float, k: int = 0) -> int:
    """Index of the (k+1)-th mode strength above ``lam0``."""
    return int(np.flatnonzero(np.asarray(lams) > lam0 + 1e-9)[k])


def stationarity_z_scores(arc: Archive) -> list[float]:
    """Second- minus first-half window mean of P_u in units of its s.e., all 27 traced runs."""
    z = []
    for est in config.ESTIMATORS:
        for b in BATCHES:
            d = arc.trace(est, b)
            z += [d["Pu_halfdiff"][k] / d["Pu_halfdiff_se"][k]
                  for k in range(len(d["lambdas"])) if d["Pu"][k] >= 1e-8]
    return z


# ---------------------------------------------------------------------------
# Figs. 6 and 10: finite-size scans (AS/NE and BE)
# ---------------------------------------------------------------------------
SCANS = [("A", [(12, nh, 8) for nh in (2, 3, 6, 12, 24, 48)], "nh"),
         ("B", [(nv, 6, 8) for nv in (6, 8, 12, 24, 48, 96)], "nv"),
         ("C", [(nv, nv // 2, 8) for nv in (6, 12, 24, 48, 96)], "nv"),
         ("D", [(nv, nv // 2, 2 * nv // 3) for nv in (6, 12, 24, 48, 96)], "nv")]
SCAN_TITLE = {"A": r"$N_v=12$, $B=8$", "B": r"$N_h=6$, $B=8$",
              "C": r"$\psi=1/2$, $\kappa=2.5\times10^{-3}$", "D": r"$\psi=1/2$, $\kappa N_v=0.03$"}
SCAN_LEGEND_ADDITIVE = {"A": "lower right", "B": "upper left", "C": "lower right", "D": "lower right"}


def _size_label(tag: str, key: str, nv: int, nh: int) -> str:
    if key == "nh":
        return fr"$N_h={nh}$"
    return fr"$N_v={nv}$" if tag == "B" else fr"${nv}\times{nh}$"


def _size_panel(ax, arc: Archive, est: str, tag: str, confs, key: str) -> float:
    """One size scan, one curve per machine, darker for larger machines; returns max ell."""
    cmap = plt.get_cmap("viridis")
    n = len(confs)
    ymax = 0.0
    for i, (nv, nh, b) in enumerate(confs):
        d = arc.size_run(est, b, nv, nh)
        col = cmap(0.80 - 0.80 * i / max(1, n - 1))
        ax.errorbar(_dl(d["lambdas"]), np.clip(d["ell"], 0, None), yerr=d["ell_se"], color=col,
                    marker="o", ms=2.2, lw=0.9, elinewidth=0.5, capsize=0, mfc=col, mew=0,
                    label=_size_label(tag, key, nv, nh))
        ymax = max(ymax, float(np.max(d["ell"])))
    ax.axvline(0.0, color=COLORS["grey"], lw=0.6, ls="--")
    ax.set_xlim(*XLIM)
    return ymax


def fig06_size_scans_as_ne(arc: Archive, out: Path) -> list[Path]:
    """Fig. 6: Four size scans (rows) for AS and NE (columns)."""
    apply_style()
    fig, axes = plt.subplots(len(SCANS), 2, figsize=(5.4, 8.0), sharex=True,
                             gridspec_kw={"wspace": 0.07, "hspace": 0.20})
    for r, (tag, confs, key) in enumerate(SCANS):
        ymax = max(_size_panel(axes[r, c], arc, est, tag, confs, key)
                   for c, est in enumerate(("AS", "FC")))
        top = max(0.75, ymax + 0.07)
        for c, est in enumerate(("AS", "FC")):
            ax = axes[r, c]
            ax.set_ylim(-0.02, top)
            if r == 0:
                ax.set_title(NAME[est])
            if c == 0:
                ax.set_ylabel(r"learnability $\ell$")
            else:
                ax.set_yticklabels([])
            if r == len(SCANS) - 1:
                ax.set_xlabel(r"$\delta/\lambda_c$")
            panel_label(ax, f"({'abcdefgh'[2 * r + c]})")
        axes[r, 1].legend(loc=SCAN_LEGEND_ADDITIVE[tag], fontsize=6.2, handlelength=1.2,
                          title=SCAN_TITLE[tag], title_fontsize=6.4, borderaxespad=0.3,
                          labelspacing=0.22, ncol=2, columnspacing=0.8)
    return save(fig, out, "size_scans_as_ne")


def fig10_size_scans_be(arc: Archive, out: Path) -> list[Path]:
    """Fig. 10: The four size scans for BE, as a 2 x 2 grid."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(6.0, 4.4), sharex=True,
                             gridspec_kw={"wspace": 0.07, "hspace": 0.17})
    axes = axes.ravel()
    tops = [_size_panel(axes[k], arc, "BC", tag, confs, key) for k, (tag, confs, key) in enumerate(SCANS)]
    top = max(0.75, max(tops) + 0.07)
    for k, (tag, _, _) in enumerate(SCANS):
        ax = axes[k]
        ax.set_ylim(-0.02, top)
        if k % 2:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r"learnability $\ell$")
        if k >= 2:
            ax.set_xlabel(r"$\delta/\lambda_c$")
        ax.legend(loc="upper left", fontsize=6.2, handlelength=1.2, title=SCAN_TITLE[tag],
                  title_fontsize=6.4, borderaxespad=0.3, labelspacing=0.22)
        panel_label(ax, f"({'abcd'[k]})")
    return save(fig, out, "size_scans_be")


# ---------------------------------------------------------------------------
# Fig. 17: kappa as the control parameter (Appendix E.3)
# ---------------------------------------------------------------------------
KAPPA_TESTS = {2.5e-3: ((0.01, 4), (0.02, 8), (0.04, 16)),
               1e-2: ((0.01, 1), (0.02, 2), (0.04, 4))}
KMARK = {0.01: dict(fmt="v", mfc="white"), 0.04: dict(fmt="D", ms=2.6, mfc="white")}


def fig17_kappa_test(arc: Archive, out: Path) -> list[Path]:
    """Fig. 17: ell at fixed kappa for three learning rates (rows: kappa = 2.5e-3, 1e-2; cols: AS, NE, BE)."""
    apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.5), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.07, "hspace": 0.17})
    for r, (kappa, tests) in enumerate(KAPPA_TESTS.items()):
        for c, est in enumerate(config.ESTIMATORS):
            ax = axes[r, c]
            for eps, b in tests:
                d = arc.kappa_run(est, b, eps)
                x = _dl(d["lambdas"])
                lab = fr"$\epsilon={eps:g}$, $B={b}$"
                if abs(eps - EPS) < 1e-12:
                    ax.plot(x, d["ell"], color=ECOL[est], lw=1.2, label=lab, zorder=1)
                    ax.fill_between(x, np.subtract(d["ell"], d["ell_se"]), np.add(d["ell"], d["ell_se"]),
                                    color=ECOL[est], alpha=0.18, lw=0, zorder=0)
                else:
                    style = dict(ms=3.0, mew=0.9, capsize=1.2, elinewidth=0.6) | KMARK[eps]
                    ax.errorbar(x, d["ell"], yerr=d["ell_se"], color=ECOL[est], label=lab, zorder=2,
                                **style)
            ax.axvline(0.0, color=COLORS["grey"], lw=0.6)
            ax.set_xlim(*XLIM)
            ax.set_ylim(-0.03, 0.78)
            kt = r"2.5\times10^{-3}" if r == 0 else r"10^{-2}"
            ax.text(0.04, 0.95, NAME[est] + "\n" + fr"$\kappa={kt}$", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.3)
            ax.legend(loc="lower right", frameon=False, handlelength=1.6, fontsize=6.4)
            if r == 1:
                ax.set_xlabel(r"$\delta/\lambda_c$")
            if c == 0:
                ax.set_ylabel(r"learnability $\ell$")
            panel_label(ax, f"({'abcdef'[3 * r + c]})")
    return save(fig, out, "kappa_test")


# ---------------------------------------------------------------------------
# Fig. 18: constant-noise controls (Appendix E.4)
# ---------------------------------------------------------------------------
CONSTANT_NOISE_BATCHES = (1, 2, 4, 8)


def fig18_constant_noise(arc: Archive, out: Path) -> list[Path]:
    """Fig. 18: (a,b) ell at kappa = 1e-2 (full, constant noise, ell_trunc, ell_mean);
    (c) static inverse-variance scale |delta_eff| at lambda_c: full, constant-noise and spike-only."""
    apply_style()
    fig = plt.figure(figsize=(7.0, 2.45))
    gs = fig.add_gridspec(1, 3, wspace=0.42, width_ratios=[1.0, 1.0, 0.95])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    b = 2
    for ax, est in zip(axes[:2], ("AS", "FC")):
        _deterministic(ax, out)
        _sim_points(ax, arc.cut(est, b), est, filled=True, label="full simulation")
        _sim_points(ax, arc.constant_noise(est, b), est, filled=False, dx=0.004,
                    label=r"constant noise $\Gamma^{WW}(0)$")
        _truncation_curve(ax, est, b, label=r"truncation $\ell_{\rm trunc}$")
        ax.axvline(0.0, color=COLORS["grey"], lw=0.6)
        ax.set_xlim(*XLIM)
        ax.set_ylim(-0.03, 0.78)
        ax.set_xlabel(r"$\delta/\lambda_c$")
        ax.text(0.04, 0.95, NAME[est] + "\n" + r"$\kappa=10^{-2}$ ($B=2$)", transform=ax.transAxes,
                ha="left", va="top", fontsize=7.3)
        ax.legend(loc="lower right", fontsize=6.0, handlelength=1.5, labelspacing=0.25)
    axes[0].set_ylabel(r"learnability $\ell$")
    ax = axes[2]
    stiffness = theory.couplings(LAMC)["Lambda_H"]
    kf = np.geomspace(2e-3, 3e-2, 60)
    for est in ("AS", "FC"):
        gamma0 = LAMC + 1 if est == "AS" else LAMC
        ks, vals, errs = [], {"full": [], "const": [], "spike": []}, {"full": [], "const": [], "spike": []}
        for bb in CONSTANT_NOISE_BATCHES:
            runs = {"full": arc.cut(est, bb), "const": arc.constant_noise(est, bb),
                    "spike": arc.constant_noise(est, bb, spike_only=True)}
            j = int(np.argmin(abs(np.array(runs["full"]["lambdas"]) - LAMC)))
            k = EPS / bb
            ks.append(k)
            for q, d in runs.items():
                rate = N_H * k * gamma0 / (2 * d["Pu"][j])
                vals[q].append(rate)
                errs[q].append(rate * d["Pu_se"][j] / d["Pu"][j])
        ks = np.array(ks)
        ax.plot(kf, np.sqrt(stiffness * kf * gamma0 / 2), color=ECOL[est], lw=1.1)
        ax.errorbar(ks / 1.06, vals["spike"], yerr=errs["spike"], fmt="x", ms=3.6, color=ECOL[est],
                    mew=1.0, capsize=1.2, elinewidth=0.6)
        ax.errorbar(ks, vals["full"], yerr=errs["full"], fmt=EMARK[est], ms=3.2, color=ECOL[est],
                    mfc=ECOL[est], mew=0.9, capsize=1.2, elinewidth=0.6)
        ax.errorbar(ks * 1.06, vals["const"], yerr=errs["const"], fmt=EMARK[est], ms=3.2,
                    color=ECOL[est], mfc="white", mew=0.9, capsize=1.2, elinewidth=0.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2e-3, 5e-3, 1e-2, 2e-2])
    ax.set_xticklabels(["0.002", "0.005", "0.01", "0.02"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks([0.1, 0.2, 0.3, 0.4], ["0.1", "0.2", "0.3", "0.4"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$\kappa=\epsilon/B$")
    ax.set_ylabel(r"static scale $|\delta_{\rm eff}|$ at $\lambda_c$")
    grey = COLORS["grey"]
    proxies = [Line2D([], [], color=ECOL["AS"], lw=1.1, label=r"AS $\sqrt{\Lambda_{\rm H}\kappa\Gamma_0/2}$"),
               Line2D([], [], color=ECOL["FC"], lw=1.1, label=r"NE $\sqrt{\Lambda_{\rm H}\kappa\Gamma_0/2}$"),
               Line2D([], [], color=grey, marker="o", ls="", ms=3.2, mfc=grey, label="full"),
               Line2D([], [], color=grey, marker="o", ls="", ms=3.2, mfc="white", label="constant noise"),
               Line2D([], [], color=grey, marker="x", ls="", ms=3.6, mew=1.0,
                      label=r"constant noise, $W_\perp=0$")]
    ax.set_ylim(0.09, 1.0)
    ax.legend(handles=proxies, loc="upper left", fontsize=5.6, handlelength=1.4, labelspacing=0.2,
              ncol=1, borderaxespad=0.3)
    for a, lab in zip(axes, "abc"):
        panel_label(a, f"({lab})")
    return save(fig, out, "constant_noise")


def make_figures(arc: Archive, out: Path, analyses_dir: Path | None = None, only=None) -> list[Path]:
    """Draw all nineteen paper figures (or the requested subset) into ``out``."""
    from .paper_figures import make_all_figures
    return make_all_figures(arc, analyses_dir or config.ANALYSES_DIR, out, only=only)
