"""Publication figure builders for all nineteen figures of the paper (Figs. 1-19).

Use :func:`make_all_figures` (or ``python reproduce.py figures``) to draw all nineteen
figures in exact manuscript order without clobbering.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.special import gamma as euler_gamma

from . import figures, theory
from .archive import Archive, validate_phase_grid_keys
from .config import CUT_BATCHES, EPS, LABEL, LAMBDA_C, N_H, NAME
from .plotting import COLORS, ECOL, EMARK, THEORY_COL, apply_style, panel_label, save

LAMC = LAMBDA_C
VMAX = figures.VMAX
XLIM = figures.XLIM
LAM_FINE = figures.LAM_FINE


def _dl(lam):
    return figures._dl(lam)


def _load_analysis_json(analyses_dir: Path, name: str) -> dict:
    path = analyses_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run run_cpu_analyses.py or run_equilibrium_and_controls.py first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _halo(lw: float = 2.2, alpha: float = 0.85) -> list:
    return [pe.withStroke(linewidth=lw, foreground="white", alpha=alpha)]


# ---------------------------------------------------------------------------
# Fig. 1: spike power at B = 32 and static inverse-variance scale at lambda_c
# ---------------------------------------------------------------------------
def fig01_threshold_floor(arc: Archive, out: Path) -> list[Path]:
    apply_style()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw={"wspace": 0.34})
    kappa = EPS / 32
    for est in ("AS", "FC"):
        d = arc.cut(est, 32)
        lam, pu, se = np.array(d["lambdas"]), np.array(d["Pu"]), np.array(d["Pu_se"])
        sel = lam <= 1.32
        a1.errorbar(_dl(lam[sel]), pu[sel], yerr=se[sel], fmt=EMARK[est], ms=3.4, color=ECOL[est],
                    mfc="white", mew=0.95, capsize=1.2, elinewidth=0.65,
                    label=LABEL[est], zorder=3)
        lin = np.linspace(1.02, 1.195, 80)
        a1.plot(_dl(lin), theory.linear_spike_floor(lin, kappa, est), color=ECOL[est], ls=":",
                lw=1.55)
        lh = np.linspace(1.02, 1.32, 121)
        a1.plot(_dl(lh), [theory.hartree_spike_power(l, kappa, est) for l in lh], color=ECOL[est],
                lw=1.35)
    a1.axvline(0.0, color=COLORS["grey"], lw=0.65)
    a1.set_ylim(0, 0.16)
    a1.set_xlabel(r"$\delta/\lambda_c$")
    a1.set_ylabel(r"spike power $P_u$")
    h1 = [
        Line2D([], [], color=ECOL["AS"], marker=EMARK["AS"], mfc="white", ms=3.8, mew=0.95, lw=0, label="AS"),
        Line2D([], [], color=ECOL["FC"], marker=EMARK["FC"], mfc="white", ms=3.8, mew=0.95, lw=0, label="NE"),
        Line2D([], [], color=COLORS["grey"], ls=":", lw=1.55, label=r"$P_u^{\rm lin}$"),
        Line2D([], [], color=COLORS["grey"], ls="-", lw=1.35, label=r"$P_u^{\rm H}$"),
    ]
    a1.legend(handles=h1, loc="upper left", fontsize=7.5, handlelength=1.8, title=r"$B=32$", title_fontsize=7.8)

    kf = np.geomspace(5e-5, 3e-2, 100)
    stiffness = theory.couplings(LAMC)["Lambda_H"]
    for est in ("AS", "FC"):
        rows = arc.threshold_rates(est)
        a2.errorbar([r["kappa"] for r in rows], [r["rate"] for r in rows],
                    yerr=[r["rate_se"] for r in rows], fmt=EMARK[est], ms=3.5, color=ECOL[est],
                    mfc="white", mew=0.95, capsize=1.2, elinewidth=0.65,
                    label=LABEL[est], zorder=3)
        gamma0 = LAMC + 1 if est == "AS" else LAMC
        a2.plot(kf, np.sqrt(stiffness * kf * gamma0 / 2), color=ECOL[est], lw=1.35)
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_yticks([0.02, 0.04, 0.06, 0.1, 0.2, 0.4])
    a2.set_yticklabels(["0.02", "0.04", "0.06", "0.1", "0.2", "0.4"])
    a2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_xlabel(r"$\kappa=\epsilon/B$")
    a2.set_ylabel(r"static scale $|\delta_{\rm eff}|$ at $\lambda_c$")
    h2 = [
        Line2D([], [], color=ECOL["AS"], marker=EMARK["AS"], mfc="white", ms=3.8, mew=0.95, lw=0, label="AS"),
        Line2D([], [], color=ECOL["FC"], marker=EMARK["FC"], mfc="white", ms=3.8, mew=0.95, lw=0, label="NE"),
        Line2D([], [], color=COLORS["grey"], ls="-", lw=1.35, label=r"$\sqrt{\Lambda_{\rm H}\kappa\Gamma_0/2}$"),
    ]
    a2.legend(handles=h2, loc="upper left", fontsize=7.5, handlelength=1.8)
    panel_label(a1, "(a)")
    panel_label(a2, "(b)")
    return save(fig, out, "threshold_floor")


# ---------------------------------------------------------------------------
# Fig. 2: AS/NE phase diagrams and zoomed delta ~ 0 empirical crossover panels
# ---------------------------------------------------------------------------
def fig02_heatmaps_as_ne(arc: Archive, analyses_dir: Path, out: Path) -> list[Path]:
    apply_style()
    emp = _load_analysis_json(analyses_dir, "empirical_crossover.json")
    fig = plt.figure(figsize=(6.8, 5.25))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.045], height_ratios=[1.0, 1.0],
                          wspace=0.10, hspace=0.20)
    a_top = [fig.add_subplot(gs[0, 0])]
    a_top.append(fig.add_subplot(gs[0, 1], sharey=a_top[0]))
    a_bot = [fig.add_subplot(gs[1, 0])]
    a_bot.append(fig.add_subplot(gs[1, 1], sharey=a_bot[0]))
    cax = fig.add_subplot(gs[:, 2])

    zoom_x = (-0.12, 0.16)
    zoom_y_hi = 6.5e-3
    mesh = None

    for idx, est in enumerate(("AS", "FC")):
        lams, kap, z = figures.grid_arrays(arc.phase_grid(est))
        zs = np.clip(figures.smooth_grid(lams, kap, z), 0.0, None)
        xe, ye, zd = figures.dense_raster(lams, kap, zs)

        k_lo = np.geomspace(kap.min() * 0.9, 1.0e-3, 120)
        k_hi = np.geomspace(1.0e-3, kap.max() * 1.1, 100)

        # Top row: uncluttered full phase diagram with lambda_c and band edges
        ax = a_top[idx]
        mesh = ax.pcolormesh(xe, ye, zd, cmap="Blues", vmin=0.0, vmax=VMAX, shading="flat",
                             rasterized=True)
        ax.axvline(0.0, color="black", lw=0.95, ls="--", zorder=3)
        for b in CUT_BATCHES:
            ax.plot([_dl(lams[-1]) - 0.026, _dl(lams[-1])], [EPS / b, EPS / b],
                    color="white", lw=1.7, solid_capstyle="butt",
                    path_effects=[pe.withStroke(linewidth=2.8, foreground="black")], zorder=6)
        for ks, ls_edge, alp in ((k_lo, "-.", 1.0), (k_hi, "-.", 0.82)):
            lt, hw = np.array([theory.band(k, est) for k in ks]).T
            ax.plot(_dl(lt + hw), ks, color=THEORY_COL, lw=1.45, ls=ls_edge, alpha=alp,
                    path_effects=_halo(2.4, 0.75), zorder=4)
            ax.plot(_dl(lt - hw), ks, color=THEORY_COL, lw=1.45, ls=ls_edge, alpha=alp,
                    path_effects=_halo(2.4, 0.75), zorder=4)
        # Zoom box indicating panels (c, d)
        ax.add_patch(Rectangle((zoom_x[0], kap.min()), zoom_x[1] - zoom_x[0], zoom_y_hi - kap.min(),
                               fill=False, ec="black", lw=0.85, ls=":", zorder=5))
        ax.set_yscale("log")
        ax.set_xlim(_dl(lams[0]), _dl(lams[-1]))
        ax.set_ylim(kap.min(), kap.max())
        ax.text(0.97, 0.05, LABEL[est], transform=ax.transAxes, ha="right", va="bottom",
                fontweight="bold", color="black", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.88))

        # Bottom row: zoomed crossover strip near delta = 0
        bx = a_bot[idx]
        bx.pcolormesh(xe, ye, zd, cmap="Blues", vmin=0.0, vmax=VMAX, shading="flat",
                      alpha=0.55, rasterized=True)
        bx.axvline(0.0, color="black", lw=0.95, ls="--", zorder=3)
        bx.axhline(1.0e-3, color="0.4", lw=0.75, ls=":", zorder=2)

        k_hi_z = np.geomspace(1.0e-3, zoom_y_hi * 1.05, 80)
        for ks, ls_c, alp in ((k_lo, "-", 1.0), (k_hi_z, ":", 0.95)):
            lt, hw = np.array([theory.band(k, est) for k in ks]).T
            bx.plot(_dl(lt), ks, color=THEORY_COL, lw=1.65, ls=ls_c, alpha=alp,
                    path_effects=_halo(2.6, 0.9), zorder=4)
            bx.plot(_dl(lt + hw), ks, color=THEORY_COL, lw=1.45, ls="-.", alpha=alp,
                    path_effects=_halo(2.4, 0.85), zorder=4)
            bx.plot(_dl(lt - hw), ks, color=THEORY_COL, lw=1.45, ls="-.", alpha=alp,
                    path_effects=_halo(2.4, 0.85), zorder=4)

        rows = [r for r in emp["estimators"][LABEL[est]] if r["lam_emp_se"] < 0.035]
        ek = np.array([r["kappa"] for r in rows])
        ec = np.array([r["lam_emp"] for r in rows])
        ec_se = np.array([r["lam_emp_se"] for r in rows])
        ew = np.array([r["hw_emp"] for r in rows])
        bx.errorbar(_dl(ec), ek, xerr=ec_se / LAMC, fmt="o", ms=3.8, color=COLORS["black"],
                    mfc="white", mew=0.95, elinewidth=0.75, capsize=0, zorder=6)
        bx.plot(_dl(ec - ew), ek, color=COLORS["black"], lw=1.2, ls="-", alpha=0.92, zorder=5)
        bx.plot(_dl(ec + ew), ek, color=COLORS["black"], lw=1.2, ls="-", alpha=0.92, zorder=5)

        bx.set_yscale("log")
        bx.set_xlim(*zoom_x)
        bx.set_ylim(kap.min(), zoom_y_hi)
        bx.set_xlabel(r"$\delta/\lambda_c$")
        bx.text(0.97, 0.05, LABEL[est], transform=bx.transAxes, ha="right", va="bottom",
                fontweight="bold", color="black", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.88))
        # Direct visual indicator of the raw signal grid spacing Delta lambda_u = 0.01
        if idx == 0:
            dx_grid = 0.01 / LAMC
            x_bar = zoom_x[0] + 0.014
            y_bar = 1.25e-4
            bx.plot([x_bar, x_bar + dx_grid], [y_bar, y_bar], color="black", lw=1.35, zorder=7)
            bx.plot([x_bar, x_bar], [y_bar * 0.88, y_bar * 1.14], color="black", lw=0.95, zorder=7)
            bx.plot([x_bar + dx_grid, x_bar + dx_grid], [y_bar * 0.88, y_bar * 1.14], color="black", lw=0.95, zorder=7)
            bx.text(x_bar + dx_grid + 0.005, y_bar, r"$\Delta\lambda_u=0.01$", va="center", ha="left",
                    fontsize=6.8, color="black",
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.82), zorder=7)

    a_top[0].set_ylabel(r"$\kappa=\epsilon/B$")
    a_bot[0].set_ylabel(r"$\kappa=\epsilon/B$")
    a_top[1].tick_params(labelleft=False)
    a_bot[1].tick_params(labelleft=False)

    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label(r"learnability $\ell$")
    for ax, lab in zip(a_top + a_bot, "abcd"):
        panel_label(ax, f"({lab})")

    handles = [
        Line2D([], [], color="black", lw=0.95, ls="--", label=r"$\lambda_c$"),
        Line2D([], [], color=THEORY_COL, lw=1.65, ls="-", label=r"$\lambda_T$"),
        Line2D([], [], color=THEORY_COL, lw=1.45, ls="-.", label=r"$\lambda_T\pm\sqrt{\Lambda_{\rm H}T_u}$"),
        Line2D([], [], color=COLORS["black"], marker="o", mfc="white", ms=4.0, lw=0, mew=0.95,
               label=r"$\lambda_{\rm emp}$"),
        Line2D([], [], color=COLORS["black"], lw=1.2, ls="-", label=r"$\lambda_{\rm emp}\pm w_{\rm emp}$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.48, 0.955), handlelength=1.8, columnspacing=1.2, fontsize=8.2)
    return save(fig, out, "learnability_heatmaps_as_ne")


# ---------------------------------------------------------------------------
# Fig. 3 : AS/NE cuts with symbol-only legend and visible dotted tails
# ---------------------------------------------------------------------------
def fig03_curves_as_ne(arc: Archive, out: Path) -> list[Path]:
    apply_style()
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.45), sharey=True, gridspec_kw={"wspace": 0.07})
    for ax, b in zip(axes, CUT_BATCHES):
        kappa = EPS / b
        lam_d, det = figures._ell_mean_curve(out)
        ax.plot(_dl(lam_d), det, color="black", ls="--", lw=1.0, label=r"$\ell_{\rm mean}$", zorder=1)
        for est in ("AS", "FC"):
            figures._sim_points(ax, arc.cut(est, b), est, label=LABEL[est])
            ell = np.array([theory.additive_state(l, kappa, est)["ell"] for l in LAM_FINE])
            lt, hw = theory.band(kappa, est)
            if kappa <= 1.1e-3:
                valid = LAM_FINE <= lt + hw
                ax.plot(_dl(LAM_FINE[valid]), ell[valid], color=ECOL[est], lw=1.35, zorder=2,
                        label=fr"{LABEL[est]} $\ell_{{\rm trunc}}$")
                idx = int(np.count_nonzero(valid))
                if idx < len(LAM_FINE):
                    s0 = max(0, idx - 1)
                    ax.plot(_dl(LAM_FINE[s0:]), ell[s0:], color=ECOL[est], lw=1.35, ls=":",
                            alpha=0.85, zorder=1)
            else:
                ax.plot(_dl(LAM_FINE), ell, color=ECOL[est], lw=1.35, ls=":", alpha=0.85, zorder=2,
                        label=fr"{LABEL[est]} $\ell_{{\rm trunc}}$")
        ax.axvline(0.0, color=COLORS["grey"], lw=0.65)
        ax.set_xlabel(r"$\delta/\lambda_c$")
        ax.set_xlim(*XLIM)
        ax.set_ylim(-0.03, 0.72)
        figures._kappa_label(ax, b)
    axes[0].set_ylabel(r"learnability $\ell$")
    handles, labels = axes[0].get_legend_handles_labels()
    want = ["AS", r"AS $\ell_{\rm trunc}$", "NE", r"NE $\ell_{\rm trunc}$", r"$\ell_{\rm mean}$"]
    hl = dict(zip(labels, handles))
    fig.legend([hl[w] for w in want], want, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.07), handlelength=1.8, columnspacing=1.4, fontsize=8.0)
    for ax, lab in zip(axes, "abcd"):
        panel_label(ax, f"({lab})")
    return save(fig, out, "learnability_curves_as_ne")


# ---------------------------------------------------------------------------
# Fig. 5 : BE Lyapunov exponent with symbol-only legends and thicker dotted curves
# ---------------------------------------------------------------------------
def fig07_bc_lyapunov(arc: Archive, analyses_dir: Path, out: Path) -> list[Path]:
    apply_style()
    rows = arc.lyapunov()
    full_data = _load_analysis_json(analyses_dir, "be_full_lyapunov_nv12.json")
    bs = sorted({r["B"] for r in rows})
    cmap = plt.get_cmap("Blues")
    shades = {b: cmap(0.95 - 0.55 * i / max(1, len(bs) - 1)) for i, b in enumerate(bs)}
    marks = {1: "v", 2: "o", 4: "s", 8: "D", 16: "^"}

    fig, ax = plt.subplots(figsize=(4.3, 3.05))
    dfine = np.linspace(-0.08, 0.13, 100)
    ax.plot(dfine / LAMC, dfine, color="black", ls="--", lw=0.95, label=r"$\gamma=\delta$")
    for b in bs:
        sel = [r for r in rows if r["B"] == b]
        kappa = EPS / b
        pred = [theory.lyapunov_exponent(LAMC + d, kappa) for d in dfine]
        ax.plot(dfine / LAMC, pred, color=shades[b], lw=1.2, alpha=0.9 if b >= 4 else 0.72)
        if b in (1, 2) and str(b) in full_data["fig5_curves"]:
            fc = full_data["fig5_curves"][str(b)]
            fl = np.array(fc["lambdas"])
            fg = np.array(fc["gamma"])
            ax.plot(_dl(fl), fg, color=shades[b], lw=1.7, ls=":", zorder=3)
        ax.errorbar(np.array([r["delta"] for r in sel]) / LAMC, [r["gamma"] for r in sel],
                    yerr=[r["gamma_se"] for r in sel], fmt=marks.get(b, "o"), ms=3.7,
                    color=shades[b], mfc="white", mew=0.95, capsize=1.4, elinewidth=0.7,
                    label=fr"$B={b}$", zorder=4)
    ax.axhline(0.0, color=COLORS["grey"], lw=0.65)
    ax.set_xlabel(r"$\delta/\lambda_c$")
    ax.set_ylabel(r"growth rate $\gamma$")
    ax.set_xlim(-0.07, 0.11)
    ax.set_ylim(-0.115, 0.125)
    h1, l1 = ax.get_legend_handles_labels()
    leg1 = ax.legend(h1, l1, loc="upper left", ncol=1, handlelength=1.5, fontsize=7.6)
    ax.add_artist(leg1)
    style_handles = [
        Line2D([], [], color=COLORS["grey"], lw=1.3, ls="-", label=r"$\gamma$"),
        Line2D([], [], color=COLORS["grey"], lw=1.7, ls=":", label=r"$\gamma_{\rm full}$ ($B=1,2$)"),
    ]
    ax.legend(handles=style_handles, loc="lower right", frameon=True, framealpha=0.92,
              edgecolor="none", handlelength=1.9, fontsize=7.6)
    return save(fig, out, "bc_lyapunov")


# ---------------------------------------------------------------------------
# Fig. 9: BE phase diagram with lambda_s, lambda_s^full, wedge inset, and four cuts
# ---------------------------------------------------------------------------
def fig09_learnability_be(arc: Archive, analyses_dir: Path, out: Path) -> list[Path]:
    apply_style()
    full_data = _load_analysis_json(analyses_dir, "be_full_lyapunov_nv12.json")
    th_rows = sorted(full_data["thresholds"], key=lambda r: r["kappa"])
    k_th = np.array([r["kappa"] for r in th_rows])
    lam_full = np.array([r["lambda_s_full"] for r in th_rows])
    lam_full_se = np.array([r["lambda_s_full_se"] for r in th_rows])

    fig = plt.figure(figsize=(7.2, 3.55))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.55], wspace=0.28)
    a0 = fig.add_subplot(outer[0, 0])

    lams, kap, z = figures.grid_arrays(arc.phase_grid("BC"))
    zs = np.clip(figures.smooth_grid(lams, kap, z), 0.0, None)
    xe, ye, zd = figures.dense_raster(lams, kap, zs)
    mesh = a0.pcolormesh(xe, ye, zd, cmap="Blues", vmin=0.0, vmax=VMAX, shading="flat", rasterized=True)
    a0.axvline(0.0, color="black", lw=0.9, ls="--")

    k_all = np.geomspace(kap.min() * 0.9, kap.max() * 1.1, 180)
    a0.plot(_dl([theory.be_threshold(k) for k in k_all]), k_all, color=THEORY_COL, lw=1.6, ls="-",
            path_effects=_halo(2.4, 0.8), zorder=3)
    a0.plot(_dl(lam_full), k_th, color=COLORS["black"], lw=1.35, ls="-", zorder=4)

    a0.set_yscale("log")
    a0.set_xlim(_dl(lams[0]), _dl(lams[-1]))
    a0.set_ylim(kap.min(), kap.max())
    a0.set_xlabel(r"$\delta/\lambda_c$")
    a0.set_ylabel(r"$\kappa=\epsilon/B$")
    a0.text(0.97, 0.05, "BE", transform=a0.transAxes, ha="right", va="bottom",
            fontweight="bold", color="black",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88))
    cb = fig.colorbar(mesh, ax=a0, fraction=0.06, pad=0.03, location="top")
    cb.set_label(r"learnability $\ell$", labelpad=2)
    cb.ax.tick_params(labelsize=7.0, pad=1)
    cb.ax.axvline(0.014, color="black", lw=0.9, ls="-")
    cb.ax.annotate(
        "0.014",
        xy=(0.014, 1.0), xycoords=("data", "axes fraction"),
        xytext=(0.105, 1.25), textcoords=("data", "axes fraction"),
        fontsize=5.8, color="black", ha="center", va="bottom",
        arrowprops=dict(arrowstyle="-", color="black", lw=0.55, shrinkA=0, shrinkB=0),
        annotation_clip=False,
    )
    a0.legend(handles=[
        Line2D([], [], color="black", lw=0.9, ls="--", label=r"$\lambda_c$"),
        Line2D([], [], color=THEORY_COL, lw=1.6, ls="-", label=r"$\lambda_s$"),
        Line2D([], [], color=COLORS["black"], lw=1.35, ls="-", label=r"$\lambda_s^{\rm full}$"),
    ], loc="lower left", fontsize=7.6, handlelength=1.45, frameon=True, framealpha=0.92,
       edgecolor="none", facecolor="white", borderpad=0.3, borderaxespad=0.35)
    panel_label(a0, "(a)")

    axins = inset_axes(a0, width="46%", height="42%", loc="center right",
                       bbox_to_anchor=(0.0, 0.06, 0.97, 0.94), bbox_transform=a0.transAxes)
    axins.pcolormesh(xe, ye, zd, cmap="Blues", vmin=0.0, vmax=VMAX, shading="flat", rasterized=True)
    gl, gk = np.meshgrid(_dl(lams), kap)
    axins.scatter(gl.ravel(), gk.ravel(), s=3.2, color="black", alpha=0.35, linewidths=0, zorder=2)
    axins.axvline(0.0, color="black", lw=0.75, ls="--", zorder=3)
    axins.plot(_dl([theory.be_threshold(k) for k in k_all]), k_all, color=THEORY_COL, lw=1.3, ls="-", zorder=4)
    axins.errorbar(_dl(lam_full), k_th, xerr=lam_full_se / LAMC, fmt="-o", ms=2.2,
                   color=COLORS["black"], mfc="white", mew=0.65, lw=1.2, elinewidth=0.65, zorder=5)
    axins.set_yscale("log")
    axins.set_xlim(-0.012, 0.058)
    axins.set_ylim(1.6e-3, 2.3e-2)
    axins.set_yticks([2e-3, 5e-3, 1e-2, 2e-2])
    axins.set_yticklabels(["0.002", "0.005", "0.01", "0.02"])
    axins.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axins.tick_params(labelsize=5.8, length=2.0, pad=1.5)
    axins.set_xticks([0.0, 0.02, 0.04])
    axins.set_xticklabels(["0", "0.02", "0.04"])
    for spine in axins.spines.values():
        spine.set_linewidth(0.75)
        spine.set_edgecolor("black")

    lam_full_map = {r["B"]: r["lambda_s_full"] for r in th_rows}
    inner = outer[0, 1].subgridspec(2, 2, wspace=0.08, hspace=0.11)
    axes = [fig.add_subplot(inner[i, j]) for i in range(2) for j in range(2)]
    for k, (ax, b) in enumerate(zip(axes, CUT_BATCHES)):
        kappa = EPS / b
        lam_d, det = figures._ell_mean_curve(out)
        ax.plot(_dl(lam_d), det, color="black", ls="--", lw=1.0, label=r"$\ell_{\rm mean}$", zorder=1)
        figures._sim_points(ax, arc.cut("BC", b), "BC", ms=2.9, label="BE")
        ell_be = np.array([theory.be_state(l, kappa)["ell"] for l in LAM_FINE])
        ls_1d = theory.be_threshold(kappa)
        peak_idx = int(np.argmax(ell_be))
        valid_cut = min(float(LAM_FINE[peak_idx]), ls_1d + 0.18)
        valid = LAM_FINE <= valid_cut
        ax.plot(_dl(LAM_FINE[valid]), ell_be[valid], color=ECOL["BC"], lw=1.35, zorder=2,
                label=r"$\ell_{\rm trunc}^{\rm BE}$")
        idx = int(np.count_nonzero(valid))
        if idx < len(LAM_FINE):
            s0 = max(0, idx - 1)
            ax.plot(_dl(LAM_FINE[s0:]), ell_be[s0:], color=ECOL["BC"], lw=1.35, ls=":", alpha=0.85, zorder=1)
        ax.axvline(_dl(ls_1d), color=THEORY_COL, lw=1.05, ls=":")
        if b == 2 and b in lam_full_map:
            ax.axvline(_dl(lam_full_map[b]), color=COLORS["black"], lw=1.05, ls="-.")
        ax.axvline(0.0, color=COLORS["grey"], lw=0.65)
        ax.set_xlim(*XLIM)
        ax.set_ylim(-0.03, 0.72)
        figures._kappa_label(ax, b, loc=(0.05, 0.95), prefix=r"$\mathbf{(" + "bcde"[k] + r")}$  ")
        if k % 2:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r"learnability $\ell$")
        if k < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$\delta/\lambda_c$")

    handles, labels = axes[0].get_legend_handles_labels()
    hl = dict(zip(labels, handles))
    want = ["BE", r"$\ell_{\rm trunc}^{\rm BE}$", r"$\ell_{\rm mean}$"]
    hs = [hl[w] for w in want] + [
        Line2D([], [], color=THEORY_COL, lw=1.15, ls=":"),
        Line2D([], [], color=COLORS["black"], lw=1.15, ls="-."),
    ]
    axes[0].legend(hs, want + [r"$\lambda_s$", r"$\lambda_s^{\rm full}$"],
                   loc="lower center", bbox_to_anchor=(1.02, 1.05),
                   ncol=5, frameon=False, handlelength=1.5, columnspacing=1.0, fontsize=7.8)
    # Older mixed-mode PDF renderers lose the raster scale when a tight crop
    # recalculates the inset locator. Resolve and fix the position on Agg first.
    if tuple(map(int, matplotlib.__version__.split(".")[:2])) < (3, 11):
        fig.canvas.draw()
        inset_position = axins.get_position().frozen()
        axins.set_axes_locator(None)
        axins.set_position(inset_position)
    return save(fig, out, "learnability_be")


# ---------------------------------------------------------------------------
# Fig. 8 : stationarity with full-width panel (a) on top and (b, c) below
# ---------------------------------------------------------------------------
def fig15_stationarity(arc: Archive, out: Path) -> list[Path]:
    apply_style()
    fig = plt.figure(figsize=(6.8, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], wspace=0.30, hspace=0.34)
    a1 = fig.add_subplot(gs[0, :])
    a2 = fig.add_subplot(gs[1, 0])
    a3 = fig.add_subplot(gs[1, 1])

    def normalized(d, j):
        t = np.array(d["Pu_block_t"])
        m, s = np.array(d["Pu_block_mean"][j]), np.array(d["Pu_block_se"][j])
        ref = m[t >= d["window_start_t"]].mean()
        return t, m / ref, s / ref

    for est, bs in figures.TRACE_ADDITIVE.items():
        for i, b in enumerate(bs):
            d = arc.trace(est, b)
            j = int(np.argmin(abs(np.array(d["lambdas"]) - LAMC)))
            col = plt.get_cmap("Greens" if est == "FC" else "Blues")(0.95 - 0.5 * i / 2)
            t, m, s = normalized(d, j)
            a1.errorbar(t, m, yerr=s, color=col, lw=0.95, ls="-" if est == "AS" else "--",
                        marker=EMARK[est], ms=2.8, mfc="white", mew=0.75, elinewidth=0.6, capsize=0,
                        label=fr"{LABEL[est]}, $B={b}$, $\lambda_c$")
    for i, b in enumerate((8, 32)):
        d = arc.trace("BC", b)
        j = figures.first_above(d["lambdas"], theory.be_threshold(EPS / b), 0)
        t, m, s = normalized(d, j)
        col = plt.get_cmap("Reds")(0.9 - 0.4 * i)
        a1.errorbar(t, m, yerr=s, color=col, lw=1.05, marker=EMARK["BC"], ms=3.0, mfc="white",
                    mew=0.75, elinewidth=0.6, capsize=0,
                    label=fr"BE, $B={b}$, $\lambda_u={d['lambdas'][j]:.2f}$")
    d8 = arc.trace("BC", 8)
    a1.axvspan(d8["window_start_t"], 600, color=COLORS["grey"], alpha=0.13, lw=0)
    a1.axvline(d8["window_mid_t"], color=COLORS["grey"], lw=0.7, ls=":")
    a1.axhline(1.0, color="black", lw=0.7)
    a1.set_xlabel(r"training time $t=\epsilon k$")
    a1.set_ylabel(r"$\langle P_u\rangle(t)\,/\,\langle P_u\rangle_{\rm window}$")
    a1.set_xlim(0, 600)
    a1.set_ylim(0, 1.6)
    a1.legend(loc="lower right", fontsize=7.4, handlelength=1.8, labelspacing=0.22, ncol=3,
              columnspacing=1.0, borderaxespad=0.4, frameon=True, framealpha=0.88, edgecolor="none")

    xt, xl = [], []
    group_gap = 2.4
    for i, b in enumerate(figures.TRACE_BE):
        d = arc.trace("BC", b)
        ls = theory.be_threshold(EPS / b)
        x0 = i * group_gap
        if i > 0:
            a2.axvline(x0 - 0.7, color=COLORS["grey"], lw=0.5, ls=":", alpha=0.7)
        for kk in (0, 1):
            j = figures.first_above(d["lambdas"], ls, kk)
            x = x0 + kk * 0.9
            h0, h1 = np.array(d["ell_half0_rep"][j]), np.array(d["ell_half1_rep"][j])
            sq = math.sqrt(len(h0))
            a2.errorbar(x - 0.14, h0.mean(), yerr=h0.std(ddof=1) / sq, fmt="o", ms=3.5,
                        color=COLORS["red"], mfc="white", mew=0.95, capsize=1.5, elinewidth=0.75,
                        label="first half" if (i == 0 and kk == 0) else None)
            a2.errorbar(x + 0.14, h1.mean(), yerr=h1.std(ddof=1) / sq, fmt="o", ms=3.5,
                        color=COLORS["red"], mew=0.95, capsize=1.5, elinewidth=0.75,
                        label="second half" if (i == 0 and kk == 0) else None)
            xt.append(x)
            xl.append(f"{d['lambdas'][j]:.2f}")
        a2.text(x0 + 0.45, 0.0115, fr"$B={b}$", ha="center", va="bottom", fontsize=7.2,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85))
    a2.set_yscale("log")
    a2.set_ylim(0.01, 0.45)
    a2.set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    a2.set_yticklabels(["0.01", "0.02", "0.05", "0.1", "0.2", "0.4"])
    a2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_xticks(xt)
    a2.set_xticklabels(xl, fontsize=6.8, rotation=45, ha="right")
    a2.set_xlim(-0.6, (len(figures.TRACE_BE) - 1) * group_gap + 1.5)
    a2.set_xlabel(r"$\lambda_u$ (first traced-grid points above $\lambda_s$)")
    a2.set_ylabel(r"learnability $\ell$")
    a2.legend(loc="upper left", fontsize=7.5, handlelength=1.2)

    z = np.array(figures.stationarity_z_scores(arc))
    bins = np.linspace(-4.5, 4.5, 19)
    a3.hist(z, bins=bins, density=True, color=COLORS["sky"], edgecolor="white", lw=0.5,
            label=f"{z.size} grid points")
    zz = np.linspace(-4.5, 4.5, 200)
    a3.plot(zz, np.exp(-zz ** 2 / 2) / np.sqrt(2 * np.pi), color="black", lw=1.1,
            label=r"$\mathcal{N}(0,1)$")
    a3.set_xlabel(r"$(\bar P_u^{\,\rm II}-\bar P_u^{\,\rm I})/\mathrm{s.e.}$")
    a3.set_ylabel("density")
    a3.legend(loc="upper left", fontsize=7.5, handlelength=1.5)
    a3.set_xlim(-4.5, 4.5)
    a1.text(-0.07, 1.04, "(a)", transform=a1.transAxes, ha="left", va="bottom", fontweight="bold", clip_on=False)
    panel_label(a2, "(b)")
    panel_label(a3, "(c)")
    return save(fig, out, "stationarity")


# ---------------------------------------------------------------------------
# Fig. 11 (Appendix A): exact 12x6 ||F_CD - F_ML||_F = O(||W||^5)
# ---------------------------------------------------------------------------
def fig_cd1_vs_ml(analyses_dir: Path, out: Path) -> list[Path]:
    apply_style()
    d = _load_analysis_json(analyses_dir, "cd1_vs_ml_scaling.json")
    s = np.array(d["scales"])
    dr = np.array(d["diff_rand_mean"])
    dr_sd = np.array(d["diff_rand_std"])
    ds = np.array(d["diff_sym"])
    cs = np.array(d["cov_diff_sym"])
    rr = np.array(d["rel_rand_mean"])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.55), gridspec_kw={"wspace": 0.34})
    # Panel (a): ||F_CD - F_ML||_F vs ||W||_F
    a1.plot(s, dr, "o-", ms=3.0, lw=1.1, color=COLORS["blue"], mfc="white", mew=0.8,
            label=r"generic $W$ (5 draws)")
    a1.fill_between(s, np.maximum(dr - dr_sd, 1e-18), dr + dr_sd, color=COLORS["blue"], alpha=0.16, lw=0)
    a1.plot(s, ds, "s-", ms=2.8, lw=1.1, color=COLORS["red"], mfc="white", mew=0.8,
            label=r"symmetric $W=\alpha u \sigma^{\top}$")
    # Reference slope 5 anchored at s[4]
    ref5 = 2.5 * dr[4] * (s / s[4]) ** 5
    a1.plot(s, ref5, color="black", ls="--", lw=0.9, label=r"$\propto \|W\|_F^5$")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel(r"weight norm $\|W\|_F$")
    a1.set_ylabel(r"$\|F^W_{\rm CD} - F^W_{\rm ML}\|_F$")
    a1.legend(loc="upper left", fontsize=7.4, handlelength=1.6)
    panel_label(a1, "(a)")

    # Panel (b): covariance gap ||C^(1) - Cov_{p_Theta}||_F and relative drift gap ~ O(||W||^4)
    a2.plot(s, cs, "s-", ms=2.8, lw=1.1, color=COLORS["green"], mfc="white", mew=0.8,
            label=r"$\|C^{(1)} - \mathrm{Cov}_{p_\Theta}(v)\|_F$")
    a2.plot(s, rr, "o-", ms=3.0, lw=1.1, color=COLORS["blue"], mfc="white", mew=0.8,
            label=r"$\|F^W_{\rm CD}-F^W_{\rm ML}\|_F / \|F^W_{\rm ML}\|_F$")
    ref4 = 2.5 * cs[4] * (s / s[4]) ** 4
    a2.plot(s, ref4, color="black", ls="--", lw=0.9, label=r"$\propto \|W\|_F^4$")
    a2.set_xscale("log")
    a2.set_yscale("log")
    a2.set_xlabel(r"weight norm $\|W\|_F$")
    a2.set_ylabel(r"relative drift / covariance gap")
    a2.legend(loc="upper left", fontsize=7.0, handlelength=1.6)
    panel_label(a2, "(b)")

    return save(fig, out, "cd1_vs_ml_scaling")


# ---------------------------------------------------------------------------
# Equilibrium KL, BE-amplitude, and robustness figures (Figs. 4, 5, 8, 19)
# ---------------------------------------------------------------------------
def _read_kl_phase_csv(
    path: Path, key: str = "kl", *, estimator: str | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a complete KL grid and average its finite per-replica values."""
    from collections import defaultdict
    groups = defaultdict(list)
    keys = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        required = {"batch", "lam_u", "replica", key}
        if estimator is not None:
            required.add("estimator")
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            missing = sorted(required - set(fields))
            raise ValueError(f"{path}: incomplete or duplicate KL phase-grid columns (missing fields: {missing})")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("row width differs from header")
                batch = int(row["batch"])
                lam = float(row["lam_u"])
                replica = int(row["replica"])
                value = float(row[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: invalid KL phase-grid row: {exc}") from exc
            if not math.isfinite(lam) or not math.isfinite(value):
                raise ValueError(f"{path}:{reader.line_num}: non-finite lambda or {key}")
            rounded_lam = round(lam, 4)
            if abs(lam - rounded_lam) > 1e-10:
                raise ValueError(f"{path}:{reader.line_num}: lambda_u does not match a paper grid value")
            if estimator is not None and row["estimator"] != estimator:
                raise ValueError(f"{path}:{reader.line_num}: expected estimator {estimator}, found {row['estimator']}")
            keys.append((batch, rounded_lam, replica))
            groups[batch, rounded_lam].append(value)
    validate_phase_grid_keys(path, keys)
    lams = np.sort(np.unique([l for _, l in groups]))
    bs = np.sort(np.unique([b for b, _ in groups]))[::-1]
    z = np.full((bs.size, lams.size), np.nan)
    ib = {b: j for j, b in enumerate(bs)}
    il = {l: i for i, l in enumerate(lams)}
    for (b, l), vals in groups.items():
        z[ib[b], il[l]] = float(np.mean(vals))
    return lams, EPS / bs, z


def fig_kl_phase_diagrams(analyses_dir: Path, out: Path) -> list[Path]:
    """Fig. 5: 12 x 6 KL divergence reduction eta_KL phase diagrams for AS and NE."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.05), sharey=True, gridspec_kw={"wspace": 0.08})
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    band_col = "#00855A"  # high-contrast emerald green against RdBu (red/white/blue)
    for ax, est in zip(axes, ("AS", "FC")):
        p = analyses_dir / f"kl_phase_grid_{est}_nv12_nh6.csv"
        if not p.exists():
            raise FileNotFoundError(f"missing {p}; run `python run_equilibrium_and_controls.py kl_phase_grid`")
        lams, kap, z = _read_kl_phase_csv(p, key="kl_rel", estimator=est)
        zs = figures.smooth_grid(lams, kap, z)
        xe, ye, zd = figures.dense_raster(lams, kap, zs)
        mesh = ax.pcolormesh(xe, ye, zd, cmap="RdBu", norm=norm, shading="flat", rasterized=True)
        ax.axvline(0.0, color="black", lw=0.95, ls="--", zorder=3)
        ax.contour(_dl(lams), kap, zs, levels=[0.0], colors=["black"], linewidths=1.35, linestyles="-", zorder=4)
        kfine = np.geomspace(kap.min() * 0.9, kap.max() * 1.1, 160)
        lt, hw = np.array([theory.band(k, est) for k in kfine]).T
        ax.plot(_dl(lt + hw), kfine, color=band_col, lw=1.6, ls="-.",
                path_effects=_halo(2.8, 0.92), zorder=5)
        ax.plot(_dl(lt - hw), kfine, color=band_col, lw=1.6, ls="-.",
                path_effects=_halo(2.8, 0.92), zorder=5)
        ax.set_yscale("log")
        ax.set_xlim(_dl(lams[0]), _dl(lams[-1]))
        ax.set_ylim(kap.min(), kap.max())
        ax.set_xlabel(r"$\delta/\lambda_c$")
        ax.text(0.96, 0.05, LABEL[est], transform=ax.transAxes, ha="right", va="bottom",
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.88))
    axes[0].set_ylabel(r"$\kappa=\epsilon/B$")
    cb = fig.colorbar(mesh, ax=axes, fraction=0.036, pad=0.025, extend="min")
    cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.set_label(r"$\eta_{\rm KL}$")
    for ax, lab in zip(axes, "ab"):
        panel_label(ax, f"({lab})")

    handles = [
        Line2D([], [], color="black", lw=0.95, ls="--", label=r"$\lambda_c$"),
        Line2D([], [], color="black", lw=1.35, ls="-", label=r"$\eta_{\rm KL}=0$"),
        Line2D([], [], color=band_col, lw=1.6, ls="-.", label=r"$\lambda_T\pm\sqrt{\Lambda_{\rm H}T_u}$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.46, 0.96), handlelength=2.1, columnspacing=1.6, fontsize=8.3)
    return save(fig, out, "kl_phase_diagrams")


def fig_kl_cuts(analyses_dir: Path, out: Path) -> list[Path]:
    """Fig. 4: 2 x 4 horizontal cuts for AS and NE (ell vs ell_eq top; D_KL vs W=0 bottom)."""
    apply_style()
    fig, axes = plt.subplots(
        2, 4, figsize=(7.0, 4.45), sharex=True, sharey="row",
        gridspec_kw={"wspace": 0.07, "hspace": 0.24},
    )
    kl_max = 0.0
    for c, b in enumerate(CUT_BATCHES):
        a_top, a_bot = axes[0, c], axes[1, c]
        for est in ("AS", "FC"):
            d = _load_analysis_json(analyses_dir, f"kl_cuts_{est}_B{b}_nv12_nh6.json")
            x = _dl(d["lambdas"])
            a_top.errorbar(x, d["ell"], yerr=d["ell_se"], fmt=EMARK[est], ms=2.8, color=ECOL[est],
                           mfc="white", mew=0.85, elinewidth=0.55, zorder=3)
            a_top.plot(x, d["ell_eq"], "-", lw=1.15, color=ECOL[est], zorder=2)
            a_bot.errorbar(x, d["kl"], yerr=d["kl_se"], fmt=EMARK[est], ms=2.8, color=ECOL[est],
                           mfc="white", mew=0.85, elinewidth=0.55, zorder=3)
            a_bot.plot(x, d["kl"], "-", lw=0.75, color=ECOL[est], alpha=0.5, zorder=2)
            kl_max = max(kl_max, float(np.max(d["kl"])), float(np.max(d["kl_unif"])))
            if est == "AS":
                a_bot.plot(x, d["kl_unif"], color="black", ls="--", lw=1.05, zorder=1)
        a_top.axvline(0.0, color=COLORS["grey"], lw=0.65)
        a_bot.axvline(0.0, color=COLORS["grey"], lw=0.65)
        a_top.set_xlim(*XLIM)
        a_top.set_ylim(-0.04, 0.78)
        a_bot.set_xlabel(r"$\delta/\lambda_c$")
        figures._kappa_label(a_top, b)
        panel_label(a_top, f"({'abcd'[c]})")
        panel_label(a_bot, f"({'efgh'[c]})")
    axes[1, 0].set_ylim(-0.005, max(0.132, kl_max * 1.08))
    axes[0, 0].set_ylabel(r"$\ell,\; \ell_{\rm eq}$")
    axes[1, 0].set_ylabel(r"$D_{\rm KL}(p_{\rm data}\|p_\Theta)$ (nats)")

    # Row-1 observable legend inside panel (a) distinguishing ell (open symbols) vs ell_eq (solid lines)
    axes[0, 0].legend(
        handles=[
            Line2D([], [], color=COLORS["grey"], marker="o", mfc="white", ms=3.8, mew=0.9, ls="", label=r"$\ell$"),
            Line2D([], [], color=COLORS["grey"], lw=1.35, ls="-", label=r"$\ell_{\rm eq}$"),
        ],
        loc="lower right", fontsize=7.6, handlelength=1.6, frameon=True, framealpha=0.88, edgecolor="none",
    )

    # Row-2 baseline legend inside panel (e) so W=0 baseline is unmistakable
    axes[1, 0].legend(
        handles=[Line2D([], [], color="black", ls="--", lw=1.05, label=r"$W=0$")],
        loc="upper left", fontsize=7.6, handlelength=1.8, frameon=True, framealpha=0.88, edgecolor="none",
    )

    handles = [
        Line2D([], [], color=ECOL["AS"], marker=EMARK["AS"], mfc="white", ms=4.0, mew=0.95, lw=1.15, label="AS"),
        Line2D([], [], color=ECOL["FC"], marker=EMARK["FC"], mfc="white", ms=4.0, mew=0.95, lw=1.15, label="NE"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.96), handlelength=2.2, columnspacing=2.0, fontsize=8.4)
    return save(fig, out, "kl_cuts")


def fig_be_amplitude_dist(analyses_dir: Path, out: Path, *, diagnostics_path: Path | None = None) -> list[Path]:
    """Fig. 8: (a) stationary BE amplitude distribution with replica-SE bands vs
    generalized Gamma Eq. (be-density); (b) <alpha> = <sqrt(P_u/N_h)> vs gamma."""
    apply_style()
    d = _load_analysis_json(analyses_dir, "be_amplitude_dist_nv12_nh6.json")
    diag = _load_diagnostics_json(analyses_dir, diagnostics_path)
    hist_se_map = diag["check_4"]["b8_histogram_replica_se"]
    batches = d["batches"]
    batch_styles = (("32", COLORS["blue"], "o"), ("8", COLORS["green"], "s"), ("2", COLORS["red"], "^"))
    missing = [batch for batch, _, _ in batch_styles if not batches.get(batch)]
    if missing:
        raise ValueError(f"BE amplitude data is missing batches {', '.join(missing)}")
    rows8 = {row["lam"]: row for row in batches["8"]}
    if len(rows8) != len(batches["8"]):
        raise ValueError("BE amplitude data contains duplicate B=8 mode strengths")
    chosen_lams = (1.21, 1.22, 1.25)
    for lam in chosen_lams:
        if lam not in rows8 or f"{lam:.3f}" not in hist_se_map:
            raise ValueError(f"Missing B=8 amplitude histogram or diagnostics for lambda_u={lam:.3f}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.85), gridspec_kw={"wspace": 0.34})

    kappa = EPS / 8
    cols = [COLORS["red"], COLORS["green"], COLORS["blue"]]
    for lam, col in zip(chosen_lams, cols):
        row = rows8[lam]
        edges = np.array(row["edges_lin"])
        centers = 0.5 * (edges[:-1] + edges[1:])
        hist = np.array(row["hist_lin"])
        stats = hist_se_map[f"{lam:.3f}"]
        if not np.array_equal(edges, stats["edges_lin"]):
            raise ValueError(f"BE amplitude histogram bins disagree with diagnostics at lambda_u={lam:.3f}")
        h_m = np.array(stats["hist_mean"])
        h_se = np.array(stats["hist_se"])
        a1.fill_between(centers, np.maximum(h_m - h_se, 0.0), h_m + h_se,
                        step="mid", color=col, alpha=0.22, lw=0, zorder=1)
        a1.step(centers, hist, where="mid", color=col, lw=1.15, label=fr"$\lambda_u={lam:.3f}$", zorder=2)
        st = theory.be_state(lam, kappa)
        g = st["gamma"]
        if g > 0:
            kv = kappa * st["V_uu"]
            lt3 = st["Lambda_3"] + st["Delta_3"]
            aa = np.linspace(1e-4, edges[-1], 400)
            z_norm = 0.5 * euler_gamma(g / kv) * (kv / lt3) ** (g / kv)
            pdf = (aa ** (2.0 * g / kv - 1.0)) * np.exp(-(lt3 / kv) * aa ** 2) / z_norm
            a1.plot(aa, pdf, "--", color=col, lw=1.3, zorder=3)
    a1.set_xlabel(r"spike amplitude $\alpha = \sqrt{P_u / N_h}$")
    a1.set_ylabel(r"stationary density $p_{\rm BE}(\alpha)$")
    a1.set_xlim(0.0, 0.13)
    a1.set_ylim(0.0, 62.0)
    h1, l1 = a1.get_legend_handles_labels()
    h1 += [
        Line2D([], [], color=COLORS["grey"], lw=1.3, ls="--", label=r"$p_{\rm BE}(\alpha)$"),
    ]
    a1.legend(handles=h1, loc="upper right", fontsize=7.5, handlelength=1.6, title=r"$B=8$", title_fontsize=7.8)
    panel_label(a1, "(a)")

    for b_str, col, mk in batch_styles:
        k = EPS / int(b_str)
        rows = batches[b_str]
        gs = np.array([r["gamma_1d"] for r in rows])
        m1 = np.array([r["alpha_mean"] for r in rows])
        se = np.array([r["alpha_mean_se"] for r in rows])
        a2.errorbar(gs, m1, yerr=se, fmt=mk, ms=3.4, color=col, mfc="white", mew=0.95,
                    capsize=1.2, elinewidth=0.65, label=fr"$B={b_str}$", zorder=3)
        g_fine = np.linspace(1e-4, 0.18, 180)
        m1_th = []
        for g_val in g_fine:
            lam_approx = theory.be_threshold(k) + g_val
            st = theory.be_state(lam_approx, k)
            kv = k * st["V_uu"]
            lt3 = st["Lambda_3"] + st["Delta_3"]
            m1_th.append(math.sqrt(kv / lt3) * euler_gamma(g_val / kv + 0.5) / euler_gamma(g_val / kv))
        a2.plot(g_fine, m1_th, "-", color=col, lw=1.15, alpha=0.88, zorder=2)
    df = np.linspace(0.0, 0.18, 150)
    l3 = theory.couplings(LAMC)["Lambda_3"]
    a2.plot(df, np.sqrt(df / l3), "k--", lw=1.0, label=r"$\sqrt{\gamma/\Lambda_3(\lambda_c)}$", zorder=1)
    a2.axvline(0.0, color=COLORS["grey"], lw=0.65)
    a2.set_xlim(-0.005, 0.185)
    a2.set_ylim(0.0, 0.185)
    a2.set_xlabel(r"linear growth rate $\gamma = \delta - \kappa V_{uu}/2$")
    a2.set_ylabel(r"mean amplitude $\langle \alpha \rangle$")
    a2.legend(loc="lower right", fontsize=7.2, handlelength=1.5, frameon=True, framealpha=0.92, edgecolor="none")
    panel_label(a2, "(b)")
    return save(fig, out, "be_amplitude_dist")


def fig_robustness_controls(arc: Archive, analyses_dir: Path, out: Path) -> list[Path]:
    """Fig. 19 (Appendix E.5): compact 3-panel robustness controls figure."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), gridspec_kw={"wspace": 0.28})

    ax = axes[0]
    for est in ("AS", "FC", "BC"):
        d_f = arc.cut(est, 8)
        d_t = _load_analysis_json(analyses_dir, f"ctrl_trained_biases_{est}_B8_nv12_nh6.json")
        ax.plot(_dl(d_f["lambdas"]), d_f["ell"], "-", lw=1.1, color=ECOL[est], alpha=0.75, zorder=2)
        ax.errorbar(_dl(d_t["lambdas"]), d_t["ell"], yerr=d_t["ell_se"], fmt=EMARK[est], ms=2.8,
                    color=ECOL[est], mfc="white", mew=0.85, elinewidth=0.55, label=LABEL[est], zorder=3)
    ax.axvline(0.0, color=COLORS["grey"], lw=0.65)
    ax.axhline(0.0, color=COLORS["grey"], lw=0.5, ls=":")
    ax.set_xlim(*XLIM)
    ax.set_ylim(-0.16, 0.72)
    ax.set_xlabel(r"$\delta/\lambda_c$")
    ax.set_ylabel(r"learnability $\ell$")
    ax.set_title(r"$b, c \neq 0$ ($B=8$)", fontsize=8.0)
    ha, _ = ax.get_legend_handles_labels()
    ha += [
        Line2D([], [], color=COLORS["grey"], lw=1.1, ls="-", label=r"$b,c=0$"),
        Line2D([], [], color=COLORS["grey"], marker="o", mfc="white", ms=3.4, lw=0, mew=0.85, label=r"$b,c\neq 0$"),
    ]
    ax.legend(handles=ha, loc="upper left", fontsize=7.0, handlelength=1.25, ncol=1, labelspacing=0.25)
    panel_label(ax, "(a)")

    ax = axes[1]
    d_01 = _load_analysis_json(analyses_dir, "ctrl_uncentered01_BE_kappa2p5e-3_nv12_nh6.json")
    d_be = arc.cut("BC", 8)
    d_as = arc.cut("AS", 8)
    ax.errorbar(_dl(d_be["lambdas"]), d_be["ell"], yerr=d_be["ell_se"], fmt="^", ms=2.8,
                color=ECOL["BC"], mfc="white", mew=0.85, elinewidth=0.55, label=r"$\pm 1$ BE", zorder=3)
    ax.errorbar(_dl(d_as["lambdas"]), d_as["ell"], yerr=d_as["ell_se"], fmt="o", ms=2.8,
                color=ECOL["AS"], mfc="white", mew=0.85, elinewidth=0.55, label=r"$\pm 1$ AS", zorder=2)
    ax.errorbar(_dl(d_01["lambdas"]), d_01["ell"], yerr=d_01["ell_se"], fmt="D", ms=2.6,
                color=COLORS["purple"], mfc="white", mew=0.85, elinewidth=0.55, label=r"$\{0,1\}$ BE", zorder=4)
    ax.axvline(0.0, color=COLORS["grey"], lw=0.65)
    ax.axhline(0.0, color=COLORS["grey"], lw=0.5, ls=":")
    ax.set_xlim(*XLIM)
    ax.set_ylim(-0.04, 0.72)
    ax.set_xlabel(r"$\delta/\lambda_c$")
    ax.set_title(r"$\{0,1\}$ BE ($\kappa=2.5\times10^{-3}$)", fontsize=8.0)
    ax.legend(loc="upper left", fontsize=7.1, handlelength=1.2, labelspacing=0.28)
    panel_label(ax, "(b)")

    ax = axes[2]
    lamc_s = 1.05
    for est in ("AS", "FC", "BC"):
        d_s = _load_analysis_json(analyses_dir, f"ctrl_rho0p05_{est}_B8_nv12_nh6.json")
        x = (np.array(d_s["lambdas"]) - lamc_s) / lamc_s
        ax.errorbar(x, d_s["ell"], yerr=d_s["ell_se"], fmt=EMARK[est], ms=2.8,
                    color=ECOL[est], mfc="white", mew=0.85, elinewidth=0.55, label=LABEL[est])
    ax.axvline(0.0, color=COLORS["grey"], lw=0.65)
    ax.axhline(0.0, color=COLORS["grey"], lw=0.5, ls=":")
    ax.set_xlim(-0.06, 0.45)
    ax.set_ylim(-0.04, 0.92)
    ax.set_xlabel(r"$\delta/\lambda_c$")
    ax.set_title(r"$\rho_W=0.05$ ($B=8$)", fontsize=8.0)
    ax.legend(loc="lower right", fontsize=7.2, handlelength=1.2)
    panel_label(ax, "(c)")
    return save(fig, out, "robustness_controls")


# ---------------------------------------------------------------------------
# Appendix A and E diagnostic figures (Figs. 12, 13, 14, 16; from data/analyses/diagnostics.json)
# ---------------------------------------------------------------------------
def _load_diagnostics_json(analyses_dir: Path, diagnostics_path: Path | None = None) -> dict:
    p = Path(diagnostics_path) if diagnostics_path is not None else analyses_dir / "diagnostics.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run `python run_diagnostics.py` first.")
    return json.loads(p.read_text(encoding="utf-8"))


def fig_cd1_cd2_trained(analyses_dir: Path, out: Path, *, diagnostics_path: Path | None = None) -> list[Path]:
    """App. A: Simple 1x2 comparison of ||F_CDk - F_ML||_F at trained 12x6 weights (k=1, 2)."""
    apply_style()
    diag = _load_diagnostics_json(analyses_dir, diagnostics_path)
    rows = diag["check_1"]["trained_cd1_cd2_ml"]

    fig, axes = plt.subplots(
        1, 2, figsize=(6.8, 2.75), sharey=True,
        gridspec_kw={"wspace": 0.10},
    )
    est_key = {"AS": "AS", "NE": "FC", "BE": "BC"}
    for ax, b in zip(axes, (8, 2)):
        for label in ("AS", "NE", "BE"):
            ek = est_key[label]
            sel = sorted([r for r in rows if r["estimator"] == label and r["B"] == b], key=lambda r: r["lam"])
            lams = np.array([r["lam"] for r in sel])
            for k_tag, ls, mfc in (("cd1", "-", "white"), ("cd2", "--", ECOL[ek])):
                y = np.array([r[f"diff_{k_tag}_ml_mean"] for r in sel])
                ye = np.array([r[f"diff_{k_tag}_ml_se"] for r in sel])
                ok = y > 2e-6
                if np.any(ok):
                    ax.errorbar(
                        _dl(lams[ok]), y[ok], yerr=np.minimum(ye[ok], 0.5 * y[ok]),
                        fmt=EMARK[ek], ls=ls, color=ECOL[ek], mfc=mfc, ms=4.0, mew=0.95,
                        lw=1.2, elinewidth=0.65, capsize=1.3, zorder=3 if k_tag == "cd1" else 2,
                    )
        ax.set_yscale("log")
        ax.axvline(0.0, color=COLORS["grey"], lw=0.65)
        ax.set_xlim(-0.08, 0.46)
        ax.set_ylim(2e-6, 9e-2)
        k_str = r"2.5\times 10^{-3}" if b == 8 else r"10^{-2}"
        ax.set_title(fr"$B={b}$ ($\kappa={k_str}$)", fontsize=8.4)
        ax.set_xlabel(r"$\delta/\lambda_c$")

    axes[0].set_ylabel(r"$\|F^W_{{\rm CD}k} - F^W_{\rm ML}\|_F$")
    for ax, lab in zip(axes, "ab"):
        panel_label(ax, f"({lab})")

    handles = [
        Line2D([], [], color=ECOL["AS"], marker=EMARK["AS"], mfc="white", ms=4.2, mew=0.95, lw=1.2, label="AS"),
        Line2D([], [], color=ECOL["FC"], marker=EMARK["FC"], mfc="white", ms=4.2, mew=0.95, lw=1.2, label="NE"),
        Line2D([], [], color=ECOL["BC"], marker=EMARK["BC"], mfc="white", ms=4.2, mew=0.95, lw=1.2, label="BE"),
        Line2D([], [], color=COLORS["grey"], ls="-", marker="o", mfc="white", ms=3.8, lw=1.2, label="CD\u20131"),
        Line2D([], [], color=COLORS["grey"], ls="--", marker="o", mfc=COLORS["grey"], ms=3.8, lw=1.2, label="CD\u20132"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.50, 0.99), handlelength=1.8, columnspacing=1.3, fontsize=8.0)
    return save(fig, out, "cd1_cd2_trained")


def fig_app_additive_kl_size(analyses_dir: Path, out: Path, *, diagnostics_path: Path | None = None) -> list[Path]:
    """App. E.1: (a,b) crossover fit-window sensitivity; (c) finite-size collapse residuals;
    (d) 12x6 equilibrium KL estimator-ranking map."""
    apply_style()
    diag = _load_diagnostics_json(analyses_dir, diagnostics_path)
    full_be = _load_analysis_json(analyses_dir, "be_full_lyapunov_nv12.json")
    th_rows = sorted(full_be["thresholds"], key=lambda r: r["kappa"])
    k_th = np.array([r["kappa"] for r in th_rows])
    lam_full = np.array([r["lambda_s_full"] for r in th_rows])

    fig, axes = plt.subplots(
        2, 2, figsize=(7.0, 5.35),
        gridspec_kw={"wspace": 0.30, "hspace": 0.34},
    )
    a1, a2, a3, a4 = axes.ravel()

    # (a, b) Fit-window sensitivity for AS and NE (kappa <= 2.5e-3 where SE < 0.035)
    win_specs = [
        ("1.02_1.38", r"$[1.02,1.38]$", "o", "-", 0.95),
        ("1.08_1.32", r"$[1.08,1.32]$", "s", "--", 0.85),
        ("1.12_1.28", r"$[1.12,1.28]$", "^", ":", 0.85),
    ]
    kf = np.geomspace(6.5e-5, 3.0e-3, 120)
    for est_label, ek in (("AS", "AS"), ("NE", "FC")):
        lt_th = np.array([theory.band(k, ek)[0] for k in kf])
        a1.plot(kf, lt_th - LAMC, color=ECOL[ek], lw=2.0, alpha=0.35, zorder=1)
        for wkey, _, mk, ls, alp in win_specs:
            se_lim = 0.020 if wkey == "1.12_1.28" else 0.035
            rows = [
                r for r in diag["check_2"]["windows"][est_label][wkey]["rows"]
                if r["kappa"] <= 2.6e-3 and r["lam_emp_se"] < se_lim
            ]
            ks = np.array([r["kappa"] for r in rows])
            dc = np.array([r["lam_emp"] - LAMC for r in rows])
            se = np.array([r["lam_emp_se"] for r in rows])
            hw_ratio = np.array([r["hw_emp"] / r["hw_theory"] for r in rows])
            hw_se = np.array([r["hw_emp_se"] / r["hw_theory"] for r in rows])
            a1.errorbar(ks, dc, yerr=se, fmt=mk, ls=ls, color=ECOL[ek], mfc="white",
                        ms=3.2, mew=0.85, lw=1.0, elinewidth=0.6, capsize=0, alpha=alp, zorder=3)
            a2.errorbar(ks, hw_ratio, yerr=hw_se, fmt=mk, ls=ls, color=ECOL[ek], mfc="white",
                        ms=3.2, mew=0.85, lw=1.0, elinewidth=0.6, capsize=0, alpha=alp, zorder=3)

    a1.axhline(0.0, color="black", lw=0.75, ls="--", zorder=2)
    a1.axvline(1.0e-3, color="0.45", lw=0.7, ls=":")
    a1.set_xscale("log")
    a1.set_xlim(6.5e-5, 3.1e-3)
    a1.set_ylim(-0.032, 0.044)
    a1.set_xlabel(r"$\kappa=\epsilon/B$")
    a1.set_ylabel(r"center shift $\lambda_{\rm emp}-\lambda_c$")
    h_ab = [
        Line2D([], [], color=ECOL["AS"], lw=1.5, label="AS"),
        Line2D([], [], color=ECOL["FC"], lw=1.5, label="NE"),
        Line2D([], [], color=COLORS["grey"], lw=2.0, alpha=0.4, label=r"$\lambda_T-\lambda_c$"),
    ]
    a1.legend(handles=h_ab, loc="upper left", fontsize=7.0, handlelength=1.5, frameon=True, framealpha=0.88, edgecolor="none")

    c_lamc = theory.couplings(LAMC)
    stiff_ratio = math.sqrt(c_lamc["Lambda_3"] / c_lamc["Lambda_H"])
    a2.axhline(stiff_ratio, color="black", lw=0.9, ls="--", zorder=2)
    a2.axvline(1.0e-3, color="0.45", lw=0.7, ls=":")
    a2.set_xscale("log")
    a2.set_xlim(6.5e-5, 3.1e-3)
    a2.set_ylim(0.72, 0.98)
    a2.set_xlabel(r"$\kappa=\epsilon/B$")
    a2.set_ylabel(r"$w_{\rm emp}\,/\,\sqrt{\Lambda_{\rm H} T_u}$")
    h_win = [
        Line2D([], [], color=COLORS["black"], marker=mk, mfc="white", ms=3.4, mew=0.85, ls=ls, lw=1.0, label=lab)
        for _, lab, mk, ls, _ in win_specs
    ] + [Line2D([], [], color="black", ls="--", lw=0.9, label=r"$\sqrt{\Lambda_3/\Lambda_{\rm H}}$")]
    a2.legend(handles=h_win, loc="lower left", ncol=2, fontsize=6.6, handlelength=1.45, columnspacing=0.8,
              frameon=True, framealpha=0.9, edgecolor="none")

    # (c) Finite-size collapse residuals at fixed kappa * N_v = 0.03, psi = 1/2
    nvs = np.array([6, 12, 24, 48], dtype=float)
    sz_tags = ["6x3", "12x6", "24x12", "48x24"]
    res_map = diag["check_5"]["size_collapse_residuals"]
    for label, ek in (("AS", "AS"), ("NE", "FC"), ("BE", "BC")):
        rms = [res_map[label]["vs_96x48"][tag]["rms_diff_ell"] for tag in sz_tags]
        a3.plot(nvs, rms, marker=EMARK[ek], color=ECOL[ek], mfc="white", ms=4.2, mew=0.95,
                lw=1.25, label=label, zorder=3)
    ref_n = np.array([6.0, 48.0])
    a3.plot(ref_n, 0.28 / ref_n, color="black", ls="--", lw=0.9, label=r"$\propto N_v^{-1}$", zorder=1)
    a3.set_xscale("log")
    a3.set_yscale("log")
    a3.set_xticks(nvs)
    a3.set_xticklabels(["6", "12", "24", "48"])
    a3.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a3.set_yticks([0.003, 0.005, 0.01, 0.02, 0.05])
    a3.set_yticklabels(["0.003", "0.005", "0.01", "0.02", "0.05"])
    a3.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a3.set_xlim(5.0, 58.0)
    a3.set_ylim(2.5e-3, 8e-2)
    a3.set_xlabel(r"visible layer size $N_v$ ($\psi=1/2$, $\kappa N_v=0.03$)")
    a3.set_ylabel(r"RMS $|\ell - \ell_{96\times 48}|$")
    a3.legend(loc="lower left", fontsize=7.2, handlelength=1.5, frameon=True, framealpha=0.9, edgecolor="none")

    # (d) Equilibrium KL estimator ranking map across the 73 x 16 grid
    lams, kap, kl_as = _read_kl_phase_csv(analyses_dir / "kl_phase_grid_AS_nv12_nh6.csv", estimator="AS")
    # Each input has already been checked against the same canonical grid.
    _, _, kl_ne = _read_kl_phase_csv(analyses_dir / "kl_phase_grid_FC_nv12_nh6.csv", estimator="FC")
    _, _, kl_be = _read_kl_phase_csv(analyses_dir / "kl_phase_grid_BC_nv12_nh6.csv", estimator="BC")
    stack = np.stack([kl_as, kl_ne, kl_be], axis=0)  # 0=AS, 1=NE, 2=BE
    winner = np.argmin(stack, axis=0)

    # Build cell edges in (delta/lam_c, kappa)
    dx = np.diff(_dl(lams))
    x_cent = _dl(lams)
    xe = np.concatenate(([x_cent[0] - dx[0] / 2], 0.5 * (x_cent[:-1] + x_cent[1:]), [x_cent[-1] + dx[-1] / 2]))
    lk = np.log(kap)
    ye = np.exp(np.concatenate(([lk[0] - (lk[1] - lk[0]) / 2], 0.5 * (lk[:-1] + lk[1:]), [lk[-1] + (lk[-1] - lk[-2]) / 2])))

    cmap_win = matplotlib.colors.ListedColormap(["#56A8D8", "#4DBE95", "#F09B59"])
    a4.pcolormesh(xe, ye, winner, cmap=cmap_win, vmin=-0.5, vmax=2.5, shading="flat", rasterized=True)
    a4.axvline(0.0, color="black", lw=0.9, ls="--", zorder=3)
    a4.plot(_dl(lam_full), k_th, color="black", lw=1.35, ls="-", zorder=4)
    a4.plot(_dl(lam_full + 0.05), k_th, color="black", lw=0.95, ls=":", zorder=4)
    a4.set_yscale("log")
    a4.set_xlim(x_cent[0], x_cent[-1])
    a4.set_ylim(kap.min(), kap.max())
    a4.set_xlabel(r"$\delta/\lambda_c$")
    a4.set_ylabel(r"$\kappa=\epsilon/B$")
    h_kl = [
        Rectangle((0, 0), 1, 1, fc="#56A8D8", ec="none", label="AS"),
        Rectangle((0, 0), 1, 1, fc="#4DBE95", ec="none", label="NE"),
        Rectangle((0, 0), 1, 1, fc="#F09B59", ec="none", label="BE"),
        Line2D([], [], color="black", lw=0.9, ls="--", label=r"$\lambda_c$"),
        Line2D([], [], color="black", lw=1.35, ls="-", label=r"$\lambda_s^{\rm full}$"),
        Line2D([], [], color="black", lw=0.95, ls=":", label=r"$\lambda_s^{\rm full}+0.05$"),
    ]
    a4.legend(handles=h_kl, loc="lower right", fontsize=6.2, handlelength=1.25, ncol=2,
              columnspacing=0.8, frameon=True, framealpha=0.92, edgecolor="none", borderpad=0.3)

    for ax, lab in zip((a1, a2, a3, a4), "abcd"):
        panel_label(ax, f"({lab})")
    return save(fig, out, "app_additive_kl_size")


def fig_app_be_threshold_checks(analyses_dir: Path, out: Path, *, diagnostics_path: Path | None = None) -> list[Path]:
    """App. E.1: (a) 12x6 discrete/diffusion/full BE thresholds; (b) N_v=96 norm instability;
    (c) full BE shift vs N_v at fixed kappa N_v = 0.03; (d) BE column-spread ratio."""
    apply_style()
    diag = _load_diagnostics_json(analyses_dir, diagnostics_path)

    fig, axes = plt.subplots(
        2, 2, figsize=(7.0, 5.25),
        gridspec_kw={"wspace": 0.34, "hspace": 0.34},
    )
    a1, a2, a3, a4 = axes.ravel()

    # (a) 12 x 6 BE threshold shifts: 1D diffusion vs exact discrete 1D vs full-space
    nv12 = sorted(diag["check_3"]["nv12_thresholds"], key=lambda r: r["kappa"])
    ks = np.array([r["kappa"] for r in nv12])
    s_diff = np.array([r["lambda_s_diff"] - LAMC for r in nv12])
    s_disc = np.array([r["lambda_s_disc1d"] - LAMC for r in nv12])
    s_full = np.array([r["lambda_s_full"] - LAMC for r in nv12])
    s_se = np.array([r["lambda_s_full_se"] for r in nv12])
    # Mask B=256 error bar if s_full - s_se <= 0 on log scale
    yerr_lo = np.minimum(s_se, 0.7 * np.maximum(s_full, 1e-5))
    a1.plot(ks, s_diff, color=THEORY_COL, lw=1.45, ls="-", label=r"$\lambda_s-\lambda_c$ (1D diff.)", zorder=2)
    a1.plot(ks, s_disc, marker="s", ls="none", ms=3.5, color=COLORS["grey"], mfc="none", mew=0.85,
            label=r"1D discrete", zorder=3)
    a1.errorbar(ks, s_full, yerr=[yerr_lo, s_se], fmt="o", ms=3.5, color="black", mfc="white",
                mew=0.9, elinewidth=0.7, capsize=1.2, label=r"$\lambda_s^{\rm full}-\lambda_c$", zorder=4)
    # Annotate B=1, 2, 3, 4 cleanly
    for b_tag, dx_f, dy_f in ((1, 0.72, 0.56), (2, 0.90, 1.42), (3, 0.48, 1.40), (4, 1.25, 0.50)):
        rr = [r for r in nv12 if r["B"] == b_tag][0]
        a1.annotate(
            fr"$B={b_tag}$", xy=(rr["kappa"], rr["lambda_s_full"] - LAMC),
            xytext=(rr["kappa"] * dx_f, (rr["lambda_s_full"] - LAMC) * dy_f),
            fontsize=6.5, color="0.2",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="0.45", shrinkA=1, shrinkB=2),
        )
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlim(5.5e-5, 2.8e-2)
    a1.set_ylim(1.0e-4, 7.0e-2)
    a1.set_xlabel(r"$\kappa=\epsilon/B$")
    a1.set_ylabel(r"threshold shift $\lambda - \lambda_c$")
    a1.legend(loc="upper left", fontsize=6.7, handlelength=1.45, frameon=True, framealpha=0.9, edgecolor="none")

    # (b) N_v = 96, B = 8 norm-growth instability below lambda_c
    ly96 = diag["check_3"]["nv96_B8_lyapunov"]
    bnds = diag["check_3"]["nv96_B8_eq86_bounds"]
    arch96 = diag["check_3"]["nv96_B8_archived"]["96x48"]
    a2.axhspan(bnds["lower_bound_m0_0"], bnds["upper_bound_m0_0"], color=THEORY_COL, alpha=0.18, lw=0, zorder=1)
    a2.axhline(0.0, color=COLORS["grey"], lw=0.65)
    a2.axvline(LAMC, color="black", lw=0.75, ls="--")
    a2.errorbar(ly96["lambdas"], ly96["gamma"], yerr=ly96["gamma_se"], fmt="o-", ms=3.6,
                color="black", mfc="white", mew=0.9, lw=1.15, elinewidth=0.7, capsize=1.2,
                label=r"$\gamma_{\rm full}$", zorder=4)
    a2.set_xlim(1.00, 1.27)
    a2.set_ylim(-0.004, 0.064)
    a2.set_xlabel(r"$\lambda_u$ ($N_v=96$, $B=8$)")
    a2.set_ylabel(r"linearized $\gamma_{\rm full}$")

    a2_r = a2.twinx()
    l_a = np.array(arch96["lambdas"])
    sel_a = l_a <= 1.205
    a2_r.errorbar(l_a[sel_a], np.array(arch96["Pu"])[sel_a], yerr=np.array(arch96["Pu_se"])[sel_a],
                  fmt="s-", ms=3.0, color=ECOL["AS"], mfc="white", mew=0.85, lw=1.0, label=r"$P_u$", zorder=3)
    a2_r.errorbar(l_a[sel_a], np.array(arch96["Pt"])[sel_a], yerr=np.array(arch96["Pt_se"])[sel_a],
                  fmt="^--", ms=3.0, color=ECOL["FC"], mfc="white", mew=0.85, lw=1.0, label=r"$P_t$", zorder=3)
    a2_r.set_ylim(-0.0003, 0.0056)
    a2_r.set_ylabel(r"nonlinear $P_u,\, P_t$ ($96\times 48$)", color=ECOL["AS"])
    a2_r.tick_params(axis="y", colors=ECOL["AS"], labelsize=7.5)
    h2_l = [
        Line2D([], [], color="black", marker="o", mfc="white", ms=3.5, lw=1.15, label=r"$\gamma_{\rm full}$"),
        Rectangle((0, 0), 1, 1, fc=THEORY_COL, alpha=0.25, ec="none", label=r"$m_0=0$ bounds"),
        Line2D([], [], color=ECOL["AS"], marker="s", mfc="white", ms=3.2, lw=1.0, label=r"$P_u$"),
        Line2D([], [], color=ECOL["FC"], marker="^", mfc="white", ms=3.2, ls="--", lw=1.0, label=r"$P_t$"),
    ]
    a2.legend(handles=h2_l, loc="upper left", fontsize=6.5, handlelength=1.45,
              frameon=True, framealpha=0.9, edgecolor="none")

    # (c) Full BE shift vs N_v at fixed kappa N_v = 0.03
    fkn = diag["check_3"]["fixed_kappa_nv_0p03_thresholds"]
    nv_c = np.array([r["nv"] for r in fkn], dtype=float)
    sh_1d = np.array([r["shift_1d"] for r in fkn])
    sh_fl = np.array([r["shift_full"] for r in fkn])
    sh_se = np.array([r["lambda_s_full_se"] for r in fkn])
    al_c = np.array([r["align_at_threshold"] for r in fkn])

    a3.plot(nv_c, sh_1d, color=THEORY_COL, lw=1.45, ls="-", label=r"$\lambda_s-\lambda_c$ (1D)", zorder=2)
    a3.errorbar(nv_c, sh_fl, yerr=sh_se, fmt="o", ms=4.0, color="black", mfc="white", mew=0.95,
                elinewidth=0.75, capsize=1.5, label=r"$\lambda_s^{\rm full}-\lambda_c$", zorder=4)
    a3.plot(nv_c, sh_1d[0] * (nv_c[0] / nv_c), color=COLORS["grey"], ls=":", lw=0.95, label=r"$\propto N_v^{-1}$", zorder=1)
    a3.set_xscale("log")
    a3.set_yscale("log")
    a3.set_xticks(nv_c)
    a3.set_xticklabels(["12", "24", "48", "96"])
    a3.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a3.set_yticks([5e-4, 1e-3, 2e-3, 5e-3, 1e-2])
    a3.set_yticklabels(["0.0005", "0.001", "0.002", "0.005", "0.01"])
    a3.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a3.set_xlim(9.5, 120.0)
    a3.set_ylim(4.5e-4, 1.1e-2)
    a3.set_xlabel(r"visible layer size $N_v$ ($\kappa N_v=0.03$)")
    a3.set_ylabel(r"threshold shift $\lambda - \lambda_c$")
    a3.legend(loc="lower left", fontsize=6.8, handlelength=1.45, frameon=True, framealpha=0.9, edgecolor="none")

    # Small upper-right inset showing finite alignment <(w_hat . u)^2> -> 0.844
    ins = inset_axes(a3, width="45%", height="38%", loc="upper right", borderpad=0.6)
    ins.plot(nv_c, al_c, "s-", ms=3.0, color=ECOL["AS"], mfc="white", mew=0.85, lw=1.0)
    ins.set_xscale("log")
    ins.set_xticks([12, 48, 96])
    ins.set_xticklabels(["12", "48", "96"], fontsize=5.8)
    ins.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ins.set_ylim(0.80, 0.92)
    ins.set_yticks([0.82, 0.86, 0.90])
    ins.tick_params(labelsize=5.8, length=2.0, pad=1.2)
    ins.set_ylabel(r"$\langle(\hat{w}\cdot u)^2\rangle$", fontsize=6.0, labelpad=1.5)

    # (d) BE column-spread ratio <|x_a|> / <alpha> vs gamma
    spread = diag["check_4"]["be_amplitude_spread_summary"]
    for b_str, col, mk in (("32", COLORS["blue"], "o"), ("8", COLORS["green"], "s"), ("2", COLORS["red"], "^")):
        rr = spread[b_str]
        gs = [r["gamma_1d"] for r in rr]
        rat = [r["ratio_absx_to_alpha"] for r in rr]
        a4.plot(gs, rat, marker=mk, color=col, mfc="white", ms=3.6, mew=0.9, lw=1.15, label=fr"$B={b_str}$", zorder=3)
    a4.axhline(1.0, color="black", lw=0.85, ls="--", zorder=1)
    a4.set_xlim(0.0, 0.175)
    a4.set_ylim(0.84, 1.015)
    a4.set_xlabel(r"linear growth rate $\gamma = \delta - \kappa V_{uu}/2$")
    a4.set_ylabel(r"column lock ratio $\langle|x_a|\rangle / \langle\alpha\rangle$")
    a4.legend(loc="lower right", fontsize=7.2, handlelength=1.45, frameon=True, framealpha=0.9, edgecolor="none")

    for ax, lab in zip((a1, a2, a3, a4), "abcd"):
        panel_label(ax, f"({lab})")
    return save(fig, out, "app_be_threshold_checks")


def fig_be_long_relaxation(analyses_dir: Path, out: Path, *, diagnostics_path: Path | None = None) -> list[Path]:
    """App. E.2: Extended t=3000 near-threshold BE relaxation from multiple initial scales sigma0."""
    apply_style()
    diag = _load_diagnostics_json(analyses_dir, diagnostics_path)
    recs = diag["check_4"]["long_time_relaxation"]

    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.85),
        gridspec_kw={"wspace": 0.28},
    )
    panel_specs = [
        (256, [1.200, 1.205, 1.210], (-19.5, -3.2)),
        (8,   [1.200, 1.205, 1.210], (-46.0, -4.0)),
        (2,   [1.225, 1.230, 1.235], (-56.0, -5.0)),
    ]
    lam_cols = [COLORS["red"], COLORS["green"], COLORS["blue"]]

    for ax, (b, lam_list, ylim) in zip(axes, panel_specs):
        ax.axvline(600.0, color=COLORS["grey"], lw=0.7, ls=":")
        ax.axhline(math.log(1e-8), color=COLORS["grey"], lw=0.75, ls="-.")
        for lam, col in zip(lam_list, lam_cols):
            for s0, mk, ls, mfc in ((0.01, "o", "-", col), (0.05, "s", "--", "white"), (1e-4, "^", ":", "white")):
                match = [r for r in recs if r["B"] == b and abs(r["lam"] - lam) < 1e-6
                         and abs(r["sigma0"] - s0) < 1e-8 and r["dtype"] == "float32"]
                if not match:
                    continue
                sn = match[0]["snapshots"]
                ts = np.array([s["t"] for s in sn])
                ym = np.array([s["logPu_mean"] for s in sn])
                ye = np.array([s["logPu_se"] for s in sn])
                ax.errorbar(ts, ym, yerr=ye, fmt=mk, ls=ls, color=col, mfc=mfc, ms=3.1, mew=0.8,
                            lw=1.05, elinewidth=0.6, capsize=1.0,
                            label=fr"$\lambda_u={lam:.3f}$" if s0 == 0.01 else None, zorder=3)
            # Overlay float64 check at B=256, lam=1.200
            if b == 256 and abs(lam - 1.200) < 1e-6:
                m64 = [r for r in recs if r["B"] == 256 and abs(r["lam"] - 1.200) < 1e-6
                       and abs(r["sigma0"] - 0.01) < 1e-8 and r["dtype"] == "float64"]
                if m64:
                    sn = m64[0]["snapshots"]
                    ts = np.array([s["t"] for s in sn])
                    ym = np.array([s["logPu_mean"] for s in sn])
                    ax.plot(ts, ym, "x", color="black", ms=4.2, mew=0.95, zorder=5)
        ax.set_xlim(100.0, 3120.0)
        ax.set_ylim(*ylim)
        ax.set_xticks([600, 1500, 3000])
        ax.set_xlabel(r"training time $t=\epsilon k$")
        k_lab = {256: r"7.8\times 10^{-5}", 8: r"2.5\times 10^{-3}", 2: r"10^{-2}"}[b]
        ax.set_title(fr"$B={b}$ ($\kappa={k_lab}$)", fontsize=8.2)
        if b == 256:
            ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.34), fontsize=6.6, handlelength=1.4,
                      frameon=True, framealpha=0.92, edgecolor="none")
        else:
            ax.legend(loc="lower left", fontsize=6.6, handlelength=1.4,
                      frameon=True, framealpha=0.92, edgecolor="none")

    axes[0].set_ylabel(r"$\langle \ln P_u \rangle$")
    for ax, lab in zip(axes, "abc"):
        panel_label(ax, f"({lab})")

    top_h = [
        Line2D([], [], color=COLORS["grey"], marker="o", mfc=COLORS["grey"], ms=3.4, ls="-", lw=1.05, label=r"$\sigma_0=10^{-2}$"),
        Line2D([], [], color=COLORS["grey"], marker="s", mfc="white", ms=3.4, ls="--", lw=1.05, label=r"$\sigma_0=5\times 10^{-2}$"),
        Line2D([], [], color=COLORS["grey"], marker="^", mfc="white", ms=3.4, ls=":", lw=1.05, label=r"$\sigma_0=10^{-4}$"),
        Line2D([], [], color="black", marker="x", ms=4.2, lw=0, mew=0.95, label="float64"),
        Line2D([], [], color=COLORS["grey"], ls="-.", lw=0.85, label=r"$P_u=10^{-8}$"),
    ]
    fig.legend(handles=top_h, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.50, 0.985), handlelength=1.6, columnspacing=1.1, fontsize=7.5)
    return save(fig, out, "be_long_relaxation")


def make_diagnostic_figures(analyses_dir: Path, out: Path, *, diagnostics_path: Path | None = None) -> list[Path]:
    """Generate the four Appendix A/E diagnostic figures (Figs. 12, 13, 14, 16)."""
    written = []
    for fn in (
        fig_cd1_cd2_trained,
        fig_app_additive_kl_size,
        fig_app_be_threshold_checks,
        fig_be_long_relaxation,
    ):
        paths = fn(analyses_dir, out, diagnostics_path=diagnostics_path)
        written.extend(paths)
        print(f"  {fn.__name__}: {paths[0].name}", flush=True)
    return written


def make_cpu_figures(analyses_dir: Path, out: Path, arc: Archive | None = None) -> list[Path]:
    """Generate the CPU-data figures (Figs. 1-3, 7, 9, 11, 15)."""
    arc = arc or Archive()
    written = []
    for name, fn in (
        ("fig01_threshold_floor", lambda: fig01_threshold_floor(arc, out)),
        ("fig02_heatmaps_as_ne", lambda: fig02_heatmaps_as_ne(arc, analyses_dir, out)),
        ("fig03_curves_as_ne", lambda: fig03_curves_as_ne(arc, out)),
        ("fig07_bc_lyapunov", lambda: fig07_bc_lyapunov(arc, analyses_dir, out)),
        ("fig09_learnability_be", lambda: fig09_learnability_be(arc, analyses_dir, out)),
        ("fig15_stationarity", lambda: fig15_stationarity(arc, out)),
        ("fig_cd1_vs_ml", lambda: fig_cd1_vs_ml(analyses_dir, out)),
    ):
        paths = fn()
        written.extend(paths)
        print(f"  {name}: {paths[0].name}", flush=True)
    return written


def make_equilibrium_figures(analyses_dir: Path, out: Path, arc: Archive | None = None, *,
                             diagnostics_path: Path | None = None) -> list[Path]:
    """Generate the equilibrium, BE-amplitude, and robustness figures (Figs. 4, 5, 8, 19)."""
    arc = arc or Archive()
    written = []
    for name, fn in (
        ("fig_kl_phase_diagrams", lambda: fig_kl_phase_diagrams(analyses_dir, out)),
        ("fig_kl_cuts", lambda: fig_kl_cuts(analyses_dir, out)),
        ("fig_be_amplitude_dist",
         lambda: fig_be_amplitude_dist(analyses_dir, out, diagnostics_path=diagnostics_path)),
        ("fig_robustness_controls", lambda: fig_robustness_controls(arc, analyses_dir, out)),
    ):
        paths = fn()
        written.extend(paths)
        print(f"  {name}: {paths[0].name}", flush=True)
    return written


def make_all_figures(
    arc: Archive,
    analyses_dir: Path,
    out: Path,
    only: set[str] | None = None,
) -> list[Path]:
    """Generate all nineteen figures of the paper in exact figure order (Fig. 1 to Fig. 19).

    ``only`` may contain figure keys (``fig01``..``fig19``) or output stems (e.g. ``kl_cuts``).
    """
    specs = (
        ("fig01", "threshold_floor", lambda: fig01_threshold_floor(arc, out)),
        ("fig02", "learnability_heatmaps_as_ne", lambda: fig02_heatmaps_as_ne(arc, analyses_dir, out)),
        ("fig03", "learnability_curves_as_ne", lambda: fig03_curves_as_ne(arc, out)),
        ("fig04", "kl_cuts", lambda: fig_kl_cuts(analyses_dir, out)),
        ("fig05", "kl_phase_diagrams", lambda: fig_kl_phase_diagrams(analyses_dir, out)),
        ("fig06", "size_scans_as_ne", lambda: figures.fig06_size_scans_as_ne(arc, out)),
        ("fig07", "bc_lyapunov", lambda: fig07_bc_lyapunov(arc, analyses_dir, out)),
        ("fig08", "be_amplitude_dist", lambda: fig_be_amplitude_dist(analyses_dir, out)),
        ("fig09", "learnability_be", lambda: fig09_learnability_be(arc, analyses_dir, out)),
        ("fig10", "size_scans_be", lambda: figures.fig10_size_scans_be(arc, out)),
        ("fig11", "cd1_vs_ml_scaling", lambda: fig_cd1_vs_ml(analyses_dir, out)),
        ("fig12", "cd1_cd2_trained", lambda: fig_cd1_cd2_trained(analyses_dir, out)),
        ("fig13", "app_additive_kl_size", lambda: fig_app_additive_kl_size(analyses_dir, out)),
        ("fig14", "app_be_threshold_checks", lambda: fig_app_be_threshold_checks(analyses_dir, out)),
        ("fig15", "stationarity", lambda: fig15_stationarity(arc, out)),
        ("fig16", "be_long_relaxation", lambda: fig_be_long_relaxation(analyses_dir, out)),
        ("fig17", "kappa_test", lambda: figures.fig17_kappa_test(arc, out)),
        ("fig18", "constant_noise", lambda: figures.fig18_constant_noise(arc, out)),
        ("fig19", "robustness_controls", lambda: fig_robustness_controls(arc, analyses_dir, out)),
    )
    if only is not None:
        valid = {name for key, stem, _ in specs for name in (key, stem)}
        only = {name.strip() for name in only}
        if not only or "" in only:
            raise ValueError("figure selection must contain nonempty comma-separated keys or stems")
        unknown = only - valid
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown figure selector(s): {names}. Use fig01 through fig19 or figure stems.")
    written = []
    for key, stem, fn in specs:
        if only is not None and key not in only and stem not in only:
            continue
        paths = fn()
        written.extend(paths)
        print(f"{key}: {paths[0].name}", flush=True)
    return written
