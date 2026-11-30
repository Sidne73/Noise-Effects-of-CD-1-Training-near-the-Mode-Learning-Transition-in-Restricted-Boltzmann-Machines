# cd1noise

> S. Natzuka Junior, *Noise Effects of CD-1 Training near the Mode-Learning Transition in Restricted Boltzmann Machines* (2026).

This repository contains the simulation and analysis code, archived data, and plotting scripts for the article. The archive workflow renders **all nineteen manuscript figures** on a CPU.

* **Render from the archive.** With CPython 3.12.10, the figures, numerical report, and quick checks take about a minute on a CPU.

  ```bash
  python -m pip install -r requirements.txt
  python reproduce.py paper          # all 19 figures + quoted numbers + quick theory checks (~45 s, CPU)
  ```

* **Run the simulations.** Install the CUDA dependencies below to generate the core and supplementary data and render the figures from those results. The reference campaign took approximately 6–7 hours on one RTX 2060.

  ```bash
  python reproduce.py all --device cuda
  ```

> **Estimator archive keys:** Throughout the archived data files and CLI flags, the three estimators
> of the paper map to archive keys as `AS` → **AS** (all-sampled), `FC` → **NE** (negative-expected),
> and `BC` → **BE** (both-expected). Library functions in `cd1noise` accept either name.

---

## Contents

1. [What the paper computes](#what-the-paper-computes)
2. [Repository layout](#repository-layout)
3. [Installation](#installation)
4. [Reproducing the paper](#reproducing-the-paper)
   1. [Figures](#figures)
   2. [Numbers quoted in the text](#numbers-quoted-in-the-text)
   3. [Checks of the theory](#checks-of-the-theory)
   4. [Simulations](#simulations)
   5. [Comparing regenerated data with the archive](#comparing-regenerated-data-with-the-archive)
5. [Using the package](#using-the-package)
6. [Notation: paper and code](#notation-paper-and-code)
7. [Data](#data)
8. [Tests](#tests)
9. [Reproducibility notes](#reproducibility-notes)
10. [Citation](#citation)
11. [License and acknowledgments](#license-and-acknowledgments)

---

## What the paper computes

**The training problem.** A Bernoulli–Bernoulli restricted Boltzmann machine (RBM) with
±1 (centered) units and frozen zero biases is trained online by one-step contrastive
divergence (CD-1). The weight update is built from the Gibbs path v⁰ → h⁰ → v¹ → h¹,
and the hidden statistics at its two endpoints can be sampled or replaced by their
conditional means t(v) = tanh(Wᵀv):

| estimator | weight increment g | noise at W = 0 |
|---|---|---|
| all sampled (AS) | v⁰h⁰ᵀ − v¹h¹ᵀ | additive |
| negative expected (NE) | v⁰h⁰ᵀ − v¹t(v¹)ᵀ | additive, smaller (Γ_NE ⪯ Γ_AS) |
| both expected (BE) | v⁰t(v⁰)ᵀ − v¹t(v¹)ᵀ | none: purely multiplicative |

All three share the expected update at fixed weights, and hence the deterministic learning
threshold λ_c = 1 + ρ_W. Their sampling covariance differs qualitatively.

**The data.** A spin-flip-symmetric latent-spike distribution has a single leading covariance
mode of tunable strength λ_u.

**The results.**
* *Additive noise (AS, NE).* Cubic restoring terms regularize critical slowing down into a
  finite static inverse-variance scale and round the bifurcation into a smooth crossover of
  half-width ∝ κ^(1/2) (with κ = ε/B), described by a Hartree closure and narrowed by NE
  relative to AS.
* *Multiplicative noise (BE).* Conditioning both hidden endpoints eliminates additive noise
  at W = 0, making W = 0 an absorbing invariant manifold and delaying local instability to
  λ_s = λ_c + κV_uu(λ_s)/2 in the 1D projection (modified by transverse angular diffusion at
  small minibatch sizes), with a generalized-Gamma amplitude distribution in the reduced
  scalar normal form above onset.
* *Observables.* Mode recovery is measured by the one-step learnability ℓ and verified on
  the enumerable 12 × 6 benchmark against exact equilibrium learnability ℓ_eq and exact
  Kullback–Leibler divergence D_KL(p_data ‖ p_Θ).

The code implements:
* the analytic theory (`theory.py`);
* exact CD-1 / CD-2 / ML drift and single-path covariance by state enumeration (`enumeration.py`);
* finite-difference and Monte Carlo checks of every analytic coefficient (`checks.py`);
* vectorized GPU simulators (`simulation.py`, `equilibrium_and_controls.py`, `run_diagnostics.py`)
  and full-space linearized BE Lyapunov / crossover-fit analyses (`cpu_analyses.py`).

## Repository layout

```
cd1-rbm-noise/
├── reproduce.py                      main CLI: reproduces all 19 figures, numbers, checks & core sims
├── run_cpu_analyses.py               CPU analyses (full BE Lyapunov, O(W^5), fits) & Figs. 1-3,7,9,11,15
├── run_equilibrium_and_controls.py   GPU sims (exact KL, BE amplitude, robustness) & Figs. 4,5,8,19
├── run_diagnostics.py                entry point for Appendix A/E checks & Figs. 12,13,14,16
├── src/cd1noise/
│   ├── config.py                     paper parameters, estimator names, read-only archive paths
│   ├── data.py                       latent-spike data: sampling, exact probabilities and moments
│   ├── theory.py                     analytic results (couplings, Hartree theory, BE threshold,
│   │                                 deterministic learnability, exact quartic Gibbs integral)
│   ├── enumeration.py                exact CD-1 drift and single-path covariance (all estimators)
│   ├── checks.py                     finite-difference / Monte Carlo checks of the theory (App. E.1)
│   ├── simulation.py                 vectorized CD-1 training (PyTorch), traced and controlled runs
│   ├── experiments.py                protocols and seeds of every core archived simulation
│   ├── archive.py                    read access to archived or regenerated core results
│   ├── figures.py                    shared plotting helpers and archive-only builders (Figs. 6,10,17,18)
│   ├── cpu_analyses.py               full-space BE Lyapunov, O(W^5) enumeration, crossover fits, bootstrap
│   ├── equilibrium_and_controls.py   exact 12x6 KL/ell_eq, BE amplitude statistics, robustness controls
│   ├── paper_figures.py              unified builder for all 19 paper figures (Figs. 1-19)
│   ├── summaries.py                  numerical report from selected core and supplementary data
│   ├── diagnostics.py                Appendix A/E diagnostic computations
│   ├── provenance.py                 atomic writes, artifact hashes, and resume validation
│   ├── compare.py                    comparison of generated and archived data
│   ├── plotting.py                   publication figure style
│   └── cli.py                        CLI implementation for reproduce.py / cd1noise
├── data/
│   ├── README.md                     complete format and file inventory for data/archive/ and data/analyses/
│   ├── archive/                      core simulation archive (148 files, 44.8 MiB)
│   └── analyses/                     equilibrium, BE-amplitude, control & diagnostic outputs (50 files, 19.5 MiB)
├── tests/                            pytest suite (theory, enumeration, simulator, archives)
├── output/                           created on demand (gitignored): figures/, numbers/, checks/, data/
├── pyproject.toml, requirements.txt, requirements-core-cuda.txt
├── CITATION.cff, .zenodo.json, LICENSE
```

## Installation

### CPU figures, numerical report, and checks

Use CPython **3.12.10** and the pinned CPU requirements. PyTorch and pandas are optional for this workflow.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py paper
```

On Windows PowerShell, use the Python launcher or the full path to a CPython 3.12 interpreter.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py paper
```

### Simulations

The reference GPU is an NVIDIA RTX 2060 with a driver that supports the CUDA 12.1 PyTorch wheel. The GPU commands below use the selected environment's `python`. For the supplementary simulations and all plotting, install PyTorch in the CPython 3.12 environment above.

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

The archived **core** run recorded CPython **3.11.9**, NumPy **2.4.6**, and PyTorch **2.5.1+cu121**. To use those versions, create a separate 3.11.9 environment, install `requirements-core-cuda.txt` and the same CUDA wheel, then run `simulate` with that interpreter. The original SciPy version was not recorded. The core file pins a release that supports Python 3.11. See the two-environment recipe below.

The checkout contains the data. `python -m pip install --no-deps -e .` adds the `cd1noise` console command in a provisioned environment. A non-editable installation needs explicit `--data` and `--analyses` paths to the downloaded archives.

## Reproducing the paper

The main CLI writes under `output/` by default. Use `--out DIR` to select another output directory. `paper`, `figures`, and `numbers` read the shipped data by default. With a custom `--data DIR`, those commands look for analyses in `DIR/analyses` unless you provide `--analyses` explicitly. `all` uses the data generated for that run. Run `python reproduce.py <command> --help` for options.

| command | what it does | time |
|---|---|---|
| `python reproduce.py paper` | quick checks, numerical report, **all 19 figures**, and `manifest.json` from `data/` | ~45 s (CPU) |
| `python reproduce.py figures` | **all 19 figures** (`--only fig01,kl_cuts` for a subset) → `output/figures/` | ~30 s (CPU) |
| `python reproduce.py numbers` | quoted numbers → `output/numbers/numbers.md` and `.json` | ~10 s (CPU) |
| `python reproduce.py checks` | full theory checks (finite differences + Monte Carlo Eq. `be-growth`) | ~20 s (CPU) |
| `python reproduce.py list` | list core simulation experiments and GPU runtimes | – |
| `python reproduce.py simulate EXP …` | re-run core archive experiments → `output/data/` | see below |
| `python reproduce.py compare` | compare all reference artifacts with `output/data/` and return a failing status on differences | seconds |
| `python reproduce.py all --device cuda` | generate core and supplementary data and render figures from those inputs, with optional `--verify` | ~6–7 h (GPU) |
| `python run_cpu_analyses.py [--figs]` | recompute CPU analyses into `output/data/analyses/` (or `--figs` only) | ~2 min / ~15 s (CPU) |
| `python run_equilibrium_and_controls.py all \| figures` | re-run equilibrium/control GPU campaign into `output/data/analyses/` (or `figures` only) | ~1.5 h (GPU) / ~10 s |
| `python run_diagnostics.py [--figs]` | compute diagnostics from generated core and analysis inputs, or render with `--figs` | ~6 min (GPU) / ~5 s |

### Figures

`python reproduce.py figures` and `python reproduce.py paper` write a PDF and PNG for each figure in `output/figures/`. The manuscript uses the PDF files.

| Fig. | key (`--only`) | stem | content | data source |
|---|---|---|---|---|
| 1 | `fig01` | `threshold_floor` | spike power near λ_c (`B = 32`); static scale \|δ_eff\| at λ_c vs κ | `data/archive/` (`cuts`) |
| 2 | `fig02` | `learnability_heatmaps_as_ne` | AS/NE phase diagrams and zoomed δ ≈ 0 empirical crossover fits | `data/archive/`, `data/analyses/` |
| 3 | `fig03` | `learnability_curves_as_ne` | AS/NE learnability along four cuts, ℓ_trunc, ℓ_mean | `data/archive/` (`cuts`) |
| 4 | `fig04` | `kl_cuts` | AS/NE one-step ℓ vs equilibrium ℓ_eq and exact D_KL along four cuts | `data/analyses/` (`kl_cuts_*`) |
| 5 | `fig05` | `kl_phase_diagrams` | AS/NE normalized KL reduction η_KL phase diagrams with η_KL = 0 | `data/analyses/` (`kl_phase_grid_*`) |
| 6 | `fig06` | `size_scans_as_ne` | AS/NE finite-size scans (N_h, N_v, proportional, fixed κ N_v) | `data/archive/` (`sizes`, `cuts`) |
| 7 | `fig07` | `bc_lyapunov` | BE spike growth rate γ vs 1D and full 12×12 linearized γ_full | `data/archive/`, `data/analyses/` |
| 8 | `fig08` | `be_amplitude_dist` | BE stationary amplitude histograms p_BE(α) and ⟨α⟩ vs γ | `data/analyses/` (`be_amplitude_dist_nv12_nh6.json`, `diagnostics.json`) |
| 9 | `fig09` | `learnability_be` | BE phase diagram with λ_s, λ_s^full, wedge inset, and four cuts | `data/archive/`, `data/analyses/` |
| 10 | `fig10` | `size_scans_be` | BE finite-size scans (N_h, N_v, proportional, fixed κ N_v) | `data/archive/` (`sizes`, `cuts`) |
| 11 | `fig11` | `cd1_vs_ml_scaling` | App. A exact 12×6 enumeration of ‖F_CD − F_ML‖_F = O(‖W‖⁵) | `data/analyses/` (`cd1_vs_ml_scaling.json`) |
| 12 | `fig12` | `cd1_cd2_trained` | App. A trained-weight ‖F_CDk − F_ML‖_F for CD-1 vs CD-2 (B = 8, 2) | `data/analyses/` (`diagnostics.json`) |
| 13 | `fig13` | `app_additive_kl_size` | App. E.1 crossover window sensitivity, collapse residuals & KL map | `data/analyses/` |
| 14 | `fig14` | `app_be_threshold_checks` | App. E.1 BE thresholds, N_v = 96 instability, 1/N_v scaling & locking | `data/analyses/` (`diagnostics.json`) |
| 15 | `fig15` | `stationarity` | App. E.2 relaxation traces, half-window comparisons, z-scores | `data/archive/` (`traces`) |
| 16 | `fig16` | `be_long_relaxation` | App. E.2 extended t = 3000 near-threshold BE relaxation checks | `data/analyses/` (`diagnostics.json`) |
| 17 | `fig17` | `kappa_test` | App. E.3 learnability at fixed κ for ε = 0.01, 0.02, 0.04 | `data/archive/` (`kappa_test`, `cuts`) |
| 18 | `fig18` | `constant_noise` | App. E.4 constant-noise and spike-only controls | `data/archive/` (`constant_noise`, `cuts`) |
| 19 | `fig19` | `robustness_controls` | App. E.5 trained biases, uncentered {0,1} BE, and ρ_W = 0.05 controls | `data/analyses/` (`ctrl_*`) |

The plotting code evaluates the analytic curves in `theory.py`. The empirical crossover markers in Figs. 2(c,d) and 13(a,b) use weighted three-parameter Hartree fits to `P_u`.

### Numbers quoted in the text

`python reproduce.py numbers` writes into `output/numbers/`:
* `numbers.md`: a table listing selected numerical results, their sections,
  the quoted value, and the recomputed value;
* `numbers.json`: the same in machine-readable form;
* `summary_*.json`: detailed summaries (phase-grid smoothing, additive-noise band, BE growth
  rates, κ test, stationarity, constant-noise controls, threshold-rate exponents).

### Checks of the theory

`python reproduce.py checks` compares the following coefficients with exact enumeration of the 12 × 6 machine (Appendix E.1).

* unlearned noise variances Γ₀, Γ_t of AS, NE, and BE (to machine precision);
* cubic couplings g_s, g_c, χ₁, χ₂;
* BE noise coefficients V_uu, V_tu;
* dressed transverse rate coefficients K and 1 − N_vλ_t − K;
* BE cubic renormalization bracket (`4.630` analytic vs. `4.634` central finite differences).

The report lists finite-difference estimates at the evaluated step sizes. The command checks the deterministic results against tolerances and reports Monte Carlo estimates of the BE radial drift in Eq. `(be-growth)` in full mode. Use `checks --quick` for the deterministic checks alone.

### Simulations

Core archive simulations (`python reproduce.py simulate <exp>`, protocols and seeds in
`src/cd1noise/experiments.py`):

| experiment | content | used for | GPU time* |
|---|---|---|---|
| `cuts` | 25 mode strengths × 9 minibatch sizes × 3 estimators, 16 machines each | Figs. 1, 3, 9(b–e), 17, 18; App. E | 30 min |
| `phase_grid` | 73 × 16 grid × 3 estimators, one CSV row per machine | Figs. 2, 9(a); App. E.1–E.2 | 70 min |
| `sizes` | N_h, N_v, proportional, and fixed-κN_v size scans | Figs. 6, 10, 13(c), 14(b) | 2 h |
| `kappa_test` | ε = 0.01, 0.04 at fixed κ = 2.5×10⁻³ and 10⁻² | Fig. 17; App. E.3 | 10 min |
| `traces` | full time traces of the 27 cut runs (same seeds) | Fig. 15; App. E.2 | 25 min |
| `constant_noise` | large-batch drift with constant noise Γ^WW(0)/B; spike-only variant | Fig. 18; App. E.4 | 40 min |
| `lyapunov` | BE growth rates from σ₀ = 10⁻⁶, 64 machines per point | Fig. 7; Sec. 6.1 | 5 min |
| `lyapunov_controls` | spike-only, aligned, and isotropic controls (B = 1, 2, 4) | Sec. 6.1; App. E.1 | 2 min |
| `spike_sector` | quartic Metropolis and cubic Langevin checks at λ_c | App. E.4 | 3 min |

*Reference timings on an NVIDIA RTX 2060 (PyTorch 2.5.1, CUDA 12.1). Peak RAM and VRAM were not recorded. On CPU, use a reduced fixture to verify the training code.*

```bash
python reproduce.py simulate cuts lyapunov --device cuda
python reproduce.py simulate phase_grid --device cuda --dependencies data/archive
python reproduce.py figures --data output/data --analyses output/data/analyses
python reproduce.py numbers --data output/data --analyses output/data/analyses
```

`phase_grid` requires cut inputs, and `lyapunov_controls` requires the growth-rate run. The default source is the simulation output directory. `--dependencies` explicitly selects a separate prerequisite directory. The generated phase-grid JSONL records the hashes of its cut inputs. `--resume` reuses completed simulation batches after checking their run signatures and artifact hashes.

To use different Python versions for the core and supplementary campaigns, run these commands with the indicated environments:

```bash
# CPython 3.11.9 with requirements-core-cuda.txt and the CUDA wheel
python reproduce.py simulate all --device cuda --out rerun
# CPython 3.12.10 with requirements.txt and the CUDA wheel
python reproduce.py all --from-core rerun/data --device cuda --out rerun
```

The second command writes the supplementary data into `rerun/data/analyses/`, then uses both generated directories for numbers and figures. The manifest records the selected inputs and figure hashes. To render single stages use `run_cpu_analyses.py`, `run_equilibrium_and_controls.py`, or `run_diagnostics.py` and their `--help` output.

Reference protocol (Appendix E.1): 12 × 6 centered RBM with ε = 0.02, ρ_W = 0.20 (λ_c = 1.20),
frozen zero biases, initial weights σ₀ = 0.01, 3 × 10⁴ steps (t = 600), observables measured
every 250 steps over the final 10⁴ steps (2048 fresh data draws per evaluation of ℓ), 16
independent machines per point in single precision.

### Comparing regenerated data with the archive

```bash
python reproduce.py compare --data output/data
python reproduce.py compare --data output/data/analyses --reference data/analyses
```

`compare` checks the reference file inventory, schema, keyed observations, and stable provenance fields. By default, compared values must match exactly. For a comparison with justified numerical tolerances, specify `--atol` and `--rtol`. Cross-device stochastic agreement requires a separate statistical assessment. `all --verify` runs both comparisons after rendering.

## Using the package

```python
import sys; sys.path.insert(0, "src")          # not needed after `pip install -e .`
from cd1noise import theory, checks, simulation, config
from cd1noise.archive import Archive

c = theory.couplings(1.22)                      # g_s, g_c, chi1, chi2, K, Lambda_H, V_uu, ...
lam_s = theory.be_threshold(kappa=0.01)         # delayed BE threshold, Eq. (be-threshold)
state = theory.additive_state(1.25, 0.01, "NE") # Hartree state and ell_trunc, Sec. 5.2
ell_mean = theory.deterministic_learnability(1.5)

checks.cubic_couplings_fd(1.22, step=0.015)     # enumeration vs theory

cfg = simulation.RunConfig(estimator="NE", n_visible=8, n_hidden=4, lambdas=[1.1, 1.5],
                           replicas=3, eps=0.02, batch=4, steps=400, window=200,
                           eval_every=50, n_rec=128, seed=5)
per_machine = simulation.train(cfg, device="cpu")
assert per_machine["ell"].shape == (2, 3)
assert per_machine["n_eval"] == 4
arc = Archive()                                  # archived results
d = arc.cut("NE", 32)                            # one cut run (dict, see data/README.md)
```

The training example needs PyTorch and uses the same small protocol as the CPU test suite. Core math and simulation docstrings identify relevant paper equations where applicable.

## Notation: paper and code

| paper | code |
|---|---|
| AS, NE, BE | archive keys `AS`, `FC`, `BC` (`config.LABEL`); functions accept both |
| N_v, N_h, ε, ρ_W, λ_c, κ = ε/B | `N_V`, `N_H`, `EPS`, `RHO`, `LAMBDA_C`, `kappa` |
| λ_u, λ_t, δ = λ_u − λ_c, μ_t | `lam`, `lam_t`, `delta`, `mu_t` |
| g_s, g_c, χ₁, χ₂, K = χ₁ + (N_h − 1)χ₂ | `g_s`, `g_c`, `chi1`, `chi2`, `K` |
| Λ_H = 3g_s + (N_h − 1)g_c (Hartree stiffness) | `Lambda_H` |
| Λ₃ = g_s + (N_h − 1)g_c (cubic restoring coefficient) | `Lambda_3` |
| V_uu, V_tu | `V_uu`, `V_tu` (archive files: `v2` for V_uu) |
| Γ₀, Γ_t, T_u, T_t | `noise_variances`, `temperatures` |
| σ_⊥² | `s2` |
| P_u, P_t, ℓ, ℓ_eq, D_KL, η_KL | `Pu`, `Pt`, `ell`, `ell_eq`, `kl`, `kl_rel` |
| ℓ_trunc, ℓ_trunc^BE, ℓ_mean | `additive_state(...)["ell"]`, `be_state(...)["ell"]`, `deterministic_learnability` |
| γ (Lyapunov exponent), λ_s, λ_s^full | `lyapunov_exponent`, `be_threshold`, `lambda_s_full` |
| λ_T(κ), half-width √(Λ_H T_u) | `band` |
| symmetric configuration, amplitude drift φ(α) | `SymmetricConfiguration`, `.phi` |

## Data

The archived data comprise 198 files (64.3 MiB) in two directories.

* `data/archive/` (148 files, 44.8 MiB) contains core phase diagrams, cuts, size scans, traces, κ-test,
  constant-noise controls, and BE Lyapunov runs.
* `data/analyses/` (50 files, 19.5 MiB) contains exact 12 × 6 equilibrium KL/ℓ_eq cuts and phase grids,
  BE amplitude distributions, robustness controls (trained biases, uncentered {0,1} BE, ρ_W = 0.05),
  full-space BE Lyapunov curves/thresholds, O(‖W‖⁵) enumeration, crossover fits, bootstrap slopes,
  and `diagnostics.json` (Appendix A and E diagnostic verification suite).

Every file format is documented in [`data/README.md`](data/README.md).

## Tests

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pytest==8.3.3
python -m pytest
```

The test suite verifies the quoted couplings, data moments, Hartree limits, isotropy limit,
BE threshold, deterministic learnability onset, exact 6.6% quartic Gibbs offset, exact
enumeration on a 6 × 3 machine (equal mean drift, Γ_AS − Γ_NE ⪰ 0, zero BE weight noise at
W = 0, finite-difference couplings), PyTorch simulator invariants, archive completeness across
`data/archive/` and `data/analyses/`, figure generation, and `paper_numbers`.

## Reproducibility notes

* **Seeds and draw order.** Core seeds are in `experiments.py`, with additional seeds in `cpu_analyses.py`, `equilibrium_and_controls.py`, and `diagnostics.py`. Measurements consume the training generator in the published protocol. Preserve measurement cadence, reconstruction count, machine ordering, and tensor shapes when comparing seeded runs.
* **Device and tolerances.** CPU checks cover representative runs and the archive rendering workflow. The full CUDA campaigns need their reference hardware and software settings for a bitwise comparison. Eigensolver rounding can affect overlap `ov`. The output manifest records the selected inputs, source hash, and numerical backend settings when running simulations.
* **Figure exports.** Use the pinned CPU environment to reproduce the manuscript PDFs. PDF creation timestamps are generated at export.
* **Centered units.** The main results apply to ±1 (centered) units with zero biases;
  robustness to trained biases, uncentered {0,1} units, and smaller weight decay is tested
  in Appendix E.5 (`fig19`).

## Citation

Please cite the article and the software when using this code or data. Citation metadata are available in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{natzuka_cd1noise_2026,
  author  = {Natzuka Junior, Sidney},
  title   = {cd1noise: code and data for "Noise Effects of CD-1 Training near the
             Mode-Learning Transition in Restricted Boltzmann Machines"},
  version = {1.0.0},
  year    = {2026}
}
```

## License and acknowledgments

The code and archived data are released under the MIT license (`LICENSE`).

This work was supported by the Coordenação de Aperfeiçoamento de Pessoal de Nível
Superior – Brasil (CAPES), Finance Code 001, Grant No. 88887.142182/2025-00.
