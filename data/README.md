# Archived simulation results

The `data/` directory holds the paper's archived numerical outputs (198 files, 64.3 MiB).

* `data/archive/` holds 148 files (44.8 MiB) covering core training runs, phase diagrams, size scans,
  time traces, κ-test, constant-noise controls, and BE Lyapunov runs (PyTorch 2.5.1 / CUDA 12.1,
  Python 3.11.9, NumPy 2.4.6, NVIDIA RTX 2060).
* `data/analyses/` holds 50 files (19.5 MiB) covering exact 12 × 6 equilibrium KL/ℓ_eq cuts and phase
  grids, BE stationary amplitude distributions, robustness controls (trained biases, uncentered
  {0,1} BE, ρ_W = 0.05), full-space BE Lyapunov curves/crossings, exact O(‖W‖⁵) CD-1 vs. ML
  enumeration, empirical crossover fits, threshold-exponent bootstraps, and `diagnostics.json`
  (Appendix A and E diagnostic verification suite; PyTorch 2.5.1 / CUDA 12.1, Python 3.12.10,
  NumPy 2.5.5, NVIDIA RTX 2060).

Regeneration writes to `output/data/` by default. `reproduce.py all` uses the selected core data and generated analyses, then records input and figure hashes in `output/manifest.json`. Resumable batches record their run signature and content hash under `.completed/`.

## Naming conventions

* **Estimators.** File names keep the internal estimator keys:
  * `AS`: all sampled (**AS**);
  * `FC`: negative expected (**NE**, final conditioned);
  * `BC`: both expected (**BE**, both conditioned).

  `cd1noise.config.LABEL` maps them to the paper's labels (`AS`, `NE`, `BE`).
* **Size and minibatch.** `nv{N_v}_nh{N_h}` gives layer sizes and `B{B}` the minibatch size.
  The learning rate is ε = 0.02 unless noted in the filename, so κ = 0.02/B.
* **The `heatmap` prefix.** Identifies the 25-point cut runs used in Figs. 1, 3,
  9(b–e), 17, and 18.

## 1. Core archive (`data/archive/`, 148 files, 44.8 MiB)

| files | experiment | content |
|---|---|---|
| `heatmap_{est}_B{B}_nv12_nh6.json` (27) | `cuts` | 25 mode strengths λ_u = 1.02, 1.05, …, 1.74 × 16 machines, B = 1, 2, 4, …, 256 |
| `phase_grid_{est}_nv12_nh6.csv` (3) | `phase_grid` | one row per machine: 73 mode strengths (step 0.01) × 16 minibatch sizes × 16 machines |
| `phase_grid_runs_{est}.jsonl` (3) | `phase_grid` | provenance log of the 16 phase-grid runs per estimator: seed, runtime, environment |
| `sizes_{est}_B{B}_nv{nv}_nh{nh}.json` (54) | `sizes` | four size scans of Figs. 6 and 10 (the 12 × 6, B = 8 point is read from `cuts`) |
| `kappatest_eps{eps}_{est}_B{B}_nv12_nh6.json` (12) | `kappa_test` | ε = 0.01 and 0.04 at κ = 2.5×10⁻³ and 10⁻² (Fig. 17, App. E.3) |
| `traces_{est}_B{B}_nv12_nh6.json` (27) | `traces` | time traces of the cut runs, same seeds (Fig. 15, App. E.2) |
| `constnoise_{est}_B{B}_nv{nv}_nh6.json` (9) | `constant_noise` | large-batch drift with constant noise Γ^WW(0)/B (Fig. 18, App. E.4) |
| `constnoise_spike_{est}_B{B}_nv{nv}_nh6.json` (9) | `constant_noise` | same with transverse weights held at zero, W = u xᵀ |
| `lyapunov_bc_nv12_nh6.json` (1) | `lyapunov` | BE growth rates of Fig. 7 (64 machines per point) |
| `lyapunov_bc_maxPu_nv12_nh6.json` (1) | `lyapunov` | largest final P_u per B in the BE Lyapunov runs |
| `lyapunov_bc_controls_nv12_nh6.json` (1) | `lyapunov_controls` | spike-only, aligned, and isotropic controls at B = 1, 2, 4 (Sec. 6.1, App. E.1) |
| `cubic_langevin_lamc_nv12_nh6.json` (1) | `spike_sector` | quartic Metropolis and cubic Langevin checks at λ_c (App. E.4) |

The `nv96` constant-noise files (AS, B = 8) are auxiliary large-N_v transverse-attenuation checks
not plotted in a figure.

## 2. Equilibrium, control, and diagnostic analyses (`data/analyses/`, 50 files, 19.5 MiB)

| files | producer | content |
|---|---|---|
| `be_full_lyapunov_nv12.json` (1) | `run_cpu_analyses.py` | full 12 × 12 linearized BE Lyapunov curves & exact zero-crossings λ_s^full (Figs. 7, 9, 14) |
| `cd1_vs_ml_scaling.json` (1) | `run_cpu_analyses.py` | exact 12 × 6 enumeration of ‖F_CD − F_ML‖_F = O(‖W‖⁵) (Fig. 11, App. A) |
| `empirical_crossover.json` (1) | `run_cpu_analyses.py` | weighted 3-parameter Hartree fits to phase-grid P_u(λ_u) (Fig. 2(c,d)) |
| `threshold_exponents_bootstrap.json` (1) | `run_cpu_analyses.py` | replica-bootstrap slopes & SEs for Fig. 1(b) (App. E.1) |
| `kl_cuts_{est}_B{B}_nv12_nh6.json` (27) | `run_equilibrium_and_controls.py kl_cuts` | exact 12 × 6 ℓ_eq, D_KL, η_KL alongside ℓ, P_u, P_t on the 25-point cuts (Fig. 4) |
| `kl_phase_grid_{est}_nv12_nh6.csv` (3) | `run_equilibrium_and_controls.py kl_phase_grid` | exact 12 × 6 ℓ_eq, D_KL, η_KL across the full 73 × 16 × 16 phase diagrams (Figs. 5, 13(d)) |
| `be_amplitude_dist_nv12_nh6.json` (1) | `run_equilibrium_and_controls.py be_amplitude` | stationary BE spike-amplitude samples and ⟨α⟩ vs. γ at B = 32, 8, 2 (Fig. 8) |
| `ctrl_trained_biases_{est}_B{B}_nv12_nh6.json` (6) | `run_equilibrium_and_controls.py controls` | trained visible/hidden bias controls at B = 8, 2 (Fig. 19(a), App. E.5) |
| `ctrl_uncentered01_BE_kappa*_nv12_nh6.json` (2) | `run_equilibrium_and_controls.py controls` | uncentered {0,1} BE positive controls at κ = 2.5×10⁻³, 6.25×10⁻⁴ (Fig. 19(b), App. E.5) |
| `ctrl_rho0p05_{est}_B{B}_nv12_nh6.json` (6) | `run_equilibrium_and_controls.py controls` | smaller weight-decay controls ρ_W = 0.05 at B = 32, 8 (Fig. 19(c), App. E.5) |
| `diagnostics.json` (1) | `run_diagnostics.py` | Appendix A & E diagnostic checks powering Figs. 8(a) SE bands, 12, 13, 14, and 16 |

## File formats

### Training runs (`heatmap_*`, `sizes_*`, `kappatest_*`, `constnoise*`, `kl_cuts_*`, `ctrl_trained_biases_*`, `ctrl_rho0p05_*`)

A JSON object containing:

| field | meaning |
|---|---|
| `config` | protocol (`cd1noise.simulation.RunConfig`): `estimator`, `n_visible`, `n_hidden`, `lambdas`, `replicas`, `eps`, `batch`, `rho`, `steps`, `window`, `eval_every`, `n_rec`, `sigma0`, `seed`, `dtype` |
| `lambdas` | mode strengths λ_u |
| `n_eval` | evaluations in the averaging window (40) |
| `Pu`, `Pt`, `coh`, `ov`, `top`, `ell`, `tau`, `excess` | replica means per λ_u of window averages (`kl_cuts_*` and `ctrl_*` also include `ell_eq`, `kl`, `kl_unif`, `kl_rel`) |
| `<obs>_se`, `<obs>_rep` | standard error across replicas and per-replica matrix `(n_lambdas, replicas)` |
| `Pu_half0`, `Pu_half1`, `ell_half0`, `ell_half1` | replica means over the first and second half of the window (not in `constnoise*`) |
| `runtime_s`, `environment` | wall time and hardware/software environment |
| `scan` | `sizes_*` only: scan letter A–D |
| `drift_batch`, `spike_only` | `constnoise*` only |

In the `ctrl_trained_biases_*` reference files, zero-valued `ov`, `top`, and `tau` fields indicate unavailable measurements. The comparator excludes those values. The uncentered-control files record their binary-spin protocol together with window means and standard errors for `ell`, `Pu`, and `Pt`. A one-replica run writes `null` for an undefined standard error.

Key observables: `Pu` = uᵀWWᵀu; `Pt` = ‖W_⊥‖_F²/(N_v − 1); `excess` = uᵀC⁽¹⁾u − 1 (2048 fresh
draws per evaluation); `ell` = `excess`/(λ_u − 1); `ell_eq` = equilibrium learnability;
`kl` = D_KL(p_data ‖ p_Θ) in nats; `kl_rel` = η_KL = 1 − D_KL/D_KL(p_data ‖ p_unif).

### Phase-grid tables (`phase_grid_*.csv`, `kl_phase_grid_*.csv`)

One row per machine: `estimator`, `label`, protocol columns, `kappa`, `seed`, `replica`,
`lam_u`, window averages of the observables (`phase_grid_*.csv` also records an archived
source tag and window halves `Pu_half0`/`Pu_half1`/`ell_half0`/`ell_half1`;
`kl_phase_grid_*.csv` adds exact `ell_eq`, `kl`, `kl_unif`, `kl_rel`).

The core phase-grid JSONL has one entry per minibatch size, with the estimator, seed, replica count, mode strengths, protocol, runtime, and environment. Regenerated logs record the cut-input hashes. Imported cut rows in the core CSV have empty window-half fields.

### Traces (`traces_*`)

In the BE reference traces, `NaN` marks undefined entries in `Pu_block_norm_mean`, `Pu_block_norm_se`, and `Pu_tau_int_t`. Simulation outputs use JSON `null` for undefined entries. The archive reader interprets both encodings as missing in those fields.

Traces store the run configuration, `t_pu`, `Pu_trace_mean`, and `Pu_trace_se` every 50 steps, and `t_eval`, `ell_trace_mean`, and `ell_trace_se` every 250 steps. Derived fields include 20-time-unit block averages, per-replica half-window differences, and integrated autocorrelation times `Pu_tau_int_t`. Where a corresponding cut input is available, `max_abs_diff_vs_archive` reports the maximum absolute differences in window-average `ell` and `Pu`.

### BE growth rates (`lyapunov_bc_*`)

* `lyapunov_bc_nv12_nh6.json`: list of rows (`B`, `kappa`, `lam`, `delta`, `gamma`, `gamma_se`,
  `gamma_det`, `v2` = V_uu, `gamma_pred`), where `gamma` is the slope of ⟨ln P_u⟩/2 over
  t ∈ [10, 80]. Fig. 7 plots Eq. `(lyapunov)` without the O(ε) term (< 2×10⁻⁴).
* `lyapunov_bc_controls_nv12_nh6.json`: keys `{spike,aligned,iso}_B{1,2,4}` comparing
  spike-only, aligned, and isotropic initializations against archived Fig. 7 rates.
