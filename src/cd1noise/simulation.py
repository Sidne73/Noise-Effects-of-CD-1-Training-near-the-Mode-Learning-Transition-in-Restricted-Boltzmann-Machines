"""Vectorized CD-1 training of many spin RBMs at once (PyTorch, GPU or CPU).

Every machine of a batch is an independent run with its own mode strength lambda_u and its
own replica index; all machines share the architecture, the estimator, the learning rate
eps, the minibatch size B and the weight decay rho.  The biases are held at zero, which is
exact along the noiseless trajectory for the spin-flip-symmetric latent-spike data.

Estimators (Eq. (estimator-variants); archive keys in parentheses):

    AS   (AS)  g = v0 h0^T    - v1 h1^T
    NE   (FC)  g = v0 h0^T    - v1 t(v1)^T
    BE   (BC)  g = v0 t(v0)^T - v1 t(v1)^T          t(v) = tanh(W^T v)

In all three the reconstruction v1 is drawn from the sampled h0, so they share the mean
update and differ only in their covariance.

Reproducibility. Each run uses an explicitly seeded ``torch.Generator``. Measurements in
the averaging window consume the same generator as training. The PyTorch build, device,
grouping of machines, and measurement schedule are part of the archived protocol. The
archived runs used PyTorch 2.5.1, CUDA 12.1, and an NVIDIA RTX 2060.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real

import numpy as np
import torch

from . import config

#: Observables returned by :func:`measure`, in the order of the archive.
OBSERVABLES = ("Pu", "Pt", "coh", "ov", "top", "ell", "tau", "excess")


def default_device() -> str:
    """"cuda" when a GPU is available, otherwise "cpu"."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class RunConfig:
    """Protocol of one batch of machines. ``experiments.reference_config`` selects archive settings."""

    estimator: str                     # archive key: "AS", "FC" (NE) or "BC" (BE)
    n_visible: int
    n_hidden: int
    lambdas: list                      # mode strengths; every one gets ``replicas`` machines
    replicas: int
    eps: float
    batch: int
    rho: float = config.RHO
    steps: int = config.STEPS
    window: int = config.WINDOW
    eval_every: int = config.EVAL_EVERY
    n_rec: int = 4_096                 # the archived runs set this to config.N_REC = 2048
    sigma0: float = config.SIGMA0
    seed: int = 0
    dtype: str = "float32"
    extra: dict = field(default_factory=dict)

    def validate(self) -> str:
        """Check an observable-producing training run and return its canonical estimator key."""
        for name, minimum in (("n_visible", 2), ("n_hidden", 1), ("replicas", 1), ("batch", 1),
                              ("steps", 1), ("window", 1), ("eval_every", 1), ("n_rec", 1)):
            _check_integer(name, getattr(self, name), minimum)
        if self.window > self.steps:
            raise ValueError("window must be at most steps")
        _check_real("eps", self.eps, positive=True)
        _check_real("rho", self.rho)
        _check_real("sigma0", self.sigma0)
        _check_seed(self.seed)
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        # If lambda rounds to 1 in the simulation dtype, ell and tau are also undefined.
        lower = 1.0 + torch.finfo(getattr(torch, self.dtype)).eps / 2
        if not len(self.lambdas) or not all(isinstance(lam, Real) and lower < lam <= self.n_visible
                                          for lam in self.lambdas):
            raise ValueError(f"lambdas must be nonempty and lie in (1, n_visible], distinct from 1 in {self.dtype}")
        if not isinstance(self.estimator, str):
            raise ValueError("estimator must be AS, NE (FC), or BE (BC)")
        return config.to_key(self.estimator)


def _check_integer(name: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _check_real(name: str, value: float, *, positive: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        bound = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {bound}")


def _check_seed(seed: int) -> None:
    _check_integer("seed", seed, -(2**63))
    if seed >= 2**64:
        raise ValueError("seed must be less than 2**64")


# ---------------------------------------------------------------------------
# Sampling and the CD-1 update
# ---------------------------------------------------------------------------
def sample_spins(prob_plus: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """+-1 spins with P(+1) = prob_plus (one uniform draw per spin)."""
    r = torch.rand(prob_plus.shape, generator=gen, device=prob_plus.device, dtype=prob_plus.dtype)
    return torch.where(r < prob_plus, 1.0, -1.0).to(prob_plus.dtype)


def sample_data(m0: torch.Tensor, size: int, nv: int, gen: torch.Generator):
    """Latent-spike data for every machine: s = +-1, then v_i iid with E[v_i | s] = m0 s.

    ``m0`` has shape (M,); returns v of shape (M, size, nv) and s of shape (M, size, 1).
    """
    m = m0.shape[0]
    s = sample_spins(torch.full((m, size, 1), 0.5, device=m0.device, dtype=m0.dtype), gen)
    v = sample_spins(0.5 * (1.0 + m0[:, None, None] * s).expand(m, size, nv), gen)
    return v, s


def cd1_update(w: torch.Tensor, v0: torch.Tensor, estimator: str, gen: torch.Generator):
    """Minibatch mean of the single-path weight increment g of one estimator.

    ``w`` has shape (M, nv, nh) and ``v0`` (M, B, nv); the result has the shape of ``w``.
    """
    if (w.ndim != 3 or v0.ndim != 3 or w.shape[0] != v0.shape[0]
            or w.shape[1] != v0.shape[2] or v0.shape[1] == 0):
        raise ValueError("expected w=(M, nv, nh) and v0=(M, B, nv) with the same M and nv and B > 0")
    if estimator not in config.ESTIMATORS:
        estimator = config.to_key(estimator)
    b = v0.shape[1]
    t0 = torch.tanh(v0 @ w)                                         # t(v0), (M, B, nh)
    h0 = sample_spins(0.5 * (1.0 + t0), gen)
    v1 = sample_spins(0.5 * (1.0 + torch.tanh(h0 @ w.transpose(1, 2))), gen)
    t1 = torch.tanh(v1 @ w)
    if estimator == "AS":
        pos, neg = h0, sample_spins(0.5 * (1.0 + t1), gen)
    elif estimator == "FC":
        pos, neg = h0, t1
    else:
        pos, neg = t0, t1
    return (v0.transpose(1, 2) @ pos - v1.transpose(1, 2) @ neg) / b


def _weight_observables(w: torch.Tensor, u: torch.Tensor) -> dict[str, torch.Tensor]:
    _, nv, nh = w.shape
    x = torch.einsum("i,mia->ma", u, w)
    pu = (x * x).sum(1)
    total = (w * w).sum((1, 2))
    pt = (total - pu) / (nv - 1)
    coh = nh * x.mean(1) ** 2
    # Below the BE threshold W decays to ~0 and W W^T becomes numerically degenerate:
    # regularize in float64 and fall back to the CPU solver if needed.
    gram = (w @ w.transpose(1, 2)).double()
    gram = gram + 1e-30 * torch.eye(nv, device=w.device, dtype=torch.float64)
    try:
        evals, evecs = torch.linalg.eigh(gram)
    except RuntimeError:
        if w.device.type == "cpu":
            raise
        warnings.warn("Device eigensolver failed. Retrying on CPU.", RuntimeWarning, stacklevel=2)
        evals, evecs = torch.linalg.eigh(gram.cpu())
        evals, evecs = evals.to(w.device), evecs.to(w.device)
    ov = ((evecs[:, :, -1] @ u.double()) ** 2).to(w.dtype)
    top = evals[:, -1].to(w.dtype)
    return {"Pu": pu, "Pt": pt, "coh": coh, "ov": ov, "top": top}


@torch.no_grad()
def measure(w: torch.Tensor, m0: torch.Tensor, lam: torch.Tensor, n_rec: int,
            gen: torch.Generator, chunk: int = 1024) -> dict[str, torch.Tensor]:
    """Observables of the current weights of every machine.

    ``Pu``      spike power u^T W W^T u, Eq. (Pu-Pt)
    ``Pt``      transverse power per mode, Eq. (Pu-Pt)
    ``coh``     N_h (mean_a x_a)^2, the hidden-uniform part of Pu
    ``ov``      squared overlap of the top eigenvector of W W^T with u
    ``top``     top eigenvalue of W W^T
    ``excess``  u^T C^(1) u - 1, from ``n_rec`` fresh data draws, Eq. (ell-estimator)
    ``ell``     learnability, excess / (lambda_u - 1), Eq. (ell)
    ``tau``     E[s u.v1] / E[s u.v0], signed reproduction of the latent sign

    The estimator of Eq. (ell-estimator) replaces the final draw of v1 by its conditional
    second moment (same mean, smaller variance). At isotropy, ell and tau are undefined
    and returned as NaN. Training configurations that report these ratios require lambda > 1.
    """
    _check_integer("n_rec", n_rec, 1)
    _check_integer("chunk", chunk, 1)
    if (w.ndim != 3 or w.shape[1] < 2 or w.shape[2] == 0 or m0.shape != (w.shape[0],)
            or lam.shape != m0.shape):
        raise ValueError("expected w=(M, nv, nh), m0=(M,), lambda=(M,), nv >= 2 and nh >= 1")
    m, nv, _ = w.shape
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=w.device, dtype=w.dtype)
    powers = _weight_observables(w, u)
    sq = torch.zeros(m, device=w.device, dtype=w.dtype)
    sx = torch.zeros(m, device=w.device, dtype=w.dtype)
    done = 0
    while done < n_rec:
        n = min(chunk, n_rec - done)
        v0, s = sample_data(m0, n, nv, gen)
        h0 = sample_spins(0.5 * (1.0 + torch.tanh(v0 @ w)), gen)
        tau = torch.tanh(h0 @ w.transpose(1, 2))                    # tau(h0), (M, n, nv)
        ut = tau @ u
        sq += (ut * ut - (tau * tau).sum(2) / nv).sum(1)
        sx += (s[..., 0] * ut).sum(1)
        done += n
    excess = sq / n_rec
    ell = (excess / (lam - 1.0)).masked_fill(lam == 1.0, torch.nan)
    signed_reproduction = ((sx / n_rec) / (m0 * math.sqrt(nv))).masked_fill(m0 == 0, torch.nan)
    return {**powers,
            "ell": ell, "tau": signed_reproduction,
            "excess": excess}


def _machines(cfg: RunConfig, device: str):
    """Validate the run and prepare the generator and per-machine settings."""
    estimator = cfg.validate()
    dt = getattr(torch, cfg.dtype)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(cfg.seed))
    lams = torch.tensor(cfg.lambdas, device=device, dtype=dt)
    lam_m = lams.repeat_interleave(cfg.replicas)
    m0 = torch.sqrt(torch.clamp((lam_m - 1.0) / (cfg.n_visible - 1.0), min=0.0))
    return gen, dt, lam_m, m0, estimator


def _window_averages(acc, count: int, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    if count < 1:
        raise ValueError("the evaluation window contains no samples")
    averages = {key: (value / count).reshape(shape).cpu().numpy() for key, value in acc.items()}
    for key, values in averages.items():
        if not np.isfinite(values).all():
            raise FloatingPointError(f"nonfinite {key} in evaluation window")
    return averages


def _replica_se(values: np.ndarray, axis: int) -> np.ndarray:
    count = values.shape[axis]
    if count == 1:
        shape = values.shape[:axis] + values.shape[axis + 1:]
        return np.full(shape, np.nan)
    return values.std(axis, ddof=1) / np.sqrt(count)


def _nullable(values: np.ndarray) -> list:
    """Represent intentionally undefined values as strict JSON null."""
    return np.where(np.isnan(values), None, values).tolist()


def _replica_statistics(per_machine: dict, observables) -> dict:
    summary = {}
    for key in observables:
        values = per_machine[key]
        summary[key] = values.mean(1).tolist()
        summary[key + "_se"] = _nullable(_replica_se(values, axis=1))
        summary[key + "_rep"] = values.tolist()
    return summary


# ---------------------------------------------------------------------------
# Training runs
# ---------------------------------------------------------------------------
@torch.no_grad()
def train(cfg: RunConfig, device: str | None = None) -> dict[str, np.ndarray]:
    """Train every machine and return per-machine window averages, shape (n_lambdas, replicas).

    Besides the observables of :func:`measure`, the averages of Pu and ell over the first
    and second half of the window are returned as ``Pu_half0`` ... ``ell_half1``
    (stationarity test of Appendix D.2). An unsampled half contains NaN in memory
    and is represented as null by :func:`summarize`.
    """
    device = device or default_device()
    gen, dt, lam_m, m0, estimator = _machines(cfg, device)
    nl, r, nv, nh = len(cfg.lambdas), cfg.replicas, cfg.n_visible, cfg.n_hidden
    m = nl * r
    w = cfg.sigma0 * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)
    acc = {k: torch.zeros(m, device=device, dtype=torch.float64) for k in OBSERVABLES}
    halves = {k: [torch.zeros(m, device=device, dtype=torch.float64) for _ in range(2)]
              for k in ("Pu", "ell")}
    count, half_count = 0, [0, 0]
    start = cfg.steps - cfg.window
    for step in range(cfg.steps):
        v0, _ = sample_data(m0, cfg.batch, nv, gen)
        g = cd1_update(w, v0, estimator, gen)
        w.add_(cfg.eps * (g - cfg.rho * w))
        if step >= start and (step - start) % cfg.eval_every == 0:
            obs = measure(w, m0, lam_m, cfg.n_rec, gen)
            for k in OBSERVABLES:
                acc[k] += obs[k].double()
            h = 0 if step < start + cfg.window // 2 else 1
            for k in ("Pu", "ell"):
                halves[k][h] += obs[k].double()
            half_count[h] += 1
            count += 1
    out = _window_averages(acc, count, (nl, r))
    for k in ("Pu", "ell"):
        for h in (0, 1):
            out[f"{k}_half{h}"] = (halves[k][h] / half_count[h]).reshape(nl, r).cpu().numpy()
    out["n_eval"] = count
    return out


def summarize(per_machine: dict, cfg: RunConfig) -> dict:
    """Archive format of a batch of machines: replica means, standard errors and replicas."""
    out = {"config": asdict(cfg), "lambdas": [float(x) for x in cfg.lambdas],
           "n_eval": int(per_machine["n_eval"])}
    out.update(_replica_statistics(per_machine, OBSERVABLES))
    for k in ("Pu", "ell"):
        for h in (0, 1):
            out[f"{k}_half{h}"] = _nullable(per_machine[f"{k}_half{h}"].mean(1))
    return out


def integrated_autocorrelation_time(x, c: float = 5.0) -> float:
    """Integrated autocorrelation time (in samples) of the rows of x, shape (replicas, T).

    Uses the replica-averaged autocorrelation function and Sokal's automatic window
    M >= c tau(M).
    """
    x = np.asarray(x, float)
    x = x - x.mean(1, keepdims=True)
    _, t = x.shape
    var = (x * x).mean()
    if var <= 0:
        return float("nan")
    acf = np.array([(x[:, : t - k] * x[:, k:]).mean() / var for k in range(t // 2)])
    tau = 0.5
    for window in range(1, len(acf)):
        tau += acf[window]
        if window >= c * tau:
            break
    return float(tau)


@torch.no_grad()
def train_traced(cfg: RunConfig, pu_every: int = 50, device: str | None = None) -> dict:
    """:func:`train` with full time traces (stationarity tests of Appendix D.2).

    Records Pu every ``pu_every`` steps over the whole run (a deterministic function of W,
    so the random stream is untouched) and ell, Pu every ``eval_every`` steps.  Inside the
    window the evaluations use the training generator at exactly the production steps, as
    :func:`train` does; before the window they use a separate generator.  The trajectories
    and window averages are therefore those of the corresponding cut runs. Undefined
    summary statistics are returned as JSON null.
    """
    device = device or default_device()
    _check_integer("pu_every", pu_every, 1)
    gen, dt, lam_m, m0, estimator = _machines(cfg, device)
    aux = torch.Generator(device=device)
    aux_seed = int(cfg.seed) + 987_654_321
    if aux_seed >= 2**64:
        aux_seed -= 2**64
    aux.manual_seed(aux_seed)
    nl, r, nv, nh = len(cfg.lambdas), cfg.replicas, cfg.n_visible, cfg.n_hidden
    m = nl * r
    w = cfg.sigma0 * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=dt)
    start = cfg.steps - cfg.window
    t_pu, pu_tr, t_ev, ell_tr, puev_tr = [], [], [], [], []
    for step in range(cfg.steps):
        v0, _ = sample_data(m0, cfg.batch, nv, gen)
        g = cd1_update(w, v0, estimator, gen)
        w.add_(cfg.eps * (g - cfg.rho * w))
        if step % pu_every == 0:
            x = torch.einsum("i,mia->ma", u, w)
            pu_tr.append((x * x).sum(1).double().cpu().numpy())
            t_pu.append(cfg.eps * step)
        in_window = step >= start and (step - start) % cfg.eval_every == 0
        before = step < start and (start - step) % cfg.eval_every == 0
        if in_window or before:
            obs = measure(w, m0, lam_m, cfg.n_rec, gen if in_window else aux)
            ell_tr.append(obs["ell"].double().cpu().numpy())
            puev_tr.append(obs["Pu"].double().cpu().numpy())
            t_ev.append(cfg.eps * step)
    t_pu, t_ev = np.asarray(t_pu), np.asarray(t_ev)
    pu_tr = np.stack(pu_tr).reshape(len(t_pu), nl, r)
    ell_tr = np.stack(ell_tr).reshape(len(t_ev), nl, r)
    puev_tr = np.stack(puev_tr).reshape(len(t_ev), nl, r)
    if not all(np.isfinite(trace).all() for trace in (pu_tr, ell_tr, puev_tr)):
        raise FloatingPointError("nonfinite Pu or ell in training trace")
    mid = start + cfg.window // 2
    t0w = cfg.eps * start
    tmid = cfg.eps * mid
    eval_steps = np.arange(start % cfg.eval_every, cfg.steps, cfg.eval_every)
    win_ev = eval_steps >= start
    h0_ev, h1_ev = win_ev & (eval_steps < mid), eval_steps >= mid
    win_pu = np.arange(0, cfg.steps, pu_every) >= start
    sq = math.sqrt(r)
    out = {"config": asdict(cfg), "lambdas": [float(x) for x in cfg.lambdas],
           "t_pu": t_pu.tolist(), "t_eval": t_ev.tolist(), "pu_every": pu_every,
           "window_start_t": t0w, "window_mid_t": tmid,
           "Pu_trace_mean": pu_tr.mean(2).T.tolist(),
           "Pu_trace_se": _nullable(_replica_se(pu_tr, axis=2).T),
           "ell_trace_mean": ell_tr.mean(2).T.tolist(),
           "ell_trace_se": _nullable(_replica_se(ell_tr, axis=2).T)}
    for name, tr in (("ell", ell_tr), ("Pu", puev_tr)):
        per = tr[win_ev].mean(0)                                  # (nl, r), as in train()
        out[name] = per.mean(1).tolist()
        out[name + "_se"] = _nullable(_replica_se(per, axis=1))
        first = tr[h0_ev].mean(0) if h0_ev.any() else np.full((nl, r), np.nan)
        second = tr[h1_ev].mean(0) if h1_ev.any() else np.full((nl, r), np.nan)
        out[name + "_half0_rep"] = _nullable(first)
        out[name + "_half1_rep"] = _nullable(second)
        diff = second - first
        out[name + "_halfdiff"] = _nullable(diff.mean(1))
        out[name + "_halfdiff_se"] = _nullable(_replica_se(diff, axis=1))
    # block averages over 20 time units (per replica, then replica mean and s.e.)
    blk = max(1, round(20.0 / (cfg.eps * pu_every)))
    nb = len(t_pu) // blk
    pb = pu_tr[: nb * blk].reshape(nb, blk, nl, r).mean(1)
    out["Pu_block_t"] = t_pu[: nb * blk].reshape(nb, blk).mean(1).tolist()
    out["Pu_block_mean"] = pb.mean(2).T.tolist()
    out["Pu_block_se"] = _nullable(_replica_se(pb, axis=2).T)
    lpb = np.log(np.maximum(pu_tr, 1e-300))[: nb * blk].reshape(nb, blk, nl, r).mean(1)
    out["lnPu_block_mean"] = lpb.mean(2).T.tolist()
    out["lnPu_block_se"] = _nullable(_replica_se(lpb, axis=2).T)
    wmean = pu_tr[win_pu].mean(0) if win_pu.any() else np.full((nl, r), np.nan)
    pn = pb / np.where(wmean > 0, wmean, np.nan)[None]
    with warnings.catch_warnings():
        # A replica with zero window power has no normalization. Empty subsets yield null.
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice", category=RuntimeWarning)
        out["Pu_block_norm_mean"] = _nullable(np.nanmean(pn, 2).T)
        out["Pu_block_norm_se"] = _nullable((np.nanstd(pn, 2, ddof=1) / sq).T)
    blk_ev = max(1, round(20.0 / (cfg.eps * cfg.eval_every)))
    ne = len(t_ev) // blk_ev
    eb = ell_tr[: ne * blk_ev].reshape(ne, blk_ev, nl, r).mean(1)
    out["ell_block_t"] = t_ev[: ne * blk_ev].reshape(ne, blk_ev).mean(1).tolist()
    out["ell_block_mean"] = eb.mean(2).T.tolist()
    out["ell_block_se"] = _nullable(_replica_se(eb, axis=2).T)
    taus = []
    for j in range(nl):
        x = pu_tr[win_pu, j, :].T
        taus.append(integrated_autocorrelation_time(x) * cfg.eps * pu_every
                    if x.size and x.std() > 0 else float("nan"))
    out["Pu_tau_int_t"] = _nullable(np.asarray(taus))
    return out


# ---------------------------------------------------------------------------
# Constant-noise controls (Appendix D.4)
# ---------------------------------------------------------------------------
def drift_estimate(w: torch.Tensor, v0: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """BE minibatch mean of the single-path update: an unbiased estimate of the CD-1 drift."""
    return cd1_update(w, v0, "BC", gen)


def constant_noise(gamma0: torch.Tensor, gammat: torch.Tensor, batch: int, shape, gen,
                   device, dtype) -> torch.Tensor:
    """Columns of N(0, Gamma(0)/B): variance Gamma_0 along u and Gamma_t transversally."""
    _, nv, _ = shape
    z = torch.randn(shape, generator=gen, device=device, dtype=dtype)
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=dtype)
    zu = torch.einsum("i,mia->ma", u, z)
    st, s0 = gammat.sqrt()[:, None, None], gamma0.sqrt()[:, None, None]
    return (st * z + (s0 - st) * u[None, :, None] * zu[:, None, :]) / math.sqrt(batch)


@torch.no_grad()
def train_constant_noise(cfg: RunConfig, drift_batch: int = 512, spike_only: bool = False,
                         device: str | None = None) -> dict:
    """Training with the exact CD-1 drift and the constant Gaussian noise Gamma^WW(0)/B.

    Update per step: W <- W + eps [G_hat(W) + xi - rho W], Eq. (app-constnoise-update), with
    G_hat the BE average over ``drift_batch`` paths (its residual noise is below 1% of
    Gamma_0/B) and xi the constant noise of AS or NE.  ``spike_only=True`` holds the
    transverse weights at zero, W = u x^T: the drift is projected on u and the noise acts
    along u only, which integrates Eq. (langevin-x) with the exact drift.
    """
    device = device or default_device()
    _check_integer("drift_batch", drift_batch, 1)
    gen, dt, lam_m, m0, estimator = _machines(cfg, device)
    nl, r, nv, nh = len(cfg.lambdas), cfg.replicas, cfg.n_visible, cfg.n_hidden
    m = nl * r
    lam_t = 1.0 - m0 ** 2
    if estimator == "AS":
        g0, gt = lam_m + 1.0, lam_t + 1.0
    elif estimator == "FC":
        g0, gt = lam_m, lam_t
    else:
        raise ValueError("the constant-noise control is defined for AS and NE only")
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=dt)
    if spike_only:
        x0 = cfg.sigma0 * torch.randn((m, nh), generator=gen, device=device, dtype=dt)
        w = u[None, :, None] * x0[:, None, :]
    else:
        w = cfg.sigma0 * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)
    acc = {k: torch.zeros(m, device=device, dtype=torch.float64) for k in OBSERVABLES}
    count = 0
    start = cfg.steps - cfg.window
    for step in range(cfg.steps):
        v0, _ = sample_data(m0, drift_batch, nv, gen)
        if spike_only:
            gx = torch.einsum("i,mia->ma", u, drift_estimate(w, v0, gen))
            gx = gx + g0.sqrt()[:, None] * torch.randn((m, nh), generator=gen, device=device,
                                                       dtype=dt) / math.sqrt(cfg.batch)
            g = u[None, :, None] * gx[:, None, :]
        else:
            g = drift_estimate(w, v0, gen) + constant_noise(g0, gt, cfg.batch, w.shape, gen,
                                                             device, dt)
        w.add_(cfg.eps * (g - cfg.rho * w))
        if step >= start and (step - start) % cfg.eval_every == 0:
            obs = measure(w, m0, lam_m, cfg.n_rec, gen)
            for k in OBSERVABLES:
                acc[k] += obs[k].double()
            count += 1
    out = {"config": asdict(cfg), "drift_batch": drift_batch,
           "lambdas": [float(x) for x in cfg.lambdas], "n_eval": count}
    out.update(_replica_statistics(_window_averages(acc, count, (nl, r)), OBSERVABLES))
    return out


# ---------------------------------------------------------------------------
# Growth rate of the spike mode under BE (Fig. 5 and its controls)
# ---------------------------------------------------------------------------
@torch.no_grad()
def be_growth_rate(n_visible: int, n_hidden: int, lambdas, replicas: int, eps: float,
                   batch: int, rho: float = config.RHO, steps: int = 4000,
                   sigma0: float = 1e-6, burn: int = 500, seed: int = 0, mode: str = "archive",
                   device: str | None = None) -> dict:
    """Growth rate gamma of the spike amplitude under BE from a tiny start (Fig. 5).

    gamma is the slope of <ln P_u>(t)/2, fitted per machine over t in [eps burn, eps steps]
    (here [10, 80]) from P_u recorded every 50 steps, in double precision.

    ``mode``
        ``"archive"``  isotropic start, the protocol of Fig. 5;
        ``"spike"``    W = u x^T at all times (the BE update is projected on u), the
                       one-dimensional multiplicative dynamics behind Eq. (lyapunov);
        ``"aligned"``  full BE update from W = u x0^T (no initial transverse power);
        ``"iso"``      full BE update from an isotropic start, with the random stream of the
                       other control modes.
    The full-update controls also return the growth rate of ln(transverse power)/2 and the
    log ratio of transverse to spike power at the start and end of the fit window.
    """
    for name, value, minimum in (("n_visible", n_visible, 2), ("n_hidden", n_hidden, 1),
                                 ("replicas", replicas, 1), ("batch", batch, 1),
                                 ("steps", steps, 1), ("burn", burn, 0)):
        _check_integer(name, value, minimum)
    _check_real("eps", eps, positive=True)
    _check_real("rho", rho)
    _check_real("sigma0", sigma0, positive=True)
    _check_seed(seed)
    if mode not in ("archive", "spike", "aligned", "iso"):
        raise ValueError(f"unknown BE growth mode {mode!r}")
    if steps // 50 - (burn + 49) // 50 + 1 < 2:
        raise ValueError("the growth-rate fit needs at least two samples at 50-step intervals")
    lambdas = list(lambdas)
    if not lambdas or not all(isinstance(lam, Real) and 1.0 <= lam <= n_visible for lam in lambdas):
        raise ValueError("lambdas must be nonempty and lie in [1, n_visible]")
    device = device or default_device()
    dt = torch.float64
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    lams = torch.tensor(lambdas, device=device, dtype=dt)
    nl, r, nv, nh = lams.numel(), replicas, n_visible, n_hidden
    m = nl * r
    lam_m = lams.repeat_interleave(r)
    m0 = torch.sqrt(torch.clamp((lam_m - 1.0) / (nv - 1.0), min=0.0))
    u = torch.full((nv,), 1.0 / math.sqrt(nv), device=device, dtype=dt)
    if mode == "archive":
        w = sigma0 * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)
        x = None
    else:
        x = sigma0 * torch.randn((m, nh), generator=gen, device=device, dtype=dt)
        w = (sigma0 * torch.randn((m, nv, nh), generator=gen, device=device, dtype=dt)
             if mode == "iso" else u[None, :, None] * x[:, None, :])
    ts, logs, logt = [], [], []
    for step in range(steps + 1):
        if step >= burn and step % 50 == 0:
            a = torch.einsum("i,mia->ma", u, w)
            pu = (a * a).sum(1)
            logs.append(torch.log(pu).cpu().numpy())
            if mode in ("aligned", "iso"):
                pt = (w * w).sum((1, 2)) - pu
                logt.append(torch.log(torch.clamp(pt, min=1e-300)).cpu().numpy())
            ts.append(eps * step)
        if step == steps:
            break
        v0, _ = sample_data(m0, batch, nv, gen)
        g = cd1_update(w, v0, "BC", gen)
        if mode == "spike":
            gx = torch.einsum("i,mia->ma", u, g)
            x = x + eps * (gx - rho * x)
            w = u[None, :, None] * x[:, None, :]
        else:
            w.add_(eps * (g - rho * w))
    ts = np.asarray(ts)
    logs = np.stack(logs)
    if not np.isfinite(logs).all():
        raise FloatingPointError("the growth-rate fit encountered zero or nonfinite spike power")
    per = (np.polyfit(ts, logs, 1)[0] / 2.0).reshape(nl, r)
    out = {"lambdas": [float(x) for x in lambdas], "gamma": per.mean(1).tolist(),
           "gamma_se": _nullable(_replica_se(per, axis=1)), "eps": eps, "batch": batch,
           "rho": rho, "n_visible": nv, "n_hidden": nh,
           "max_final_Pu": float(np.exp(logs[-1]).max()), "t_fit": [float(ts[0]), float(ts[-1])]}
    if logt:
        lt = np.stack(logt)
        st = (np.polyfit(ts, lt, 1)[0] / 2.0).reshape(nl, r)
        out["gamma_perp"] = st.mean(1).tolist()
        out["gamma_perp_se"] = _nullable(_replica_se(st, axis=1))
        out["log_ratio_start"] = (lt[0] - logs[0]).reshape(nl, r).mean(1).tolist()
        out["log_ratio_end"] = (lt[-1] - logs[-1]).reshape(nl, r).mean(1).tolist()
    return out


# ---------------------------------------------------------------------------
# Spike sector at lambda_c (Appendix D.4)
# ---------------------------------------------------------------------------
@torch.no_grad()
def spike_sector_checks(g_s: float, g_c: float, hartree_power, n_hidden: int = config.N_H,
                        eps: float = config.EPS, lam_c: float = config.LAMBDA_C, seed: int = 7,
                        device: str | None = None) -> dict:
    """P_u / P_u^Hartree at lambda_c for the quartic potential of Eq. (potential).

    (1) Metropolis sampling of exp(-U) at delta = 0 (the temperature drops out by scaling);
    (2) Euler-Maruyama integration of Eq. (langevin-x) with the cubic drift, in the discrete
        time of training (noise Gamma_0/B per step) for AS and NE at B = 8, 4, 2, 1.
    ``hartree_power(kappa, estimator)`` returns the Hartree P_u at lambda_c.
    """
    device = device or default_device()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    dt = torch.float64
    nh = n_hidden
    stiffness = 3.0 * g_s + (nh - 1) * g_c

    def potential(x):
        s2 = (x * x).sum(-1)
        s4 = (x ** 4).sum(-1)
        return g_s / 4 * s4 + g_c / 4 * (s2 * s2 - s4)

    n = 200_000
    x = 0.5 * torch.randn((n, nh), generator=gen, device=device, dtype=dt)
    ux = potential(x)
    acc = []
    for k in range(4000):
        p = x + 0.35 * torch.randn(x.shape, generator=gen, device=device, dtype=dt)
        up = potential(p)
        ok = torch.log(torch.rand(n, generator=gen, device=device, dtype=dt)) < -(up - ux)
        x[ok], ux[ok] = p[ok], up[ok]
        if k >= 1000 and k % 20 == 0:
            acc.append(float((x * x).sum(-1).mean()))
    out = {"metropolis_quartic_over_hartree": (sum(acc) / len(acc)) / (nh * math.sqrt(1.0 / stiffness)),
           "cubic_langevin_over_hartree": {}}
    for est in ("AS", "FC"):
        for b in (8, 4, 2, 1):
            gamma0 = lam_c + 1 if est == "AS" else lam_c
            x = torch.zeros((65536, nh), device=device, dtype=dt)
            acc = []
            for step in range(30000):
                s2 = (x * x).sum(1, keepdim=True)
                force = -g_s * x ** 3 - g_c * x * (s2 - x * x)
                x += eps * (force + math.sqrt(gamma0 / b) * torch.randn(x.shape, generator=gen,
                                                                        device=device, dtype=dt))
                if step >= 20000 and step % 50 == 0:
                    acc.append(float((x * x).sum(1).mean()))
            out["cubic_langevin_over_hartree"][f"{est}_B{b}"] = \
                (sum(acc) / len(acc)) / hartree_power(eps / b, est)
    return out
