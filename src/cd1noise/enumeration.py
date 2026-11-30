"""Exact CD-1 drift and single-path covariance by enumeration of all states (Appendix A).

Every quantity is a finite sum over the visible and hidden states, weighted by the exact
path law p_data(v0) p(h0|v0) p(v1|h0) p(h1|v1) of Eq. (chain-density).  The final hidden
state is summed analytically and every remaining sum is routed through the 2^N_h
intermediate hidden states, so the cost is O(2^N_v 2^N_h) up to polynomial factors; the
12 x 6 machine of the paper takes a fraction of a second per drift evaluation.

Spins take the values +-1 and the biases are free parameters (zero in the paper).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import LatentSpikeData

Array = np.ndarray

#: Estimator names of :func:`path_statistics`, keyed by the archive keys of the paper.
VARIANT = {"AS": "sampled", "FC": "conditional_final", "BC": "conditional_both"}


def spin_states(units: int) -> Array:
    """All 2^units spin configurations as a (2^units, units) float array of +-1."""
    if units > 22:
        raise ValueError("refusing to enumerate more than 2^22 states")
    counts = np.arange(2 ** units)
    bits = ((counts[:, None] >> np.arange(units)[None, :]) & 1).astype(np.int8)
    return (2 * bits - 1).astype(float)


@dataclass(frozen=True)
class ExactChain:
    """Exact CD-1 path statistics for one data law.

    Parameters
    ----------
    visible, hidden
        Enumerated +-1 states of the two layers, shapes (2^N_v, N_v) and (2^N_h, N_h).
    data_probability
        Probability of every visible state under p_data.
    """

    visible: Array
    hidden: Array
    data_probability: Array

    @classmethod
    def latent_spike(cls, nv: int, nh: int, lam: float) -> "ExactChain":
        """Chain for the latent-spike data of mode strength ``lam`` on an nv x nh machine."""
        states = spin_states(nv)
        return cls(states, spin_states(nh), LatentSpikeData(nv, lam).probabilities(states))

    @property
    def visible_units(self) -> int:
        """Number of visible units N_v."""
        return int(self.visible.shape[1])

    @property
    def hidden_units(self) -> int:
        """Number of hidden units N_h."""
        return int(self.hidden.shape[1])

    def conditional_hidden(self, weights: Array, hidden_bias: Array) -> Array:
        """p(h|v) as a (2^N_v, 2^N_h) matrix."""
        mean = np.tanh(self.visible @ weights + hidden_bias)
        log_plus = np.log1p(mean) - np.log(2.0)          # log (1 + tanh z)/2
        log_minus = np.log1p(-mean) - np.log(2.0)
        positive = (self.hidden > 0.0).astype(float)
        return np.exp(positive @ log_plus.T + (1.0 - positive) @ log_minus.T).T

    def conditional_visible(self, weights: Array, visible_bias: Array) -> Array:
        """p(v|h) as a (2^N_h, 2^N_v) matrix."""
        mean = np.tanh(self.hidden @ weights.T + visible_bias)
        log_plus = np.log1p(mean) - np.log(2.0)
        log_minus = np.log1p(-mean) - np.log(2.0)
        positive = (self.visible > 0.0).astype(float)
        return np.exp(positive @ log_plus.T + (1.0 - positive) @ log_minus.T).T

    def drift(self, weights: Array, rho: float = 0.0) -> Array:
        """Weight drift F^W = G^W - rho W of Eq. (raw-drift) at zero biases."""
        nv, nh = weights.shape
        g = self.statistics(weights, np.zeros(nv), np.zeros(nh), with_covariance=False)
        return g["drift_W"] - rho * weights

    def statistics(self, weights: Array, visible_bias: Array, hidden_bias: Array,
                   with_covariance: bool = True) -> dict[str, Array]:
        """Exact mean increment G of Eq. (raw-drift) and, optionally, the AS path covariance.

        The covariance blocks follow Eqs. (cov-WW) and (app-cov-Wb)-(app-cov-cc).
        """
        nv, nh = self.visible_units, self.hidden_units
        hidden_mean = np.tanh(self.visible @ weights + hidden_bias)        # t(v)
        visible_mean = np.tanh(self.hidden @ weights.T + visible_bias)     # tau(h)
        cond_hidden = self.conditional_hidden(weights, hidden_bias)
        cond_visible = self.conditional_visible(weights, visible_bias)

        data = self.data_probability
        hidden_marginal = data @ cond_hidden                 # law of h0
        reconstruction = hidden_marginal @ cond_visible      # one-step law p^(1) of v1

        def moments(probability: Array) -> tuple[Array, Array, Array]:
            weighted = probability[:, None] * self.visible
            return weighted.T @ hidden_mean, probability @ self.visible, probability @ hidden_mean

        pos_w, pos_b, pos_c = moments(data)
        neg_w, neg_b, neg_c = moments(reconstruction)
        result = {"reconstruction": reconstruction, "drift_W": pos_w - neg_w,
                  "drift_b": pos_b - neg_b, "drift_c": pos_c - neg_c}
        if not with_covariance:
            return result

        # Three-stage law Xi(v0, h0, v1) of Eq. (three-stage), summed through h0.
        three_stage = data[:, None] * cond_hidden
        u_data = three_stage.T @ self.visible                                  # [h0, i]
        r_cross = np.einsum("hv,vj,vd->hjd", cond_visible, self.visible, hidden_mean,
                            optimize=True)                                     # [h0, j, d]
        s_cross = cond_visible @ hidden_mean                                   # [h0, d]

        def endpoint(probability: Array):
            """Second moments of the statistics at one visible endpoint (sampled hidden)."""
            second = np.einsum("v,vi,vj->ij", probability, self.visible, self.visible,
                               optimize=True)
            pair = np.einsum("v,va,vd->ad", probability, hidden_mean, hidden_mean, optimize=True)
            pair = pair + np.diag(probability @ (1.0 - hidden_mean ** 2))   # H_ad, Eq. (cond-moments)
            vvh = np.einsum("v,vi,vj,va,vd->ijad", probability, self.visible, self.visible,
                            hidden_mean, hidden_mean, optimize=True)
            diagonal = np.einsum("v,vi,vj,va->ija", probability, self.visible, self.visible,
                                 1.0 - hidden_mean ** 2, optimize=True)
            for a in range(nh):
                vvh[:, :, a, a] += diagonal[:, :, a]
            vvt = np.einsum("v,vi,vj,va->ija", probability, self.visible, self.visible,
                            hidden_mean, optimize=True)
            vh = np.einsum("v,vi,va,vd->iad", probability, self.visible, hidden_mean,
                           hidden_mean, optimize=True)
            vh_diag = np.einsum("v,vi,va->ia", probability, self.visible, 1.0 - hidden_mean ** 2,
                                optimize=True)
            for a in range(nh):
                vh[:, a, a] += vh_diag[:, a]
            return second, pair, vvh, vvt, vh

        p2, ph, pvvh, pvvt, pvh = endpoint(data)
        q2, qh, qvvh, qvvt, qvh = endpoint(reconstruction)
        hs = self.hidden

        # Cross-phase correlations through the intermediate hidden state h0.
        cross_ww = np.einsum("hi,ha,hjd->iajd", u_data, hs, r_cross, optimize=True)
        cross_wb = np.einsum("hi,ha,hj->iaj", u_data, hs, visible_mean, optimize=True)
        cross_wb2 = np.einsum("hj,hia->iaj", u_data, r_cross, optimize=True)
        cross_wc = np.einsum("hi,ha,hd->iad", u_data, hs, s_cross, optimize=True)
        cross_wc2 = np.einsum("h,hd,hia->iad", hidden_marginal, hs, r_cross, optimize=True)
        cross_bb = np.einsum("hi,hj->ij", u_data, visible_mean, optimize=True)
        cross_bc1 = np.einsum("hi,ha->ia", u_data, s_cross, optimize=True)
        cross_bc2 = np.einsum("h,ha,hi->ia", hidden_marginal, hs, visible_mean, optimize=True)
        cross_cc = np.einsum("h,ha,hd->ad", hidden_marginal, hs, s_cross, optimize=True)

        gw, gb, gc = result["drift_W"], result["drift_b"], result["drift_c"]
        result.update({
            "gamma_WW": (np.einsum("ijad->iajd", pvvh + qvvh) - cross_ww
                         - np.einsum("jdia->iajd", cross_ww)
                         - np.einsum("ia,jd->iajd", gw, gw, optimize=True)),
            "gamma_Wb": (np.einsum("ija->iaj", pvvt + qvvt) - cross_wb - cross_wb2
                         - np.einsum("ia,j->iaj", gw, gb, optimize=True)),
            "gamma_Wc": (pvh + qvh - cross_wc - cross_wc2
                         - np.einsum("ia,d->iad", gw, gc, optimize=True)),
            "gamma_bb": p2 + q2 - cross_bb - cross_bb.T - np.outer(gb, gb),
            "gamma_bc": (np.einsum("v,vi,va->ia", data, self.visible, hidden_mean, optimize=True)
                         + np.einsum("v,vi,va->ia", reconstruction, self.visible, hidden_mean,
                                     optimize=True)
                         - cross_bc1 - cross_bc2 - np.outer(gb, gc)),
            "gamma_cc": ph + qh - cross_cc - cross_cc.T - np.outer(gc, gc),
        })
        return result


def _statistic_factors(chain: ExactChain, hidden_mean: Array, conditioned: bool):
    """Write every update component as f(v), times a sampled spin h_a where one remains.

    Returns ``(factor, hidden_index)``: ``factor[v, A]`` is the visible part of component A
    (ordering vec W column-major, then b, then c) and ``hidden_index[A]`` the hidden unit
    whose sampled spin multiplies it, or -1.  ``conditioned`` replaces every sampled hidden
    spin by its conditional mean, folding it into ``factor``.
    """
    nv, nh = chain.visible_units, chain.hidden_units
    dimension = nv * nh + nv + nh
    factor = np.empty((chain.visible.shape[0], dimension))
    hidden_index = np.full(dimension, -1, dtype=int)
    for a in range(nh):
        for i in range(nv):
            column = i + nv * a
            if conditioned:
                factor[:, column] = chain.visible[:, i] * hidden_mean[:, a]
            else:
                factor[:, column] = chain.visible[:, i]
                hidden_index[column] = a
    factor[:, nv * nh: nv * nh + nv] = chain.visible
    for a in range(nh):
        column = nv * nh + nv + a
        if conditioned:
            factor[:, column] = hidden_mean[:, a]
        else:
            factor[:, column] = 1.0
            hidden_index[column] = a
    return factor, hidden_index


def _endpoint_moment(probability: Array, factor: Array, hidden_index: Array,
                     hidden_mean: Array) -> Array:
    """E[A A'] for two statistics evaluated at the same visible endpoint."""
    carried = hidden_index >= 0
    conditional = factor.copy()
    conditional[:, carried] *= hidden_mean[:, hidden_index[carried]]
    moment = conditional.T @ (probability[:, None] * conditional)
    # Two sampled spins of the same hidden unit add the Bernoulli variance 1 - tanh^2,
    # which the product of conditional means leaves out.
    variance = 1.0 - hidden_mean ** 2
    for a in np.unique(hidden_index[carried]):
        columns = np.flatnonzero(hidden_index == a)
        block = factor[:, columns]
        moment[np.ix_(columns, columns)] += block.T @ ((probability * variance[:, a])[:, None] * block)
    return moment


def path_statistics(chain: ExactChain, weights: Array, visible_bias: Array, hidden_bias: Array,
                    variant: str = "sampled") -> dict[str, Array]:
    """Exact mean and covariance of one CD-1 update for the estimators of Eq. (estimator-variants).

    ``variant`` is "sampled" (AS), "conditional_final" (NE) or "conditional_both" (BE).  The
    transition law is the same for all three (v1 is drawn from the sampled h0); only the
    statistic differs, so the means agree and the covariances do not.
    """
    if variant not in VARIANT.values():
        raise ValueError(f"unknown estimator variant {variant!r}")
    nv, nh = chain.visible_units, chain.hidden_units
    hidden_mean = np.tanh(chain.visible @ weights + hidden_bias)
    cond_hidden = chain.conditional_hidden(weights, hidden_bias)
    cond_visible = chain.conditional_visible(weights, visible_bias)
    data = chain.data_probability
    reconstruction = (data @ cond_hidden) @ cond_visible

    positive_conditioned = variant == "conditional_both"
    negative_conditioned = variant in ("conditional_final", "conditional_both")
    factor_0, index_0 = _statistic_factors(chain, hidden_mean, positive_conditioned)
    factor_1, index_1 = _statistic_factors(chain, hidden_mean, negative_conditioned)

    def collapsed(factor: Array, index: Array) -> Array:
        carried = index >= 0
        out = factor.copy()
        out[:, carried] *= hidden_mean[:, index[carried]]
        return out

    collapsed_1 = collapsed(factor_1, index_1)
    mean = data @ collapsed(factor_0, index_0) - reconstruction @ collapsed_1
    endpoint_0 = _endpoint_moment(data, factor_0, index_0, hidden_mean)
    endpoint_1 = _endpoint_moment(reconstruction, factor_1, index_1, hidden_mean)

    # Cross terms route through h0: the positive statistic keeps its sampled h0 where the
    # estimator retains it; the negative one is conditioned on v1 (h1 is independent of h0
    # given v1).
    left = (data[:, None] * cond_hidden).T @ factor_0
    carried_0 = index_0 >= 0
    left[:, carried_0] *= chain.hidden[:, index_0[carried_0]]
    cross = left.T @ (cond_visible @ collapsed_1)
    covariance = endpoint_0 + endpoint_1 - cross - cross.T - np.outer(mean, mean)
    return {"mean": mean, "covariance": 0.5 * (covariance + covariance.T),
            "reconstruction": reconstruction, "dimension": nv * nh + nv + nh}
