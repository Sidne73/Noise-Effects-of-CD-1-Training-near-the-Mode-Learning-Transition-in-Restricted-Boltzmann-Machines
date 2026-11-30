"""cd1noise: code and data for "Noise Effects of CD-1 Training near the Mode-Learning Transition in Restricted Boltzmann Machines".

The package regenerates all nineteen paper figures and reports selected numerical values:

* :mod:`cd1noise.data`         latent-spike data distribution and its moments;
* :mod:`cd1noise.theory`       analytic results (couplings, Hartree theory, BE threshold,
                               deterministic learnability);
* :mod:`cd1noise.enumeration`  exact CD-1 drift and covariance by enumeration of all states;
* :mod:`cd1noise.checks`       finite-difference and Monte Carlo checks of the analytic results;
* :mod:`cd1noise.simulation`   vectorized CD-1 training of many RBMs at once (PyTorch);
* :mod:`cd1noise.experiments`  the exact protocols and seeds of every core archived simulation;
* :mod:`cd1noise.archive`      loading of the archived (or regenerated) simulation results;
* :mod:`cd1noise.figures`      shared plotting helpers and archive-only figure builders;
* :mod:`cd1noise.cpu_analyses` full-space BE Lyapunov, O(W^5) enumeration, crossover fits, bootstrap;
* :mod:`cd1noise.equilibrium_and_controls` exact 12x6 KL/ell_eq, BE amplitude statistics, robustness controls;
* :mod:`cd1noise.paper_figures` unified builder for all nineteen paper figures (Figs. 1-19);
* :mod:`cd1noise.summaries`    numerical summaries for the manuscript;
* :mod:`cd1noise.cli`          the ``reproduce.py`` command-line interface.

Notation follows the paper. The archive keys ``AS``, ``FC``, and ``BC`` correspond to
AS (all sampled), NE (negative expected), and BE (both expected), respectively.
The mapping is defined in :data:`cd1noise.config.LABEL`.
"""

__version__ = "1.0.0"
