"""
Posterior inference for two A/B conversion rates. Model each arm's rate with a
Beta prior and a Binomial/Bernoulli likelihood, sample with PyMC, and check
convergence (R-hat / ESS) before you trust anything downstream. Tests define
the contract.
"""
from __future__ import annotations

import numpy as np


def posterior_samples(conv: int, n: int, *, prior=(1.0, 1.0), draws: int = 2000):
    """Posterior samples of ONE arm's conversion rate.

    Build a PyMC model with a Beta(``prior``) prior on the rate ``p`` and a
    Binomial(n, p) likelihood observing ``conv`` conversions out of ``n`` users,
    sample it, and return a 1-D array of posterior draws for ``p`` (each in
    [0, 1]). Justify your prior in the write-up and confirm R-hat ≈ 1.0.

    Args:
        conv: number of conversions observed in the arm.
        n: number of users in the arm.
        prior: (alpha, beta) for the Beta prior.
        draws: posterior draws to return.

    Returns:
        np.ndarray of shape (draws,) with values in [0, 1].
    """
    raise NotImplementedError("Implement posterior_samples")


def prob_b_beats_a(samples_a: np.ndarray, samples_b: np.ndarray) -> float:
    """Posterior probability that B's rate exceeds A's.

    Given equal-length posterior draws for each arm, return P(B > A) — the
    fraction of paired draws where ``samples_b`` > ``samples_a``. Result in
    [0, 1].
    """
    raise NotImplementedError("Implement prob_b_beats_a")
