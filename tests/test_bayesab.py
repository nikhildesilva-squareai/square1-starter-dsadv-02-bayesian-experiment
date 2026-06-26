"""Contract tests — fail against the starter stubs; make them pass."""
import numpy as np

from bayesab import posterior_samples, prob_b_beats_a, expected_loss


def test_posterior_samples_concentrate_near_observed_rate():
    # A clearly-converting arm: ~30% of 1000 users. The posterior of the rate
    # should live in [0, 1] and concentrate near the observed 0.30.
    s = posterior_samples(300, 1000, prior=(1.0, 1.0), draws=2000)
    s = np.asarray(s)
    assert s.ndim == 1 and len(s) >= 1000
    assert s.min() >= 0.0 and s.max() <= 1.0
    assert abs(s.mean() - 0.30) < 0.03


def test_prob_b_beats_a_orders_clearly_separated_arms():
    # B's draws sit well above A's -> P(B>A) must be (near) 1.
    rng = np.random.default_rng(0)
    a = rng.normal(0.10, 0.005, 4000).clip(0, 1)
    b = rng.normal(0.14, 0.005, 4000).clip(0, 1)
    p = prob_b_beats_a(a, b)
    assert 0.0 <= p <= 1.0
    assert p > 0.95


def test_expected_loss_is_asymmetric():
    # Posterior of the lift is mostly positive (B looks better). With a heavier
    # penalty for killing a better variant, keeping A must cost MORE than
    # shipping B, and both expected losses are non-negative.
    rng = np.random.default_rng(1)
    lift = rng.normal(0.02, 0.01, 5000)  # mostly > 0
    loss_ship = expected_loss("ship_b", lift, cost_ship_worse=1.0, cost_kill_better=5.0)
    loss_keep = expected_loss("keep_a", lift, cost_ship_worse=1.0, cost_kill_better=5.0)
    assert loss_ship >= 0.0 and loss_keep >= 0.0
    assert loss_keep > loss_ship
