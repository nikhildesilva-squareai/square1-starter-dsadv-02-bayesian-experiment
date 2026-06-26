"""
Decision under loss. The deliverable is a DECISION, not just a posterior:
encode the *asymmetric* cost of shipping a worse variant vs. killing a better
one, then pick the action that minimizes expected loss under the posterior of
the lift. Tests define the contract.
"""
from __future__ import annotations

import numpy as np


def expected_loss(
    decision: str,
    lift_samples: np.ndarray,
    *,
    cost_ship_worse: float = 1.0,
    cost_kill_better: float = 1.0,
) -> float:
    """Expected loss of an action under the posterior of the lift (B − A).

    Two actions:
      - ``"ship_b"``: you ship B. You lose only when B is actually worse
        (lift < 0); the loss scales with how much worse, weighted by
        ``cost_ship_worse``.
      - ``"keep_a"``: you keep A / kill B. You lose only when B is actually
        better (lift > 0); the loss scales with the forgone lift, weighted by
        ``cost_kill_better``.

    Compute the loss for each posterior draw in ``lift_samples`` and return the
    MEAN (the expected loss). The weights make the loss ASYMMETRIC — that
    asymmetry is the whole point. Recommend the action with the lower expected
    loss.

    Args:
        decision: ``"ship_b"`` or ``"keep_a"``.
        lift_samples: posterior draws of the lift (B − A).
        cost_ship_worse: relative cost per unit of negative lift if you ship B.
        cost_kill_better: relative cost per unit of positive lift if you keep A.

    Returns:
        float — the expected loss of ``decision`` (>= 0).
    """
    raise NotImplementedError("Implement expected_loss")
