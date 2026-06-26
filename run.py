"""
End-to-end analysis run:  python run.py
Loads the experiment, fits the Bayesian model, samples the posterior of the
lift, prints P(B>A) + a credible interval, picks the expected-loss-minimizing
action, and shows the frequentist contrast.
"""
import csv

import numpy as np

from bayesab import posterior_samples, prob_b_beats_a, expected_loss


def load_arms(path: str):
    """Aggregate the per-user CSV to (conversions, n) per arm. Skips blanks."""
    conv = {"A": 0, "B": 0}
    n = {"A": 0, "B": 0}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["converted"] == "":
                continue
            v = r["variant"]
            n[v] += 1
            conv[v] += int(r["converted"])
    return conv, n


def main() -> None:
    conv, n = load_arms("data/experiment.csv")
    print(f"A: {conv['A']}/{n['A']}    B: {conv['B']}/{n['B']}")

    # Posterior of each arm's rate, then the lift (B - A).
    sa = posterior_samples(conv["A"], n["A"], prior=(1.0, 1.0))
    sb = posterior_samples(conv["B"], n["B"], prior=(1.0, 1.0))
    lift = sb - sa

    p_b = prob_b_beats_a(sa, sb)
    lo, hi = np.percentile(lift, [2.5, 97.5])
    print(f"P(B>A) = {p_b:.3f}")
    print(f"posterior mean lift = {lift.mean():+.4f}   "
          f"95% credible interval = [{lo:+.4f}, {hi:+.4f}]")

    # Decision under an ASYMMETRIC loss (tune these to your cost story).
    loss_ship = expected_loss("ship_b", lift, cost_ship_worse=3.0, cost_kill_better=1.0)
    loss_keep = expected_loss("keep_a", lift, cost_ship_worse=3.0, cost_kill_better=1.0)
    action = "ship_b" if loss_ship < loss_keep else "keep_a"
    print(f"E[loss | ship_b] = {loss_ship:.5f}   E[loss | keep_a] = {loss_keep:.5f}")
    print(f"Recommended action: {action}")


if __name__ == "__main__":
    main()
