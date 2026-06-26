# Bayesian Experiment Analysis & Decision Under Loss — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Advanced Data Science · Project 2.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) — the same standardized, 100% synthetic, Square 1-owned dataset every learner uses (no third-party or personal data). You can also download it as a single zip from the project page on Square 1.

🚀 **Start here.** Implement the function stubs (they `raise NotImplementedError`) until the contract tests pass, then build out the full solution described in the project brief. Nova reviews your code + git history.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Bayesian Experiment Analysis — starter

Starter for Square 1 AI **Advanced Data Science · Project 2**. Turn an ambiguous A/B test into a defensible, cost-aware **decision** — not just a p-value.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data
Download `experiment.csv` from your project page (Resources → Dataset) into `data/`. One row per user: `variant` ∈ {A, B}, `converted` ∈ {0, 1} (one row is blank).

## Your task
Three tests define the contract — they fail until you implement the stubs in `bayesab/`:
```bash
pytest -q
python run.py
```
Pipeline: load + aggregate per arm → `posterior_samples` (Beta–Binomial, PyMC; check R-hat/ESS) → posterior of the **lift** with `prob_b_beats_a` and a 95% **credible interval** → `expected_loss` for each action under an **explicit asymmetric loss** → recommend the action that minimizes it → **frequentist contrast** (two-proportion test) → write the PM recommendation with a sensitivity check.

The dataset is built so the call is genuinely close: read off **P(B > A)** and the **credible interval**, then let the expected-loss rule — not `p > 0.05` — make the decision. Justify your prior and your cost assumptions. Full brief, rubric, and references are on your Square 1 project page. MIT licensed.
