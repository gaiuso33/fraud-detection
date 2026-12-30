# Fraud Detection Service

Tabular ML on the PaySim dataset, served through a validated, tested, containerised API with
CI, Kubernetes deployment and Prometheus/Grafana monitoring.

> Status: week 1, data exploration and modelling.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
make install
# download PaySim into data/ (see below), then:
make data-check
make test
make train        # needs about 4 GB of free memory
```

`make train` compares a simple rule, logistic regression and XGBoost, with and without balance
features. It writes `reports/results.md` and `reports/metrics.json`, and saves the models to
`models/` (gitignored). `make report` rebuilds the results from the saved models without retraining.

## Results so far
Reviewing at most 1% of transactions, without using account balances (test period, 714 frauds):

| Model | PR-AUC | Alerts | Precision | Frauds caught | Fraud money caught |
|---|---|---|---|---|---|
| Rule: largest transfers and cash-outs | 0.204 | 398 | 37.7% | 21.0% | 78.9% |
| XGBoost | 0.507 | 271 | 84.5% | 32.1% | 56.1% |

XGBoost finds more frauds with fewer false alerts, but the rule protects more money because it always picks
the largest payments. The [model card](docs/MODEL_CARD.md) covers the full results and their limits.

## Dataset
Download `ealaxi/paysim1` from Kaggle and place the CSV in `data/`:
```bash
kaggle datasets download -d ealaxi/paysim1 -p data --unzip
```
Raw data is gitignored. Dataset limitations are documented in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Layout
```
src/fraud/     data, features, train, evaluate, report (API to come)
tests/         unit, API and prediction tests
notebooks/     exploration only
docs/          model card, design notes
reports/       results written by `make train` and `make report`
```

## Decisions log
| Decision | Choice | Why |
|---|---|---|
| Split | Chronological on `step` | Avoids future leakage |
| Primary metric | PR-AUC | Accuracy is meaningless at 0.13% fraud |
| Threshold | Flag at most 1% of transactions, set on validation | A team can only review so many alerts. A first version minimised cost, but fraud amounts are so large that it flagged 40% of transactions |
| Features | Reported with and without balances | PaySim's balance columns make fraud unrealistically easy to spot |
| Review order | Likelihood and expected loss compared | Likelihood finds more frauds; expected loss (likelihood x amount) aims to protect more money |
| `step` as a feature | Hour of day only | The test period is later than any step seen in training |
