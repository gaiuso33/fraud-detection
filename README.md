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
`models/` (gitignored). To change the assumed cost of reviewing one alert:
`python -m fraud.train --alert-cost 1000`.

## Dataset
Download `ealaxi/paysim1` from Kaggle and place the CSV in `data/`:
```bash
kaggle datasets download -d ealaxi/paysim1 -p data --unzip
```
Raw data is gitignored. Dataset limitations are documented in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Layout
```
src/fraud/     data, features, evaluate, train (API to come)
tests/         unit, API and prediction tests
notebooks/     exploration only
docs/          model card, design notes
reports/       results written by `make train`
```

## Decisions log
| Decision | Choice | Why |
|---|---|---|
| Split | Chronological on `step` | Avoids future leakage |
| Primary metric | PR-AUC | Accuracy is meaningless at 0.13% fraud |
| Threshold | Lowest cost on validation | Missed fraud costs its amount; each alert costs a fixed 500 (an assumption) |
| Features | Reported with and without balances | PaySim's balance columns make fraud unrealistically easy to spot |
| `step` as a feature | Hour of day only | The test period is later than any step seen in training |
