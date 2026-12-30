# Fraud Detection Service

[![CI](https://github.com/gaiuso33/fraud-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/gaiuso33/fraud-detection/actions/workflows/ci.yml)

Tabular ML on the PaySim dataset, served through a validated, tested, containerised API with
CI and Prometheus/Grafana monitoring.

> Status: model, API, Docker, CI and monitoring done.

## Try it in two commands
No dataset or training needed: the trained model (about 260 KB) is in `released/`.
```bash
git clone https://github.com/gaiuso33/fraud-detection.git && cd fraud-detection
docker build -t fraud-api . && docker run --rm -p 127.0.0.1:8000:8000 fraud-api
```
Then open http://127.0.0.1:8000/docs, or see [API](#api).

### Run it without Docker
Needs Python 3.10 or newer, and still no dataset.
```bash
git clone https://github.com/gaiuso33/fraud-detection.git && cd fraud-detection
python3 -m venv .venv && source .venv/bin/activate
make install
make serve
```
Then open http://127.0.0.1:8000/docs. Press Ctrl+C to stop it.

## Work on it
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
| XGBoost, by likelihood | 0.507 | 271 | 84.5% | 32.1% | 56.1% |
| **XGBoost, by expected loss** | 0.464 | 274 | 81.0% | 31.1% | **79.9%** |

Ranking by expected loss (fraud probability x amount) protects as much money as the rule with 31% fewer alerts,
and catches 48% more frauds. The [model card](docs/MODEL_CARD.md) covers the full results and their limits.

## API
```bash
make serve        # then open http://127.0.0.1:8000/docs to try it in the browser
```
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"type": "TRANSFER", "amount": 1500000, "hour": 3}'
```
`POST /predict` returns the fraud probability, the expected loss and whether a person should review the
payment. `GET /health` returns the status and model version. It serves
`released/model.joblib`; set `FRAUD_MODEL_PATH` to use another file, or `make release-model` to release a new one. There is no sign-in, so don't expose it to the internet as it is.

## Monitoring
![Grafana dashboard showing the API is up, payments scored, the share sent for review, fraud probabilities, response times and errors](docs/dashboard.png)

*The dashboard with made-up demo payments.*

```bash
make monitoring-up     # the API, Prometheus and Grafana, in Docker
make demo-traffic      # five minutes of made-up payments
```
Open the dashboard at http://127.0.0.1:3000. It shows how many payments are scored, the share sent for review,
the fraud probabilities given, response times and errors. `make monitoring-down` stops everything.

The share sent for review matters most: the threshold was set to flag 1% of payments but flagged 0.42% of the
later test period, so it has to be watched. Alert rules cover that drift, errors, slow answers and downtime. They
show at http://127.0.0.1:9090/alerts but are not sent anywhere yet. The metrics are totals only, never payment details.

## Dataset
Download `ealaxi/paysim1` from Kaggle and place the CSV in `data/`:
```bash
kaggle datasets download -d ealaxi/paysim1 -p data --unzip
```
Raw data is gitignored. Dataset limitations are documented in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Layout
```
src/fraud/     data, features, train, evaluate, report, service, schemas, api
tests/         unit, API and prediction tests
notebooks/     exploration only
monitoring/    Prometheus rules and the Grafana dashboard
docs/          model card, design notes
released/      the model the API serves
reports/       results written by `make train` and `make report`
```

## Decisions log
| Decision | Choice | Why |
|---|---|---|
| Split | Chronological on `step` | Avoids future leakage |
| Primary metric | PR-AUC | Accuracy is meaningless at 0.13% fraud |
| Threshold | Flag at most 1% of transactions, set on validation | A team can only review so many alerts. A first version minimised cost, but fraud amounts are so large that it flagged 40% of transactions |
| Features | Reported with and without balances | PaySim's balance columns make fraud unrealistically easy to spot |
| Review order | Expected loss (likelihood x amount) | On validation it protects 82% of the fraud money, against 62% for likelihood alone, for the same number of alerts |
| `step` as a feature | Hour of day only | The test period is later than any step seen in training |
