# Model Card: PaySim Fraud Classifier

> Status: draft. Sections marked TODO are filled in as the work progresses.

## Intended use
Demonstration of an end-to-end fraud-scoring service for a portfolio. It is **not** suitable
for scoring real transactions.

## Data
PaySim: ~6.3M synthetic mobile-money transactions over 30 days (744 hourly steps),
generated from aggregated real logs. Source: https://www.kaggle.com/datasets/ealaxi/paysim1

## Known dataset limitations
- **Synthetic.** Real fraud behaviour is more varied and adapts to defences.
- **Balance-field leakage.** Simulator artefacts (e.g. emptied origin accounts) make fraud
  easier to detect than in reality. Results are reported with and without balance-derived features.
- **Fraud only in TRANSFER and CASH_OUT.** A real system cannot assume this.
- **Random account IDs.** Per-customer history features carry no genuine signal, so IDs are dropped.
- **`isFlaggedFraud` excluded.** It is derived from the simulator's own rule and is label-adjacent.
- **Extreme imbalance (~0.13% fraud).** Accuracy is meaningless; see metrics below.
- **The later periods are not typical.** Fraud is 2.35% of the validation period (886 of 37,729) and
  1.08% of the test period (714 of 65,844), against ~0.13% overall. Precision measured here would be
  much lower at the overall fraud rate.

## Evaluation
- Split: chronological on `step` (train <= 600, validation 601-680, test > 680 by default).
- Metrics: PR-AUC, precision and recall at the chosen threshold, confusion matrix.
- TODO: results table (baseline, logistic regression, XGBoost; with and without balance features).

## Decision threshold
- The threshold flags at most 1% of transactions, set on the validation period and then left alone.
  The 1% is an assumption about how much a review team can check; results are also reported at 0.5%, 2% and 5%.
- The first version minimised cost instead: money lost to missed fraud plus 500 per alert. The average
  test-period fraud is about 1.7 million, so flagging almost everything looked cheapest: XGBoost without
  balances flagged 40% of transactions, which no team could review. That approach was dropped.

## Known failure modes
- TODO: fill in from error analysis.

## Privacy and logging
The service never logs raw payloads or account identifiers. It logs request ID, latency,
model version, score and decision only.

## Not for
Real financial decisions, automated account blocking without human review, or any use affecting
real customers.
