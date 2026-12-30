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
- Metrics: PR-AUC, plus precision, share of frauds caught and share of fraud money caught at the chosen threshold.

Test period, with the threshold set to flag at most 1% of validation transactions:

| Model | Features | PR-AUC | Alerts | Precision | Frauds caught | Fraud money caught |
|---|---|---|---|---|---|---|
| Rule (largest transfers and cash-outs) | type and amount | 0.204 | 398 | 37.7% | 21.0% | **78.9%** |
| Logistic regression | no balances | 0.192 | 222 | 47.3% | 14.7% | 32.7% |
| **XGBoost** | no balances | **0.507** | 271 | **84.5%** | **32.1%** | 56.1% |
| Logistic regression | with balances | 0.781 | 288 | 99.3% | 40.1% | 89.8% |
| XGBoost | with balances | 0.999 | 258 | 100.0% | 36.1% | 70.1% |

- **Main result: XGBoost without balances.** It finds 229 frauds in 271 alerts; the rule finds 150 in 398.
- **The rule still saves more money**, because it ranks by amount and so catches the largest frauds first.
  XGBoost scores how likely a fraud is and ignores how much is at stake.
- **The results with balances are a warning about the dataset**, not a claim about performance. They use
  balances recorded after the payment, which a live service would not have.
- Results at the other review limits are in [reports/results.md](../reports/results.md).

## Decision threshold
- The threshold flags at most 1% of transactions, set on the validation period and then left alone.
  The 1% is an assumption about how much a review team can check; results are also reported at 0.5%, 2% and 5%.
- The first version minimised cost instead: money lost to missed fraud plus 500 per alert. The average
  test-period fraud is about 1.7 million, so flagging almost everything looked cheapest: XGBoost without
  balances flagged 40% of transactions, which no team could review. That approach was dropped.

## Known failure modes
- **Most fraud is missed at the 1% limit.** XGBoost without balances misses 485 of 714 frauds (68%).
- **Large frauds can be missed.** The frauds it misses hold 44% of the money lost.
- **The share flagged drifts.** A threshold set to flag 1% of the validation period flagged 0.41% of the
  test period, so a live threshold would need regular checks.
- TODO: which types and amounts of fraud are missed most often.

## Privacy and logging
The service never logs raw payloads or account identifiers. It logs request ID, latency,
model version, score and decision only.

## Not for
Real financial decisions, automated account blocking without human review, or any use affecting
real customers.
