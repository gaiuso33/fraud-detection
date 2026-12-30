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

| Model | Features | Ranked by | PR-AUC | Alerts | Precision | Frauds caught | Fraud money caught |
|---|---|---|---|---|---|---|---|
| Rule | type and amount | amount | 0.204 | 398 | 37.7% | 21.0% | 78.9% |
| Logistic regression | no balances | likelihood | 0.192 | 222 | 47.3% | 14.7% | 32.7% |
| Logistic regression | no balances | expected loss | 0.179 | 374 | 33.4% | 17.5% | 61.3% |
| XGBoost | no balances | likelihood | 0.507 | 271 | 84.5% | 32.1% | 56.1% |
| **XGBoost** | **no balances** | **expected loss** | 0.464 | 274 | 81.0% | 31.1% | **79.9%** |
| Logistic regression | with balances | expected loss | 0.747 | 291 | 99.3% | 40.5% | 90.2% |
| XGBoost | with balances | expected loss | 0.993 | 297 | 100.0% | 41.6% | 92.7% |

- **Chosen: XGBoost without balances, ranked by expected loss** (fraud probability x amount). It finds 222
  frauds in 274 alerts; the rule finds 150 in 398 and protects about the same money.
- **Why expected loss:** ranked by likelihood, the same model finds 7 more frauds but protects much less money,
  because it ignores how much is at stake.
- **Validation supports the choice.** There, with the same number of alerts (377, or 376 for the rule),
  expected loss protects 82.0% of the fraud money, the rule 78.2% and likelihood 62.2%.
- **The rule still wins at the tightest limit.** At 0.5% it protects more money than expected loss, on
  validation (60.1% against 57.1%) and on test (66.4% against 52.1%, with more alerts).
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
- **Most fraud is missed at the 1% limit.** XGBoost without balances misses 492 of 714 frauds (69%).
- **Small frauds are missed by design.** Ranking by expected loss favours large payments, so many small frauds
  would go unreviewed. The frauds it misses hold 20% of the money lost.
- **The share flagged drifts.** A threshold set to flag 1% of the validation period flagged 0.42% of the
  test period, so a live threshold would need regular checks.
- TODO: which types and amounts of fraud are missed most often.

## Privacy and logging
The service never logs raw payloads or account identifiers. It logs request ID, latency,
model version, score and decision only.

## Not for
Real financial decisions, automated account blocking without human review, or any use affecting
real customers.
