# Detexa UPI pre-training review

## Completed comparison

[Results](comparison.md) · [Feature shuffle checks](sensitivity.md) · [Full metrics](results.json)

Run compare.py, report.py and verify.py in that order after audit.py using the backend interpreter. See comparison-requirements.txt for package versions. The optional local backend/data/upi_libs directory takes precedence. The twelve joblib bundles and row scores are in backend/data/processed/upi_benchmark/comparison. Each bundle expects an already prepared numeric matrix in its saved column order. Apply the calibrator to clipped log odds before comparing to the threshold. These are research artifacts only.

A uses amount, international flag and one-hot device type. B adds eight prior-only UPI history features. C adds eight publisher fields to A, independent of B. No post-authorisation score or raw ID is a predictor. Model settings are fixed, with no hyperparameter sweep. The mean expanding July–September AP selects a family per set. September also supplies calibration and policy data, so validation estimates are exploratory. Final estimators use January–August. September 1–15 fits logistic calibration and September 16–30 sets a maximum 0.5% empirical false-positive rate. October–December results use those frozen thresholds. The separate FPR ceiling table uses retrospective thresholds. Top 250 is a common review budget with chronological tie breaking.

ECE uses ten equal-count bins. Latency includes calibrated prediction on a single prepared row, 50 warmups and 300 measured calls, excluding feature generation, network and storage. Customer bootstrap intervals condition on fixed models and do not cover future regime changes. New customers were absent through September. Sparse histories and unknown label delays limit transfer.

Use A Logistic for shadow scoring experiments only. B did not establish an improvement. C Logistic depends on daily counts that replay cannot reproduce. No model is approved for customer decisions.

**Research only.** The benchmark can test temporal evaluation and data pipelines. Its strongest apparent behavioural signal cannot be reconstructed from the available transactions. The previous experimental score with supplied features should not be used to predict live performance.

See [computed tables](audit.md) for monthly rates, all 21 columns, quality checks, single-feature scores, population stability indices and segment results. [Sources and SHA-256 hashes](sources.json) cover all downloaded files. Kaggle hashes identify the local snapshots. Mendeley hashes were also checked against publisher metadata.

## Reproduce from the repository root

```powershell
backend/.venv/Scripts/python.exe research/upi/download.py
backend/.venv/Scripts/python.exe research/upi/audit.py
```

The downloader uses public sources and refuses to overwrite different raw files. The offline audit requires pandas, NumPy and scikit-learn. Raw files live in backend/data/raw/upi_research. Keep the benchmark, INR simulator, Mendeley graph tables and optional behavioural reference separate. No joins across generators.

In backend/data/processed/upi_benchmark, upi_train.csv and upi_test.csv retain all source fields, including leakage. Never pass them directly to an estimator. features_* and context_* correspond by row within each split. Keep them aligned before sorting or filtering. Only features_* contains baseline predictors. All exports are local and ignored by Git.

## Feature decisions

| Fields | Decision and evidence |
|---|---|
| transaction_id, transaction_time, customer_id, merchant_id | Keep as keys for ordering, grouping and replay. Raw IDs risk memorisation. Source time zone is unverified. |
| is_fraud, post_auth_risk_score | Target only and prohibited predictor respectively. The latter perfectly ranks training labels and is unavailable before authorisation. |
| payment_channel | Constant after filtering. |
| transaction_amount, device_type, is_international | Minimal simulation baseline. Use source units. Verify device and international definitions with the partner. Roughly 25% of training events are desktop. International flags have 3.60% fraud vs 1.48% domestic. Neither figure estimates live UPI rates. |
| account_age_days, credit_score_band, kyc_level | Omit. Account age is static within training customers. The others show weak marginal separation and require a justified use case. |
| avg_monthly_spend, amount_deviation_from_user_mean | Omit. Deviation equals amount minus monthly spend divided by 30 within rounding. This is not a verified prior transaction mean. |
| txn_count_1h, txn_count_24h, failed_txn_count_24h | Exclude supplied values. Recompute prior counts from event time if experimenting. Failures cannot be reconstructed without outcome events. |
| merchant_risk_score, ip_risk_score, geo_distance_from_last_txn | Synthetic sensitivity study only. No historical score snapshots, source IP or location series to reproduce them. |

## Interpretation and next experiment

We counted earlier events for the same customer in [t − window, t), using both UPI and full-channel histories and checking an inclusive-current alternative. Missing external history or undocumented definitions could contribute. Do not delete contradictory rows to improve scores. Only 666 UPI events have a prior UPI payment in 24 hours. Only nine repeat a payer–merchant pair. Neither relationship learning nor short-term bursts are well supported. No test merchant is new, while 3,870 test rows concern customers absent from UPI training.

Train prevalence is 1.626% and test prevalence is 1.869%. January to June has 718 positives in 49,808 events, compared with 503 in 25,300 for July to September. Low marginal PSI does not rule out changes in label relationships. No fraud confirmation dates or verified loss amounts are available.

Use expanding monthly validation within January–September. Compare the minimal baseline, causal replay features, and a separate synthetic-only sensitivity run with supplied signals. Report AP against each period's prevalence, recall at fixed false-positive budgets, precision at review capacity, calibration and customer-level uncertainty. Report new customers separately. October–December was previously inspected and scored. Use it for historical comparison only. Reserve fresh, labelled partner data for independent evaluation before claiming INR loss prevention or authorising live decisions.
