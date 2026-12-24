# First-payment detection | India UPI V1

Selected XGBoost bundle **rolling_history_d4_w1.5**. The incumbent is the unchanged D_XGBoost.joblib. Values in INR represent flagged simulated settled fraud, not savings. All rates below are fractions unless marked %.

## Validation candidates

| Setting | First_hits | TP | FP | AP | Value_recall |
|---|---|---|---|---|---|
| rolling_history_d3_w1 | 11 | 43 | 358 | 0.1133945 | 0.2454769 |
| rolling_history_d4_w1.5 | 15 | 44 | 358 | 0.1033375 | 0.377006 |
| rolling_history_d3_w2.5 | 15 | 41 | 358 | 0.08813181 | 0.2541499 |
| rolling_reports_d3_w1 | 12 | 44 | 358 | 0.1087845 | 0.2432786 |
| rolling_reports_d4_w1.5 | 13 | 43 | 358 | 0.1004401 | 0.250923 |
| rolling_reports_d3_w2.5 | 14 | 44 | 358 | 0.08031966 | 0.2476752 |

## Stability at frozen thresholds

| Period | Model | AP | First_recall | Recall | FPR | INR_recall |
|---|---|---|---|---|---|---|
| select | original | 0.06577671 | 0.04487179 | 0.1805556 | 0.004999833 | 0.24285 |
| select | rolling_history_d4_w1.5 | 0.1033375 | 0.09615385 | 0.2037037 | 0.003995402 | 0.377006 |
| May | original | 0.07470469 | 0.03139013 | 0.189441 | 0.005653959 | 0.2590039 |
| May | rolling_history_d4_w1.5 | 0.1436587 | 0.0896861 | 0.2173913 | 0.004004115 | 0.2796743 |
| June | original | 0.07201469 | 0.04716981 | 0.2006803 | 0.005828253 | 0.3818984 |
| June | rolling_history_d4_w1.5 | 0.09123284 | 0.08018868 | 0.1666667 | 0.00379937 | 0.3874766 |

## June detailed comparison

| Metric | Original | Selected |
|---|---|---|
| rows | 104785 | 104785 |
| fraud | 294 | 294 |
| TP | 59 | 49 |
| FP | 609 | 397 |
| TN | 103882 | 104094 |
| FN | 235 | 245 |
| precision | 0.08832335 | 0.1098655 |
| recall | 0.2006803 | 0.1666667 |
| F1 | 0.1226611 | 0.1324324 |
| FPR | 0.005828253 | 0.00379937 |
| FP100k | 582.8253 | 379.937 |
| AP | 0.07201469 | 0.09123284 |
| PR_AUC | 0.06956823 | 0.09013707 |
| ROC | 0.843419 | 0.8510314 |
| Brier | 0.002695433 | 0.002668211 |
| ECE | 0.0003411465 | 0.0007574407 |
| total_INR | 782073.5 | 782073.5 |
| flagged_INR | 298672.6 | 303035.2 |
| value_recall | 0.3818984 | 0.3874766 |
| incidents | 212 | 212 |
| detected | 46 | 38 |
| incident_recall | 0.2169811 | 0.1792453 |
| P250 | 0.156 | 0.144 |
| R250 | 0.1326531 | 0.122449 |
| INR250 | 233187 | 262188.8 |
| recall_0.1pct | 0.1054422 | 0.0952381 |
| recall_0.5pct | 0.1938776 | 0.1904762 |
| recall_1pct | 0.2414966 | 0.244898 |
| first_hits | 10 | 17 |
| first_recall | 0.04716981 | 0.08018868 |
| first_at_250 | 3 | 9 |
| first_gross_INR | 532096.3 | 532096.3 |
| first_flagged_INR | 80258.05 | 104129.2 |

## June by scenario

| Scenario | Attempts | Original_TP | New_TP | Original_recall | New_recall | Original_INR | New_INR |
|---|---|---|---|---|---|---|---|
| impersonation | 64 | 12 | 10 | 0.1875 | 0.15625 | 83772 | 84395 |
| misdirected_qr | 57 | 8 | 5 | 0.1403509 | 0.0877193 | 7667.57 | 8288 |
| investment_scam | 46 | 10 | 10 | 0.2173913 | 0.2173913 | 55795.23 | 70319.88 |
| account_takeover | 74 | 23 | 19 | 0.3108108 | 0.2567568 | 143703.8 | 131584.3 |
| merchant_scam | 45 | 6 | 5 | 0.1333333 | 0.1111111 | 7734 | 8448 |
| unobserved_other | 8 | 0 | 0 | 0 | 0 | 0 | 0 |

## Prediction latency in ms and calibration

| Model | Threshold | Raw_Brier | P50 | P95 | P99 |
|---|---|---|---|---|---|
| original | 0.03551838 | 0.002709292 | 1.04765 | 1.239905 | 1.392053 |
| rolling_history_d4_w1.5 | 0.04500994 | 0.002670958 | 1.06295 | 1.28355 | 1.47615 |

## 95% paired change intervals in percentage points

| Measure | Low | High |
|---|---|---|
| First_recall | -0.5102695 | 7.212101 |
| Attempt_recall | -7.606402 | 0.6970481 |
| FPR | -0.26064 | -0.1453984 |
| Value_recall | -5.889326 | 7.733131 |

## June single-shuffle sensitivity

| Field | AP_drop | First_hits_lost |
|---|---|---|
| same_last_recipient | 0.0551149 | 0 |
| pair_recency | 0.05278438 | 11 |
| prior_1h | 0.03818042 | -1 |
| merchant | 0.01573441 | 3 |
| mature_new_5 | 0.01221256 | 11 |
| seconds_since_prior | 0.006039898 | 0 |
| amount_paise | 0.00569269 | 2 |
| acquisition_60d | 0.004686081 | 2 |
| new_share_30d | 0.00433371 | 5 |
| payer_deviation | 0.003369234 | 2 |
| payer_acquisition_rate | 0.00312372 | 0 |
| device_share | 0.003005764 | 3 |
| known_failures_24h | 0.002806637 | 0 |
| acquisition_30d | 0.002725123 | 5 |
| prior_30d | 0.002533144 | 0 |
| recipient_30d | 0.002332084 | 2 |
| recent_device_share | 0.002061933 | 3 |
| hour_ist | 0.001837101 | 1 |
| category_deviation | 0.001780277 | -2 |
| recipient_24h | 0.000792307 | 0 |
| same_last_device | 0.0006419886 | 1 |
| repeat_30d | 0.0006366526 | 1 |
| cat_services | 0.0004421636 | -1 |
| cat_person | 0.0003334494 | 2 |
| cat_food | 0.0003173653 | 0 |
| amount_to_prior_mean | 0.0002395874 | 3 |
| outside_recent_pair | 6.235585e-05 | 0 |
| mature_new_20 | 4.077316e-05 | 2 |
| cold_start | 0 | 0 |
| cat_transport | 0 | 0 |
| unfamiliar_device | -1.04485e-05 | 0 |
| cat_grocery | -7.323486e-05 | 0 |
| payee_deviation | -0.0002253065 | -2 |
| infrequent_30d | -0.0002563123 | 5 |
| qr | -0.0002901069 | 0 |
| cat_retail | -0.0003235722 | 0 |
| intent | -0.0003455075 | 0 |
| account_age_days | -0.0003902882 | -1 |
| new_recipient | -0.0004156812 | 1 |
| prior_mean_paise | -0.0005921164 | 0 |
| prior_24h | -0.00152057 | 0 |
| cat_bills | -0.001767052 | 1 |
| new_payer_share | -0.00186186 | 7 |
| payer_type_deviation | -0.001862334 | 1 |
| weekend | -0.002780945 | 0 |

## Interpretation and reproduction

First means the earliest attempt of a labelled incident. Incident IDs identify training weights and evaluation groups only. They never enter the prediction matrix. The comparison includes all 600,000 V1 events. January–February fits, March 1–20 calibrates log odds and March 21–April 16 selects. All labels used for fitting and selection had matured by June 1. May is retrospective. June was previously examined. Use fresh data to judge transfer.

Round two follows inspection of the first revision on June. Treat June as exploratory. Six variants use 160 rounds, d indicates tree depth and w is the training weight for incident-opening fraud. Each candidate limits validation FPR to 0.40%. Select by first hits plus all detected attempts, breaking ties with AP. Features include rolling recipient acquisition, repeat activity, payer maturity and device share. Reports variants also use counts of previously confirmed payers strictly before the event. See rolling_metrics.json for exact fields.

Threshold metrics include the policy change. Compare P250, R250, first_at_250 and INR250 for equal review volume. Recall at fixed FPR is retrospective. PR_AUC is trapezoidal. ECE uses ten equal-frequency bins. Bootstrap intervals resample June payers in pairs 2,000 times conditional on fixed models. Permutation is diagnostic only as related features may become inconsistent. Latency includes calibrated prediction on prepared single rows, 50 warmups then 300 timings, excluding feature retrieval and network.

Run first_payment.py, rolling_payment.py, first_compare.py --rolling, then first_report.py --rolling. Saved bundles are in comparison/first_payment. They need features in the saved order and train.predict for calibration. No live changes.
