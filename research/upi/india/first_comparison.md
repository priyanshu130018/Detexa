# First-payment detection | India UPI V1

Selected XGBoost bundle **history_d3_w1**. The incumbent is the unchanged D_XGBoost.joblib. Values in INR represent flagged simulated settled fraud, not savings. All rates below are fractions unless marked %.

## Validation candidates

| Setting | First_hits | TP | FP | AP | Value_recall |
|---|---|---|---|---|---|
| history_d3_w1 | 13 | 45 | 313 | 0.1109659 | 0.2826492 |
| history_d4_w2 | 14 | 40 | 313 | 0.08130286 | 0.274875 |
| history_d5_w3 | 16 | 31 | 313 | 0.06035513 | 0.2357127 |
| history_d4_w5 | 16 | 29 | 313 | 0.05410089 | 0.2633595 |
| reports_d3_w1 | 10 | 43 | 313 | 0.1072659 | 0.2465473 |
| reports_d4_w2 | 11 | 38 | 313 | 0.07701618 | 0.2472919 |
| reports_d5_w3 | 16 | 36 | 313 | 0.06526483 | 0.2453691 |
| reports_d4_w5 | 13 | 30 | 313 | 0.05044186 | 0.2466269 |

## Stability at frozen thresholds

| Period | Model | AP | First_recall | Recall | FPR | INR_recall |
|---|---|---|---|---|---|---|
| select | original | 0.06577671 | 0.04487179 | 0.1805556 | 0.004999833 | 0.24285 |
| select | history_d3_w1 | 0.1109659 | 0.08333333 | 0.2083333 | 0.003493187 | 0.2826492 |
| May | original | 0.07470469 | 0.03139013 | 0.189441 | 0.005653959 | 0.2590039 |
| May | history_d3_w1 | 0.1534404 | 0.103139 | 0.2608696 | 0.00465293 | 0.3035678 |
| June | original | 0.07201469 | 0.04716981 | 0.2006803 | 0.005828253 | 0.3818984 |
| June | history_d3_w1 | 0.1042923 | 0.08490566 | 0.1904762 | 0.005818683 | 0.4618673 |

## June detailed comparison

| Metric | Original | Selected |
|---|---|---|
| rows | 104785 | 104785 |
| fraud | 294 | 294 |
| TP | 59 | 56 |
| FP | 609 | 608 |
| TN | 103882 | 103883 |
| FN | 235 | 238 |
| precision | 0.08832335 | 0.08433735 |
| recall | 0.2006803 | 0.1904762 |
| F1 | 0.1226611 | 0.1169102 |
| FPR | 0.005828253 | 0.005818683 |
| FP100k | 582.8253 | 581.8683 |
| AP | 0.07201469 | 0.1042923 |
| PR_AUC | 0.06956823 | 0.1034501 |
| ROC | 0.843419 | 0.853383 |
| Brier | 0.002695433 | 0.002646596 |
| ECE | 0.0003411465 | 0.0002647822 |
| total_INR | 782073.5 | 782073.5 |
| flagged_INR | 298672.6 | 361214.2 |
| value_recall | 0.3818984 | 0.4618673 |
| incidents | 212 | 212 |
| detected | 46 | 44 |
| incident_recall | 0.2169811 | 0.2075472 |
| P250 | 0.156 | 0.172 |
| R250 | 0.1326531 | 0.1462585 |
| INR250 | 233187 | 277918.5 |
| recall_0.1pct | 0.1054422 | 0.1054422 |
| recall_0.5pct | 0.1938776 | 0.1802721 |
| recall_1pct | 0.2414966 | 0.244898 |
| first_hits | 10 | 18 |
| first_recall | 0.04716981 | 0.08490566 |
| first_at_250 | 3 | 10 |
| first_gross_INR | 532096.3 | 532096.3 |
| first_flagged_INR | 80258.05 | 153956.2 |

## June by scenario

| Scenario | Attempts | Original_TP | New_TP | Original_recall | New_recall | Original_INR | New_INR |
|---|---|---|---|---|---|---|---|
| impersonation | 64 | 12 | 11 | 0.1875 | 0.171875 | 83772 | 97064 |
| misdirected_qr | 57 | 8 | 5 | 0.1403509 | 0.0877193 | 7667.57 | 8124 |
| investment_scam | 46 | 10 | 11 | 0.2173913 | 0.2391304 | 55795.23 | 105279.9 |
| account_takeover | 74 | 23 | 24 | 0.3108108 | 0.3243243 | 143703.8 | 139235.3 |
| merchant_scam | 45 | 6 | 5 | 0.1333333 | 0.1111111 | 7734 | 11511 |
| unobserved_other | 8 | 0 | 0 | 0 | 0 | 0 | 0 |

## Prediction latency in ms and calibration

| Model | Threshold | Raw_Brier | P50 | P95 | P99 |
|---|---|---|---|---|---|
| original | 0.03551838 | 0.002709292 | 1.06865 | 1.33407 | 2.325906 |
| history_d3_w1 | 0.04421803 | 0.00264798 | 1.07855 | 1.772245 | 4.461577 |

## 95% paired change intervals in percentage points

| Measure | Low | High |
|---|---|---|
| First_recall | 0.8809607 | 7.207315 |
| Attempt_recall | -4.605643 | 2.597766 |
| FPR | -0.06128471 | 0.05888745 |
| Value_recall | 0.0147875 | 19.20126 |

## June single-shuffle sensitivity

| Field | AP_drop | First_hits_lost |
|---|---|---|
| same_last_recipient | 0.07028457 | 0 |
| prior_1h | 0.06488165 | 0 |
| pair_gap | 0.03624839 | 12 |
| new_payer_share | 0.0355405 | 14 |
| distinct_payers | 0.02033879 | 3 |
| payer_acquisition_rate | 0.01802625 | 5 |
| pair_count | 0.01406026 | 3 |
| seconds_since_prior | 0.01113072 | 0 |
| device_share | 0.007780524 | 3 |
| merchant | 0.006799563 | 4 |
| amount_paise | 0.005378106 | 6 |
| payer_deviation | 0.003925202 | 6 |
| recipient_30d | 0.003001964 | -1 |
| repeat_history | 0.002697542 | 1 |
| prior_30d | 0.002515895 | 0 |
| device_gap | 0.001384166 | 1 |
| known_failures_24h | 0.001339073 | 0 |
| prior_count | 0.001308668 | -1 |
| payee_deviation | 0.001070589 | 0 |
| amount_to_prior_mean | 0.0008410419 | 2 |
| prior_mean_paise | 0.000746385 | -1 |
| account_age_days | 0.0004432909 | 1 |
| same_last_device | 0.0004162412 | 1 |
| payer_type_deviation | 0.0002890515 | 1 |
| cat_grocery | 0.0002613321 | 0 |
| qr | 9.374851e-05 | 0 |
| recipient_24h | 8.163672e-05 | 0 |
| new_recipient | 2.797995e-05 | 0 |
| cat_food | 2.807637e-07 | 0 |
| intent | 0 | 0 |
| cold_start | 0 | 0 |
| unfamiliar_device | 0 | 0 |
| cat_retail | 0 | 0 |
| cat_services | 0 | 0 |
| cat_transport | 0 | 0 |
| device_count | -4.393771e-05 | -1 |
| hour_ist | -9.460656e-05 | 1 |
| prior_24h | -9.7554e-05 | 0 |
| cat_person | -0.0006035307 | 1 |
| weekend | -0.001004557 | 0 |
| cat_bills | -0.001187606 | 0 |
| category_deviation | -0.001791256 | 2 |

## Interpretation and reproduction

First means the earliest attempt of a labelled incident. Incident IDs identify training weights and evaluation groups only. They never enter the prediction matrix. The comparison includes all 600,000 V1 events. January–February fits, March 1–20 calibrates log odds and March 21–April 16 selects. All labels used for fitting and selection had matured by June 1. May is retrospective. June was previously examined. Use fresh data to judge transfer.

Each variant uses 170 boosting rounds. d is depth and w is the weight on first fraudulent attempts (all other weights 1). History uses the D inputs plus historical payer, category, device, pair and recipient context. Reports adds distinct previously confirmed payers at this recipient and a smoothed ratio. Reports must be available strictly before scoring. No current status or label is used. Every candidate sets a 0.35% validation false-positive ceiling versus the original 0.5%. Select by first hits plus all true positives, breaking ties by AP.

Threshold metrics include the policy change. Compare P250, R250, first_at_250 and INR250 for equal review volume. Recall at fixed FPR is retrospective. PR_AUC is trapezoidal. ECE uses ten equal-frequency bins. Bootstrap intervals resample June payers in pairs 2,000 times conditional on fixed models. Permutation is diagnostic only as related features may become inconsistent. Latency includes calibrated prediction on prepared single rows, 50 warmups then 300 timings, excluding feature retrieval and network.

Run first_payment.py, first_compare.py, then first_report.py with the backend interpreter. The local comparison/first_payment folder contains research artifacts and a derived offline feature cache. The bundle expects its exact feature order and train.predict for calibration. No online feature integration or production promotion is included.
