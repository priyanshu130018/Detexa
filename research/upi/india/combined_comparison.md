# First-payment detection | India UPI V1

Selected XGBoost bundle **combined_reports**. The incumbent is the unchanged D_XGBoost.joblib. Values in INR represent flagged simulated settled fraud, not savings. All rates below are fractions unless marked %.

## Validation candidates

| Setting | First_hits | TP | FP | AP | Value_recall |
|---|---|---|---|---|---|
| combined_history | 15 | 49 | 403 | 0.1182423 | 0.4053925 |
| combined_reports | 16 | 53 | 403 | 0.1245646 | 0.398516 |

## Stability at frozen thresholds

| Period | Model | AP | First_recall | Recall | FPR | INR_recall |
|---|---|---|---|---|---|---|
| select | original | 0.06577671 | 0.04487179 | 0.1805556 | 0.004999833 | 0.24285 |
| select | combined_reports | 0.1245646 | 0.1025641 | 0.2453704 | 0.004497617 | 0.398516 |
| May | original | 0.07470469 | 0.03139013 | 0.189441 | 0.005653959 | 0.2590039 |
| May | combined_reports | 0.16388 | 0.1165919 | 0.2639752 | 0.005533465 | 0.3818792 |
| June | original | 0.07201469 | 0.04716981 | 0.2006803 | 0.005828253 | 0.3818984 |
| June | combined_reports | 0.1206173 | 0.08018868 | 0.2278912 | 0.005627279 | 0.4178597 |

## June detailed comparison

| Metric | Original | Selected |
|---|---|---|
| rows | 104785 | 104785 |
| fraud | 294 | 294 |
| TP | 59 | 67 |
| FP | 609 | 588 |
| TN | 103882 | 103903 |
| FN | 235 | 227 |
| precision | 0.08832335 | 0.1022901 |
| recall | 0.2006803 | 0.2278912 |
| F1 | 0.1226611 | 0.1412013 |
| FPR | 0.005828253 | 0.005627279 |
| FP100k | 582.8253 | 562.7279 |
| AP | 0.07201469 | 0.1206173 |
| PR_AUC | 0.06956823 | 0.1199444 |
| ROC | 0.843419 | 0.862634 |
| Brier | 0.002695433 | 0.002613657 |
| ECE | 0.0003411465 | 0.0003255756 |
| total_INR | 782073.5 | 782073.5 |
| flagged_INR | 298672.6 | 326797 |
| value_recall | 0.3818984 | 0.4178597 |
| incidents | 212 | 212 |
| detected | 46 | 51 |
| incident_recall | 0.2169811 | 0.240566 |
| P250 | 0.156 | 0.192 |
| R250 | 0.1326531 | 0.1632653 |
| INR250 | 233187 | 299783.5 |
| recall_0.1pct | 0.1054422 | 0.1292517 |
| recall_0.5pct | 0.1938776 | 0.2176871 |
| recall_1pct | 0.2414966 | 0.3163265 |
| first_hits | 10 | 17 |
| first_recall | 0.04716981 | 0.08018868 |
| first_at_250 | 3 | 10 |
| first_gross_INR | 532096.3 | 532096.3 |
| first_flagged_INR | 80258.05 | 110908 |

## June by scenario

| Scenario | Attempts | Original_TP | New_TP | Original_recall | New_recall | Original_INR | New_INR |
|---|---|---|---|---|---|---|---|
| impersonation | 64 | 12 | 14 | 0.1875 | 0.21875 | 83772 | 101452 |
| misdirected_qr | 57 | 8 | 6 | 0.1403509 | 0.1052632 | 7667.57 | 8317 |
| investment_scam | 46 | 10 | 11 | 0.2173913 | 0.2391304 | 55795.23 | 56249.23 |
| account_takeover | 74 | 23 | 27 | 0.3108108 | 0.3648649 | 143703.8 | 147684.8 |
| merchant_scam | 45 | 6 | 9 | 0.1333333 | 0.2 | 7734 | 13094 |
| unobserved_other | 8 | 0 | 0 | 0 | 0 | 0 | 0 |

## Prediction latency in ms and calibration

| Model | Threshold | Raw_Brier | P50 | P95 | P99 |
|---|---|---|---|---|---|
| original | 0.03551838 | 0.002709292 | 1.07125 | 1.342845 | 1.448813 |
| combined_reports | 0.04212818 | None | 2.5929 | 3.445385 | 3.730021 |

## 95% paired change intervals in percentage points

| Measure | Low | High |
|---|---|---|
| First_recall | 0.4629096 | 6.481944 |
| Attempt_recall | -0.7300612 | 6.349339 |
| FPR | -0.07147811 | 0.0329518 |
| Value_recall | -0.8312408 | 9.331392 |

## June single-shuffle sensitivity

| Field | AP_drop | First_hits_lost |
|---|---|---|
| prior_1h | 0.06961762 | 1 |
| same_last_recipient | 0.03386227 | -1 |
| pair_count | 0.03179073 | 7 |
| recipient_30d | 0.01089287 | -2 |
| amount_paise | 0.01052421 | 1 |
| new_payer_share | 0.00928124 | 5 |
| confirmed_share | 0.008635133 | 3 |
| payer_acquisition_rate | 0.00431174 | -1 |
| device_share | 0.002239321 | -2 |
| recent_device_share | 0.002120833 | -1 |
| prior_confirmed_payers | 0.0008482829 | 1 |
| new_share_30d | 0.000728618 | 0 |

## Interpretation and reproduction

First means the earliest attempt of a labelled incident. Incident IDs identify training weights and evaluation groups only. They never enter the prediction matrix. The comparison includes all 600,000 V1 events. January–February fits, March 1–20 calibrates log odds and March 21–April 16 selects. All labels used for fitting and selection had matured by June 1. May is retrospective. June was previously examined. Use fresh data to judge transfer.

This third experiment follows inspection of June for two earlier revisions. June is exploratory. Logistic calibration on March 1–20 combines logits from the original XGBoost and the two validation winners with either zero or two time-visible report signals. Choose first hits plus detected attempts, then AP, at a 0.45% validation FPR ceiling. No separate raw probability exists for the combined score. Shuffles cover selected fields only.

Threshold metrics include the policy change. Compare P250, R250, first_at_250 and INR250 for equal review volume. Recall at fixed FPR is retrospective. PR_AUC is trapezoidal. ECE uses ten equal-frequency bins. Bootstrap intervals resample June payers in pairs 2,000 times conditional on fixed models. Permutation is diagnostic only as related features may become inconsistent. Latency includes calibrated prediction on prepared single rows, 50 warmups then 300 timings, excluding feature retrieval and network.

Run first_payment.py, rolling_payment.py, combine.py, first_compare.py --combined and first_report.py --combined. Use combine.risk with the saved feature order and threshold. The reports variant requires confirmed payer counts strictly before scoring. Never substitute future dispositions. Only offline artifacts were produced.

Both models and thresholds were frozen before generating another V1 cohort with seed 20261218. This tests repeatability under the same simulator. Run replication.py and regenerate this report to repeat the check.

## Fresh synthetic cohort, June

| Metric | Original | Selected |
|---|---|---|
| rows | 104696 | 104696 |
| fraud | 299 | 299 |
| TP | 59 | 74 |
| FP | 618 | 558 |
| TN | 103779 | 103839 |
| FN | 240 | 225 |
| precision | 0.08714919 | 0.1170886 |
| recall | 0.1973244 | 0.2474916 |
| F1 | 0.1209016 | 0.1589689 |
| FPR | 0.00591971 | 0.005344981 |
| FP100k | 591.971 | 534.4981 |
| AP | 0.05486266 | 0.09927469 |
| PR_AUC | 0.05272902 | 0.09755278 |
| ROC | 0.8175396 | 0.8448769 |
| Brier | 0.00277218 | 0.002700437 |
| ECE | 0.0002557454 | 0.0002238896 |
| total_INR | 765456.8 | 765456.8 |
| flagged_INR | 317240.4 | 393409.1 |
| value_recall | 0.4144458 | 0.5139534 |
| incidents | 203 | 203 |
| detected | 48 | 60 |
| incident_recall | 0.2364532 | 0.2955665 |
| P250 | 0.128 | 0.192 |
| R250 | 0.1070234 | 0.1605351 |
| INR250 | 243605.5 | 317091.4 |
| recall_0.1pct | 0.08361204 | 0.1337793 |
| recall_0.5pct | 0.1906355 | 0.2408027 |
| recall_1pct | 0.2341137 | 0.3143813 |
| first_hits | 9 | 23 |
| first_recall | 0.04433498 | 0.1133005 |
| first_at_250 | 5 | 9 |
| first_gross_INR | 486613 | 486613 |
| first_flagged_INR | 81731.34 | 152164.9 |

## Fresh cohort by scenario

| Scenario | Attempts | Original_TP | New_TP | Original_recall | New_recall | Original_INR | New_INR |
|---|---|---|---|---|---|---|---|
| investment_scam | 62 | 20 | 23 | 0.3225806 | 0.3709677 | 130376.3 | 138849 |
| merchant_scam | 56 | 7 | 10 | 0.125 | 0.1785714 | 20184.8 | 34200.1 |
| impersonation | 59 | 13 | 17 | 0.220339 | 0.2881356 | 52562.73 | 84217.45 |
| unobserved_other | 26 | 0 | 0 | 0 | 0 | 0 | 0 |
| misdirected_qr | 53 | 6 | 8 | 0.1132075 | 0.1509434 | 35160.56 | 39655.56 |
| account_takeover | 43 | 13 | 16 | 0.3023256 | 0.372093 | 78956 | 96487 |
