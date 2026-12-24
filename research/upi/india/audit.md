# India UPI V1 | Pre-training audit

Payment and scenario summaries use rupees. Feature names ending in _paise retain paise. All shares are percentages unless stated. No model was trained.

## Payment mix

| Group | Rows | Volume% | Mean | Median | P95 | Value% | Failed% | Fraud | Fraud% |
|---|---|---|---|---|---|---|---|---|---|
| P2M | 378597 | 63.099 | 617.55 | 200 | 2261 | 29.624 | 3.1485 | 909 | 0.2401 |
| P2P | 221403 | 36.901 | 2508.7 | 1200 | 8800 | 70.376 | 3.1838 | 778 | 0.3514 |

## Months

| Group | Rows | Volume% | Mean | Median | P95 | Value% | Failed% | Fraud | Fraud% |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 95382 | 15.897 | 1325.9 | 400 | 5300 | 16.024 | 3.1987 | 292 | 0.30614 |
| 2 | 88838 | 14.806 | 1303.3 | 400 | 5287.4 | 14.67 | 3.0696 | 242 | 0.27241 |
| 3 | 101465 | 16.911 | 1290.5 | 400 | 5270 | 16.591 | 3.1597 | 247 | 0.24343 |
| 4 | 101319 | 16.887 | 1310.8 | 400 | 5280 | 16.827 | 3.2195 | 290 | 0.28622 |
| 5 | 108211 | 18.035 | 1331.5 | 400 | 5374.6 | 18.256 | 3.2566 | 322 | 0.29757 |
| 6 | 104785 | 17.464 | 1327.9 | 400 | 5400 | 17.631 | 3.0529 | 294 | 0.28057 |

## Chronological partitions

| Group | Rows | Volume% | Mean | Median | P95 | Value% | Failed% | Fraud | Fraud% |
|---|---|---|---|---|---|---|---|---|---|
| development | 387004 | 64.501 | 1307.5 | 400 | 5290 | 64.113 | 3.1643 | 1071 | 0.27674 |
| test | 104785 | 17.464 | 1327.9 | 400 | 5400 | 17.631 | 3.0529 | 294 | 0.28057 |
| validation | 108211 | 18.035 | 1331.5 | 400 | 5374.6 | 18.256 | 3.2566 | 322 | 0.29757 |

## Initiation

| Group | Rows | Volume% | Mean | Median | P95 | Value% | Failed% | Fraud | Fraud% |
|---|---|---|---|---|---|---|---|---|---|
| direct | 177545 | 29.591 | 2226.2 | 1000 | 8087.9 | 50.081 | 3.2138 | 560 | 0.31541 |
| intent | 111506 | 18.584 | 1098.2 | 307 | 4453.8 | 15.515 | 3.1451 | 241 | 0.21613 |
| qr | 310949 | 51.825 | 873.22 | 250 | 3459.7 | 34.404 | 3.1375 | 886 | 0.28493 |

## Scenario outcomes

| Scenario | Attempts | Incidents | Payers | Median | Failed% | NewPayee% | UnfamiliarDevice% | GrossINR |
|---|---|---|---|---|---|---|---|---|
| account_takeover | 330 | 219 | 209 | 1510.5 | 16.667 | 64.242 | 13.939 | 1.1998e+06 |
| impersonation | 402 | 294 | 274 | 1790 | 5.4726 | 69.9 | 0.99502 | 1.6683e+06 |
| investment_scam | 259 | 187 | 179 | 2527 | 3.4749 | 69.884 | 0 | 1.489e+06 |
| merchant_scam | 270 | 196 | 192 | 300 | 5.9259 | 69.63 | 2.2222 | 2.8786e+05 |
| misdirected_qr | 251 | 183 | 178 | 440 | 3.5857 | 68.127 | 0.79681 | 2.6629e+05 |
| ordinary | 598313 | 0 | 6000 | 400 | 3.1509 | 47.877 | 1.0115 | 0 |
| unobserved_other | 175 | 121 | 120 | 320 | 3.4286 | 48.571 | 0.57143 | 2.0293e+05 |

## Recurrence

| Entity | Active | Recurring | Median | P95 | Max | RepeatEvents% |
|---|---|---|---|---|---|---|
| Payers | 6000 | 5999 | 73 | 263.05 | 1069 | 99 |
| Recipients | 24441 | 24201 | 12 | 70 | 7464 | 95.927 |
| Devices | 10099 | 9799 | 34 | 201 | 1039 | 98.317 |
| Pairs | 287570 | 71156 | 1 | 7 | 127 | 52.072 |

## Development only ranking, May distribution shift

| Feature | Unique | LegitMedian | FraudMedian | P99 | ROC | AP_high | AP_low | PSI |
|---|---|---|---|---|---|---|---|---|
| prior_1h | 6 | 0 | 0 | 2 | 0.63093 | 0.0067583 | 0.0021943 | 0.00012178 |
| seconds_since_prior | 206869 | 72257 | 29497 | 1.0449e+06 | 0.37275 | 0.0021551 | 0.0064436 | 0.038725 |
| amount_paise | 42291 | 40000 | 83300 | 1.365e+06 | 0.62583 | 0.0058773 | 0.0020452 | 0.00014842 |
| amount_to_prior_mean | 378218 | 0.36167 | 0.74126 | 13.772 | 0.6201 | 0.0049871 | 0.0020974 | 0.040341 |
| device_count | 683 | 34 | 28 | 313 | 0.46209 | 0.0027284 | 0.0036328 | 0.62092 |
| pair_count | 89 | 0 | 0 | 23 | 0.4024 | 0.0023692 | 0.0034752 | 0.18004 |
| prior_24h | 20 | 1 | 1 | 6 | 0.56964 | 0.0033319 | 0.0023831 | 0.00025735 |
| new_recipient | 2 | 1 | 1 | 1 | 0.57087 | 0.0032629 | 0.0024939 | 0.070659 |
| unfamiliar_device | 2 | 0 | 0 | 1 | 0.51848 | 0.0031671 | 0.0026692 | 0.0045479 |
| merchant | 2 | 1 | 1 | 1 | 0.45168 | 0.0025414 | 0.0031038 | 2.0429e-05 |
| prior_mean_paise | 361876 | 1.0562e+05 | 1.0919e+05 | 5.2837e+05 | 0.51665 | 0.0029794 | 0.0026991 | 0.078963 |
| hour_ist | 24 | 15 | 15 | 23 | 0.51192 | 0.0029173 | 0.0026907 | 0.000101 |
| recipient_24h | 61 | 0 | 0 | 35 | 0.53747 | 0.0029098 | 0.0025488 | 0.00042568 |
| intent | 2 | 0 | 0 | 1 | 0.47861 | 0.0026765 | 0.0028917 | 1.6715e-06 |
| account_age_days | 1918 | 910 | 884 | 1851 | 0.49603 | 0.0027568 | 0.0028804 | 0.022339 |
| prior_count | 701 | 39 | 36 | 335 | 0.49472 | 0.0028678 | 0.0028457 | 0.93899 |
| known_failures_24h | 4 | 0 | 0 | 1 | 0.51028 | 0.0028615 | 0.0027118 | 0.00042846 |
| weekend | 2 | 0 | 0 | 1 | 0.51503 | 0.0028592 | 0.0026879 | 0.00048269 |
| prior_30d | 207 | 20 | 20 | 124 | 0.50577 | 0.0028517 | 0.002764 | 0.085922 |
| qr | 2 | 1 | 1 | 1 | 0.49886 | 0.0027611 | 0.0027737 | 3.6165e-06 |
| cold_start | 2 | 0 | 0 | 1 | 0.50033 | 0.0027693 | 0.0027656 | 0.038457 |
| recipient_30d | 1264 | 6 | 6 | 920.97 | 0.49416 | 0.0025684 | 0.0027171 | 0.039478 |

Random ranking reference AP 0.002767. AP_high ranks larger values first, AP_low smaller values. ROC ranks larger first. PSI compares Jan–Apr with May using development quantile cuts or discrete bins and a frequency floor of 0.000001. Scores describe single fields, including overlapping signals.

## Development exposure

| Field | PositiveRows | Fraud | RateWhenPositive% | Otherwise% |
|---|---|---|---|---|
| cold_start | 5887 | 17 | 0.28877 | 0.27656 |
| new_recipient | 205111 | 719 | 0.35054 | 0.19352 |
| unfamiliar_device | 4887 | 53 | 1.0845 | 0.26641 |
| merchant | 244346 | 573 | 0.2345 | 0.34909 |
| qr | 200706 | 553 | 0.27553 | 0.27805 |
| intent | 71798 | 153 | 0.2131 | 0.29124 |
| prior_1h | 27451 | 353 | 1.2859 | 0.19969 |
| known_failures_24h | 12304 | 56 | 0.45514 | 0.27088 |

## Absolute Pearson correlation above 0.75

| Field | Other | Correlation |
|---|---|---|
| prior_30d | prior_count | 0.86043 |
| device_count | prior_count | 0.95386 |
| device_count | prior_30d | 0.82465 |
| recipient_30d | recipient_24h | 0.94229 |

## Delayed outcomes at midnight IST

| Date | Events | KnownLabels | MatureCohort | MatureFraud |
|---|---|---|---|---|
| 2025-05-01 | 387004 | 236569 | 236280 | 676 |
| 2025-06-01 | 495215 | 339579 | 339207 | 921 |
| 2025-07-01 | 600000 | 443264 | 442903 | 1239 |
| 2025-08-15 | 600000 | 600000 | 600000 | 1687 |

## Integrity and time ordering

Passed 600,000 event/result/label joins, uniqueness, key references, INR range, account dates, outcome timing, incident ownership and gross amount reconciliation. No missing cells or nonfinite features. Checked 1,000 seeded events independently against payer and recipient daily activity, prior mean when available and visible failed results.

Across split boundaries, 0 incidents overlap. June contains 4 events from payers unseen through May. June outcomes have been profiled, so reserve another simulation or partner sample for external evaluation.
