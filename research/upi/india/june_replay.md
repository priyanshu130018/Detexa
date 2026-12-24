# Completed June UPI replay

Source: demo-abceac701bae467b900d357dadd9f727-june.csv. All 104,785 June 2025 IST requests matched one score pair and a mature outcome. Last label available 2025-08-14 23:58:04+05:30. No training history is counted in these metrics.

Attempt recall includes failed fraud attempts. The first payment is the first fraudulent attempt in a simulated incident. Fraud value includes settled fraudulent payments only. Rates are fractions. Values are INR. No money was actually blocked or recovered.

| Measure | Original D | Improved |
|---|---:|---:|
| rows | 104785 | 104785 |
| fraud | 294 | 294 |
| TP | 59 | 67 |
| FP | 609 | 588 |
| TN | 103882 | 103903 |
| FN | 235 | 227 |
| precision | 0.08832335 | 0.10229008 |
| recall | 0.20068027 | 0.22789116 |
| F1 | 0.12266112 | 0.14120126 |
| FPR | 0.00582825 | 0.00562728 |
| FP100k | 582.8253151 | 562.72789044 |
| AP | 0.07201469 | 0.1206173 |
| PR_AUC | 0.06956823 | 0.11994444 |
| ROC | 0.84341899 | 0.86263404 |
| Brier | 0.00269543 | 0.00261366 |
| ECE | 0.00034115 | 0.00032558 |
| total_INR | 782,073.47 | 782,073.47 |
| flagged_INR | 298,672.59 | 326,796.99 |
| value_recall | 0.38189838 | 0.41785971 |
| incidents | 212 | 212 |
| detected | 46 | 51 |
| incident_recall | 0.21698113 | 0.24056604 |
| P250 | 0.156 | 0.192 |
| R250 | 0.13265306 | 0.16326531 |
| INR250 | 233,187.03 | 299,783.53 |
| recall_0.1pct | 0.10544218 | 0.1292517 |
| recall_0.5pct | 0.19387755 | 0.21768707 |
| recall_1pct | 0.2414966 | 0.31632653 |
| first_hits | 10 | 17 |
| first_recall | 0.04716981 | 0.08018868 |
| first_at_250 | 3 | 10 |
| first_gross_INR | 532,096.32 | 532,096.32 |
| first_flagged_INR | 80,258.05 | 110,908.02 |
| threshold | 0.03551838 | 0.04212818 |

## By scenario

| Scenario | Attempts | Original caught | Improved caught | Original INR | Improved INR |
|---|---:|---:|---:|---:|---:|
| impersonation | 64 | 12 | 14 | 83,772.00 | 101,452.00 |
| misdirected_qr | 57 | 8 | 6 | 7,667.57 | 8,317.00 |
| investment_scam | 46 | 10 | 11 | 55,795.23 | 56,249.23 |
| account_takeover | 74 | 23 | 27 | 143,703.79 | 147,684.76 |
| merchant_scam | 45 | 6 | 9 | 7,734.00 | 13,094.00 |
| unobserved_other | 8 | 0 | 0 | 0.00 | 0.00 |

## Alert overlap

| Flagged by | Fraud attempts | First attempts | Legitimate | Fraud INR |
|---|---:|---:|---:|---:|
| both | 51 | 8 | 255 | 284,960.53 |
| original_only | 8 | 2 | 354 | 13,712.06 |
| improved_only | 16 | 9 | 333 | 41,836.46 |

## June false alerts and opening attempts by segment

| Segment | Legitimate | Original FP | Improved FP | Opening attempts | Original first hits | Improved first hits |
|---|---:|---:|---:|---:|---:|---:|
| P2P | 38491 | 391 | 426 | 96 | 10 | 16 |
| P2M | 66000 | 218 | 162 | 116 | 0 | 1 |
| New recipient | 39210 | 302 | 381 | 183 | 10 | 17 |
| Repeat recipient | 65281 | 307 | 207 | 29 | 0 | 0 |
| Active within 1h | 7310 | 416 | 292 | 8 | 2 | 2 |
| No prior activity within 1h | 97181 | 193 | 296 | 204 | 8 | 15 |
| Unfamiliar device | 548 | 15 | 14 | 1 | 0 | 0 |

June V1 was previously inspected during model development. This checks live replay behaviour on synthetic data and is not an independent validation.
