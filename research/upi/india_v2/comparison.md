# Detexa India UPI V2 results

**Validation choice — E_XGB**. All 28 policies were frozen before scoring November–December 2025.

January–June supplied 1,448,150 training requests with 4,892 fraudulent attempts. F excludes follow-up fraud from fitting. July supplies Platt calibration for all-attempt fraud. August supplies selection and the lowest threshold below or at 0.30% legitimate false alerts, keeping ties together. September–October allow 60-day labels to mature and contribute historical inputs. This is retrospective fitting using pre-November labels. No November or December outcomes informed the policy. As time advances, previously confirmed reports are available to later predictions.

A uses amount, payment type, initiation, hour and weekday. B adds customer behaviour to A. C adds recipient intelligence to A. D adds category and verification to C, across both payment types. E uses all 28 fields. F uses E inputs for opening fraud versus legitimate requests. G averages raw margins within each family using 45% E, 35% F, 10% C and 10% D before calibration. Categories are one-hot encoded. LR uses log1p and standardization. The comparison uses fixed hyperparameters and a single seed.

The selection score is the mean of overall, first-attempt and settled-value recall. AP breaks ties. First means the earliest attempt per incident including failed attempts. INR counts only settled fraud. Rates below are percentages, AP and area metrics are fractions. FP counts legitimate requests flagged.

536,850 test requests, 1,846 fraudulent attempts, 1,310 incidents, ₹5,420,220.70 settled fraud.

## All policies in validation order

| Model | Val score | Test score | Precision | Recall | First | FP | FPR % | Flagged INR | Value % | AP | PR AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E_XGB | 18.20 | 18.53 | 19.03 | 19.83 | 5.11 | 1557 | 0.291 | 1,660,795.02 | 30.64 | 0.1196 | 0.1194 |
| E_LGBM | 17.78 | 17.44 | 19.16 | 19.66 | 5.50 | 1532 | 0.286 | 1,472,598.40 | 27.17 | 0.1173 | 0.117 |
| E_Cat | 16.74 | 18.47 | 20.35 | 21.24 | 5.42 | 1534 | 0.287 | 1,559,197.59 | 28.77 | 0.1239 | 0.1236 |
| E_LR | 14.56 | 14.54 | 13.81 | 14.36 | 5.50 | 1654 | 0.309 | 1,288,955.82 | 23.78 | 0.0717 | 0.0714 |
| G_XGB | 14.24 | 13.86 | 12.31 | 11.48 | 9.62 | 1510 | 0.282 | 1,110,209.80 | 20.48 | 0.0567 | 0.0565 |
| G_Cat | 13.82 | 15.11 | 14.56 | 13.60 | 9.62 | 1473 | 0.275 | 1,199,202.51 | 22.12 | 0.0709 | 0.0706 |
| C_Cat | 13.63 | 14.74 | 13.50 | 14.41 | 6.34 | 1704 | 0.319 | 1,271,677.93 | 23.46 | 0.0596 | 0.0592 |
| G_LGBM | 13.28 | 12.95 | 11.74 | 10.89 | 9.54 | 1511 | 0.282 | 998,683.45 | 18.43 | 0.0558 | 0.0555 |
| D_XGB | 13.28 | 13.58 | 13.20 | 13.49 | 5.65 | 1637 | 0.306 | 1,170,847.03 | 21.60 | 0.0615 | 0.0612 |
| C_XGB | 12.82 | 14.59 | 13.32 | 14.03 | 5.95 | 1686 | 0.315 | 1,289,024.03 | 23.78 | 0.0625 | 0.0621 |
| G_LR | 12.76 | 13.91 | 11.74 | 10.94 | 9.01 | 1519 | 0.284 | 1,180,563.42 | 21.78 | 0.0457 | 0.0455 |
| D_Cat | 12.62 | 14.96 | 14.52 | 14.95 | 6.26 | 1625 | 0.304 | 1,282,937.22 | 23.67 | 0.0628 | 0.0625 |
| F_XGB | 12.53 | 10.64 | 8.69 | 7.96 | 10.15 | 1544 | 0.289 | 748,323.71 | 13.81 | 0.027 | 0.0268 |
| C_LGBM | 12.48 | 14.36 | 13.36 | 13.71 | 6.41 | 1641 | 0.307 | 1,243,887.91 | 22.95 | 0.0594 | 0.0591 |
| C_LR | 12.19 | 11.37 | 11.53 | 11.48 | 4.66 | 1627 | 0.304 | 973,197.57 | 17.95 | 0.0512 | 0.0508 |
| D_LR | 12.12 | 12.83 | 12.35 | 12.46 | 5.34 | 1632 | 0.305 | 1,121,504.58 | 20.69 | 0.0548 | 0.0543 |
| D_LGBM | 11.91 | 13.80 | 13.00 | 13.27 | 5.95 | 1639 | 0.306 | 1,201,367.89 | 22.16 | 0.0611 | 0.0608 |
| F_LGBM | 10.97 | 10.17 | 8.46 | 7.69 | 9.85 | 1537 | 0.287 | 702,948.08 | 12.97 | 0.0286 | 0.0282 |
| F_LR | 10.57 | 10.11 | 7.90 | 7.10 | 9.31 | 1527 | 0.285 | 753,855.09 | 13.91 | 0.0259 | 0.0257 |
| F_Cat | 10.56 | 10.78 | 9.04 | 8.13 | 10.46 | 1509 | 0.282 | 745,920.73 | 13.76 | 0.0276 | 0.0273 |
| B_Cat | 10.28 | 10.99 | 11.09 | 11.27 | 1.60 | 1667 | 0.312 | 1,089,852.42 | 20.11 | 0.0431 | 0.0429 |
| B_LGBM | 9.74 | 9.96 | 10.90 | 10.78 | 1.22 | 1627 | 0.304 | 968,891.52 | 17.88 | 0.0456 | 0.0454 |
| B_XGB | 9.62 | 10.31 | 10.24 | 10.89 | 1.37 | 1762 | 0.329 | 1,011,805.09 | 18.67 | 0.0408 | 0.0406 |
| A_LGBM | 7.27 | 5.24 | 1.50 | 1.30 | 1.45 | 1579 | 0.295 | 702,561.55 | 12.96 | 0.0069 | 0.0069 |
| A_XGB | 6.47 | 4.41 | 1.46 | 1.25 | 1.45 | 1556 | 0.291 | 570,579.62 | 10.53 | 0.0069 | 0.0069 |
| B_LR | 6.27 | 6.65 | 4.79 | 4.55 | 2.14 | 1670 | 0.312 | 719,234.89 | 13.27 | 0.0206 | 0.0205 |
| A_Cat | 5.85 | 5.03 | 1.70 | 1.52 | 1.76 | 1622 | 0.303 | 639,944.74 | 11.81 | 0.0072 | 0.0071 |
| A_LR | 2.84 | 2.54 | 1.64 | 1.46 | 1.76 | 1621 | 0.303 | 237,869.98 | 4.39 | 0.0069 | 0.0068 |

## Sampling uncertainty

1,000 paired bootstrap draws per grouping. Comparison against E_LGBM. Intervals describe this simulation only and do not cover generator assumptions or selection uncertainty.

| Resample unit | Metric | Winner 95% interval (%) | Difference 95% interval (pp) |
|---|---|---|---|
| customer | Selection score |  | -0.110 to +2.539 |
| customer | Recall | 17.941 to 21.853 | -0.721 to +1.004 |
| customer | First recall | 3.898 to 6.304 | -1.185 to +0.377 |
| customer | INR recall | 24.508 to 36.464 | +0.771 to +7.033 |
| customer | FPR | 0.277 to 0.307 | -0.005 to +0.013 |
| incident | Selection score |  | -0.108 to +2.539 |
| incident | Recall | 17.798 to 21.818 | -0.642 to +0.912 |
| incident | First recall | 3.905 to 6.377 | -1.166 to +0.387 |
| incident | INR recall | 24.934 to 36.588 | +0.849 to +7.226 |

## Sampling uncertainty

1,000 paired bootstrap draws per grouping. Comparison against E_Cat. Intervals describe this simulation only and do not cover generator assumptions or selection uncertainty.

| Resample unit | Metric | Winner 95% interval (%) | Difference 95% interval (pp) |
|---|---|---|---|
| customer | Selection score |  | -1.185 to +1.631 |
| customer | Recall | 17.941 to 21.853 | -2.430 to -0.557 |
| customer | First recall | 3.898 to 6.304 | -1.218 to +0.469 |
| customer | INR recall | 24.508 to 36.464 | -0.617 to +5.590 |
| customer | FPR | 0.277 to 0.307 | -0.005 to +0.014 |
| incident | Selection score |  | -1.176 to +1.486 |
| incident | Recall | 17.798 to 21.818 | -2.321 to -0.536 |
| incident | First recall | 3.905 to 6.377 | -1.150 to +0.548 |
| incident | INR recall | 24.934 to 36.588 | -0.634 to +5.454 |

## Fixed alert budget and performance

Top 250 over the whole test period with chronological tie breaking. Timings are local sequential predictions on encoded input including calibration, 100 measurements after 20 warmups. They exclude Redis, feature generation and transport. Batch and single-row probabilities checked to absolute tolerance 0.00001.

| Model | Precision@250 | Recall@250 | First hits@250 | INR@250 | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|---|---|
| E_XGB | 48.80 | 6.61 | 7 | 652,703.82 | 0.4332 | 0.5235 | 0.5991 |
| E_LGBM | 49.20 | 6.66 | 7 | 576,908.87 | 0.491 | 0.5753 | 0.7076 |
| E_Cat | 49.20 | 6.66 | 9 | 479,165.39 | 0.7394 | 0.9372 | 1.004 |
| E_LR | 33.60 | 4.55 | 11 | 495,394.07 | 0.277 | 0.3147 | 0.4443 |
| G_XGB | 24.00 | 3.25 | 34 | 501,828.28 | 1.5566 | 1.9471 | 2.2098 |
| G_Cat | 32.40 | 4.39 | 34 | 534,266.83 | 2.8252 | 3.2403 | 3.4524 |
| C_Cat | 27.60 | 3.74 | 9 | 252,757.33 | 0.6884 | 0.8421 | 0.9256 |
| G_LGBM | 20.80 | 2.82 | 35 | 436,029.89 | 1.9914 | 2.2966 | 2.5927 |
| D_XGB | 26.80 | 3.63 | 10 | 491,814.21 | 0.3494 | 0.4325 | 0.543 |
| C_XGB | 28.80 | 3.90 | 13 | 505,849.76 | 0.3204 | 0.3711 | 0.3986 |
| G_LR | 22.00 | 2.98 | 30 | 482,667.46 | 1.0786 | 1.2872 | 1.474 |
| D_Cat | 27.60 | 3.74 | 8 | 367,513.33 | 0.8101 | 1.0623 | 1.1016 |
| F_XGB | 13.60 | 1.84 | 32 | 302,539.19 | 0.5974 | 0.8132 | 0.9424 |
| C_LGBM | 28.40 | 3.85 | 9 | 284,337.66 | 0.5243 | 0.6278 | 0.7539 |
| C_LR | 25.60 | 3.47 | 8 | 295,874.54 | 0.2659 | 0.2924 | 0.3984 |
| D_LR | 28.40 | 3.85 | 9 | 350,797.34 | 0.2732 | 0.3303 | 0.403 |
| D_LGBM | 28.40 | 3.85 | 9 | 259,293.66 | 0.5127 | 0.6722 | 0.7376 |
| F_LGBM | 17.20 | 2.33 | 42 | 393,358.00 | 0.5894 | 0.6324 | 0.6612 |
| F_LR | 16.00 | 2.17 | 38 | 397,020.67 | 0.3318 | 0.3689 | 0.4138 |
| F_Cat | 15.60 | 2.11 | 38 | 281,277.26 | 0.7444 | 0.8968 | 0.9794 |
| B_Cat | 20.80 | 2.82 | 7 | 485,437.41 | 0.654 | 0.7259 | 0.7718 |
| B_LGBM | 22.40 | 3.03 | 8 | 439,053.83 | 0.5028 | 0.6367 | 0.8587 |
| B_XGB | 20.00 | 2.71 | 8 | 468,920.09 | 0.3745 | 0.4961 | 0.8003 |
| A_LGBM | 1.20 | 0.16 | 3 | 83,974.81 | 0.5582 | 0.6133 | 0.6791 |
| A_XGB | 2.00 | 0.27 | 5 | 138,743.81 | 0.3768 | 0.5104 | 0.6567 |
| B_LR | 9.60 | 1.30 | 6 | 224,690.48 | 0.266 | 0.2982 | 0.3135 |
| A_Cat | 1.60 | 0.22 | 4 | 104,763.44 | 0.6426 | 0.7195 | 0.7418 |
| A_LR | 3.20 | 0.43 | 8 | 142,876.44 | 0.2807 | 0.3068 | 0.332 |

See [test.csv](test.csv) for confusion counts, incident and segment recall, ROC AUC, Brier score, ten equal-count bin ECE, and recall at matched FPR. Matched FPR metrics are retrospective curve summaries only. The frozen thresholds are used for the main comparison. See [scenarios.csv](scenarios.csv) for each fraud type and [selection.json](selection.json) for the full feature lists and calibration parameters.

Reproduce in order with fit.py, compare.py and report.py using Python 3.11, NumPy 1.26.4, pandas 2.2.2, PyArrow 19.0.1, scikit-learn 1.7.2, XGBoost 2.0.3, LightGBM 4.7.0 and CatBoost 1.2.10. Local models and aligned score arrays are in the dataset models directory.
