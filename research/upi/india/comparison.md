# Detexa India UPI V1 | 20-model evaluation

**Shadow candidate: D XGBoost.** It led validation average precision (AP). On June replay it flagged 59 of 294 attempts and 38.19% of settled simulated fraud value. Of 212 incidents, 46 had a flagged payment but only 10 were flagged on the first attempt. Its 0.583% false-positive rate exceeded the validation budget. Do not automate declines from this evidence.

**Value challenger: C LightGBM.** At the same retrospective 250-alert capacity it flagged ₹247,127 versus ₹233,187 for D XGBoost. At frozen thresholds it generated 1,033 false positives versus 609. D CatBoost had higher frozen precision with 492 false positives. June comparisons are descriptive, not policy selection.

## Design

All seven input CSVs matched the V1 manifest. January–February fit (184,220 rows, 534 positives), March 1–20 logistic calibration of log odds (65,168 / 171), March 21–April 16 model selection and policy (89,819 / 216). All labels used were available by June 1 IST after the 45-day delay. April 17–30 supplies history only. May is a retrospective stability check because some selection labels matured during May. June is later synthetic replay, previously profiled. No incident crosses periods. No retraining after selection.

Fixed settings, seed 42, no resampling or tuning. Choose highest selection AP. Each threshold admits at most 0.5% of selection negatives, excluding boundary ties. Gross INR covers settled fraudulent payments only. Attempt recall includes failures. A flagged incident needs one flagged fraud attempt. Shares are fractions unless marked %. No amount is a measured saving.

A uses seven context fields. B adds nine payer features. C adds four recipient fields. D adds two device fields. E removes prior_count, device_count, pair_count and recipient_30d from D to test drift and redundancy. See metrics.json for exact order, thresholds, confusion matrices and categories for every period.

## Ranking over time

| Model | SelectionAP | MayAP | JuneAP | JunePR_AUC | JuneROC | MayValue% | JuneValue% |
|---|---|---|---|---|---|---|---|
| A_Logistic | 0.00597412 | 0.00690695 | 0.00469153 | 0.00457217 | 0.583853 | 35.4012 | 24.1 |
| A_XGBoost | 0.00473593 | 0.0054609 | 0.00494097 | 0.00473407 | 0.614877 | 12.804 | 9.05363 |
| A_LightGBM | 0.0038136 | 0.00489602 | 0.00469114 | 0.00444343 | 0.597589 | 8.24667 | 4.94621 |
| A_CatBoost | 0.00535674 | 0.00652198 | 0.00541271 | 0.00529836 | 0.646447 | 13.4374 | 12.6901 |
| B_Logistic | 0.00870255 | 0.0127752 | 0.0100364 | 0.00988237 | 0.684429 | 26.0112 | 14.4286 |
| B_XGBoost | 0.0133588 | 0.0156446 | 0.0122169 | 0.0119625 | 0.709451 | 21.0494 | 17.6561 |
| B_LightGBM | 0.0133757 | 0.00860696 | 0.00802747 | 0.00748272 | 0.655004 | 19.1597 | 17.8876 |
| B_CatBoost | 0.0137909 | 0.0181078 | 0.0134093 | 0.0131544 | 0.698969 | 21.6907 | 23.9216 |
| C_Logistic | 0.00995002 | 0.0135703 | 0.0115738 | 0.0114402 | 0.778583 | 29.6129 | 20.0206 |
| C_XGBoost | 0.062076 | 0.0665878 | 0.0654162 | 0.0630254 | 0.842298 | 25.0382 | 37.7947 |
| C_LightGBM | 0.0316457 | 0.0328221 | 0.0421049 | 0.0400983 | 0.826946 | 28.0346 | 40.0789 |
| C_CatBoost | 0.0436166 | 0.052628 | 0.0526935 | 0.0510034 | 0.830161 | 24.7071 | 38.3648 |
| D_Logistic | 0.0107279 | 0.0204804 | 0.0119591 | 0.0117852 | 0.777527 | 27.7898 | 10.5964 |
| D_XGBoost | 0.0657767 | 0.0747047 | 0.0720147 | 0.0695682 | 0.843419 | 25.9004 | 38.1898 |
| D_LightGBM | 0.0322678 | 0.0416573 | 0.042925 | 0.0408848 | 0.832295 | 24.8124 | 38.2076 |
| D_CatBoost | 0.0440564 | 0.059499 | 0.0623564 | 0.0604338 | 0.837583 | 26.7114 | 32.6371 |
| E_Logistic | 0.0091708 | 0.0129099 | 0.0109046 | 0.0107667 | 0.76762 | 27.6901 | 7.54379 |
| E_XGBoost | 0.0356949 | 0.032027 | 0.0275157 | 0.026432 | 0.8208 | 17.818 | 26.6747 |
| E_LightGBM | 0.0183968 | 0.028573 | 0.0301716 | 0.0283098 | 0.807092 | 16.0268 | 28.2401 |
| E_CatBoost | 0.0254809 | 0.0303959 | 0.0265439 | 0.0257818 | 0.794384 | 17.5254 | 26.7353 |

## June frozen decisions

| Model | TP | FP | FN | TN | precision | recall | F1 | FPR | FP100k |
|---|---|---|---|---|---|---|---|---|---|
| A_Logistic | 7 | 581 | 287 | 103910 | 0.0119048 | 0.0238095 | 0.015873 | 0.00556029 | 556.029 |
| A_XGBoost | 4 | 440 | 290 | 104051 | 0.00900901 | 0.0136054 | 0.0108401 | 0.00421089 | 421.089 |
| A_LightGBM | 3 | 540 | 291 | 103951 | 0.00552486 | 0.0102041 | 0.00716846 | 0.00516791 | 516.791 |
| A_CatBoost | 5 | 564 | 289 | 103927 | 0.00878735 | 0.0170068 | 0.0115875 | 0.00539759 | 539.759 |
| B_Logistic | 13 | 589 | 281 | 103902 | 0.0215947 | 0.0442177 | 0.0290179 | 0.00563685 | 563.685 |
| B_XGBoost | 21 | 556 | 273 | 103935 | 0.0363951 | 0.0714286 | 0.0482204 | 0.00532103 | 532.103 |
| B_LightGBM | 20 | 1006 | 274 | 103485 | 0.0194932 | 0.0680272 | 0.030303 | 0.00962762 | 962.762 |
| B_CatBoost | 20 | 574 | 274 | 103917 | 0.03367 | 0.0680272 | 0.045045 | 0.0054933 | 549.33 |
| C_Logistic | 21 | 1034 | 273 | 103457 | 0.0199052 | 0.0714286 | 0.0311342 | 0.00989559 | 989.559 |
| C_XGBoost | 57 | 615 | 237 | 103876 | 0.0848214 | 0.193878 | 0.118012 | 0.00588567 | 588.567 |
| C_LightGBM | 56 | 1033 | 238 | 103458 | 0.0514233 | 0.190476 | 0.0809834 | 0.00988602 | 988.602 |
| C_CatBoost | 59 | 639 | 235 | 103852 | 0.0845272 | 0.20068 | 0.118952 | 0.00611536 | 611.536 |
| D_Logistic | 20 | 976 | 274 | 103515 | 0.0200803 | 0.0680272 | 0.0310078 | 0.00934052 | 934.052 |
| D_XGBoost | 59 | 609 | 235 | 103882 | 0.0883234 | 0.20068 | 0.122661 | 0.00582825 | 582.825 |
| D_LightGBM | 48 | 633 | 246 | 103858 | 0.0704846 | 0.163265 | 0.0984615 | 0.00605794 | 605.794 |
| D_CatBoost | 53 | 492 | 241 | 103999 | 0.0972477 | 0.180272 | 0.126341 | 0.00470854 | 470.854 |
| E_Logistic | 8 | 578 | 286 | 103913 | 0.0136519 | 0.0272109 | 0.0181818 | 0.00553158 | 553.158 |
| E_XGBoost | 34 | 561 | 260 | 103930 | 0.0571429 | 0.115646 | 0.0764904 | 0.00536888 | 536.888 |
| E_LightGBM | 31 | 541 | 263 | 103950 | 0.0541958 | 0.105442 | 0.0715935 | 0.00517748 | 517.748 |
| E_CatBoost | 39 | 581 | 255 | 103910 | 0.0629032 | 0.132653 | 0.0853392 | 0.00556029 | 556.029 |

## June value and incident detection

| Model | flagged_INR | value_recall | detected | incident_recall | P250 | R250 | INR250 |
|---|---|---|---|---|---|---|---|
| A_Logistic | 188480 | 0.241 | 7 | 0.0330189 | 0.016 | 0.0136054 | 155613 |
| A_XGBoost | 70806 | 0.0905363 | 4 | 0.0188679 | 0.008 | 0.00680272 | 29487 |
| A_LightGBM | 38683 | 0.0494621 | 3 | 0.0141509 | 0.008 | 0.00680272 | 29487 |
| A_CatBoost | 99246 | 0.126901 | 5 | 0.0235849 | 0.008 | 0.00680272 | 29487 |
| B_Logistic | 112843 | 0.144286 | 11 | 0.0518868 | 0.012 | 0.0102041 | 760 |
| B_XGBoost | 138084 | 0.176561 | 21 | 0.0990566 | 0.04 | 0.0340136 | 112251 |
| B_LightGBM | 139895 | 0.178876 | 18 | 0.0849057 | 0.02 | 0.0170068 | 19685 |
| B_CatBoost | 187085 | 0.239216 | 16 | 0.0754717 | 0.044 | 0.037415 | 112873 |
| C_Logistic | 156576 | 0.200206 | 20 | 0.0943396 | 0.004 | 0.00340136 | 45103 |
| C_XGBoost | 295583 | 0.377947 | 44 | 0.207547 | 0.152 | 0.129252 | 223524 |
| C_LightGBM | 313446 | 0.400789 | 44 | 0.207547 | 0.112 | 0.0952381 | 247127 |
| C_CatBoost | 300041 | 0.383648 | 48 | 0.226415 | 0.156 | 0.132653 | 201858 |
| D_Logistic | 82871.9 | 0.105964 | 19 | 0.0896226 | 0.016 | 0.0136054 | 45413 |
| D_XGBoost | 298673 | 0.381898 | 46 | 0.216981 | 0.156 | 0.132653 | 233187 |
| D_LightGBM | 298812 | 0.382076 | 41 | 0.193396 | 0.12 | 0.102041 | 210006 |
| D_CatBoost | 255246 | 0.326371 | 44 | 0.207547 | 0.132 | 0.112245 | 207208 |
| E_Logistic | 58998 | 0.0754379 | 6 | 0.0283019 | 0.008 | 0.00680272 | 660 |
| E_XGBoost | 208616 | 0.266747 | 30 | 0.141509 | 0.092 | 0.0782313 | 185647 |
| E_LightGBM | 220859 | 0.282401 | 28 | 0.132075 | 0.088 | 0.0748299 | 199392 |
| E_CatBoost | 209090 | 0.267353 | 32 | 0.150943 | 0.092 | 0.0782313 | 188991 |

## June retrospective recall at FPR ceilings

| Model | recall_0.1pct | recall_0.5pct | recall_1pct |
|---|---|---|---|
| A_Logistic | 0.00340136 | 0.0238095 | 0.037415 |
| A_XGBoost | 0.00340136 | 0.0238095 | 0.037415 |
| A_LightGBM | 0.00680272 | 0.00680272 | 0.0238095 |
| A_CatBoost | 0.00340136 | 0.0170068 | 0.0272109 |
| B_Logistic | 0 | 0.0306122 | 0.0986395 |
| B_XGBoost | 0.00680272 | 0.0680272 | 0.119048 |
| B_LightGBM | 0.0136054 | 0.0340136 | 0.0680272 |
| B_CatBoost | 0.0102041 | 0.0612245 | 0.132653 |
| C_Logistic | 0 | 0.0204082 | 0.0714286 |
| C_XGBoost | 0.102041 | 0.187075 | 0.241497 |
| C_LightGBM | 0.0646259 | 0.156463 | 0.190476 |
| C_CatBoost | 0.0952381 | 0.193878 | 0.227891 |
| D_Logistic | 0.00680272 | 0.0170068 | 0.0714286 |
| D_XGBoost | 0.105442 | 0.193878 | 0.241497 |
| D_LightGBM | 0.0578231 | 0.156463 | 0.20068 |
| D_CatBoost | 0.0918367 | 0.180272 | 0.227891 |
| E_Logistic | 0 | 0.0238095 | 0.085034 |
| E_XGBoost | 0.037415 | 0.115646 | 0.176871 |
| E_LightGBM | 0.0442177 | 0.105442 | 0.142857 |
| E_CatBoost | 0.047619 | 0.12585 | 0.183673 |

June includes 104,785 attempts and ₹782,073.47 in settled fraud. Top 250 uses descending scores with chronological tie breaking. FPR ceilings use retrospective ROC points, not deployed thresholds. PR_AUC uses trapezoidal integration.

## Calibration and latency in milliseconds

| Model | RawBrier | Brier | ECE | P50 | P95 | P99 |
|---|---|---|---|---|---|---|
| A_Logistic | 0.00280222 | 0.00280105 | 0.000479594 | 0.17035 | 0.36336 | 0.763911 |
| A_XGBoost | 0.00279734 | 0.00279691 | 0.000466329 | 0.2712 | 0.50764 | 0.884714 |
| A_LightGBM | 0.00280479 | 0.00279687 | 0.000363305 | 0.4039 | 0.76974 | 1.63936 |
| A_CatBoost | 0.00279576 | 0.00279559 | 0.000472598 | 0.6405 | 1.03819 | 1.35955 |
| B_Logistic | 0.00280868 | 0.00280486 | 0.000382505 | 0.24675 | 0.570005 | 0.894254 |
| B_XGBoost | 0.00279391 | 0.00279222 | 0.000284037 | 0.27615 | 0.44507 | 0.598142 |
| B_LightGBM | 0.00287312 | 0.00280199 | 0.000988289 | 0.61355 | 0.957935 | 1.33767 |
| B_CatBoost | 0.00278756 | 0.00278743 | 0.000717063 | 0.68075 | 1.17634 | 1.65352 |
| C_Logistic | 0.00286323 | 0.00284761 | 0.000751479 | 0.1622 | 0.44104 | 0.731153 |
| C_XGBoost | 0.00271381 | 0.00270647 | 0.000404978 | 0.28105 | 0.47162 | 0.724352 |
| C_LightGBM | 0.00277988 | 0.0027477 | 0.000745231 | 0.4183 | 0.67536 | 0.88829 |
| C_CatBoost | 0.00273648 | 0.0027325 | 0.000431484 | 0.73665 | 2.66693 | 6.9206 |
| D_Logistic | 0.00328452 | 0.00323874 | 0.00100683 | 0.3107 | 0.49941 | 0.834483 |
| D_XGBoost | 0.00270929 | 0.00269543 | 0.000341146 | 0.2811 | 0.501805 | 0.873879 |
| D_LightGBM | 0.0027545 | 0.00275075 | 0.000512993 | 0.45825 | 0.809 | 1.04284 |
| D_CatBoost | 0.00273474 | 0.00271445 | 0.000712922 | 0.5274 | 1.11898 | 1.5318 |
| E_Logistic | 0.00281004 | 0.00280623 | 0.000864377 | 0.23875 | 0.57994 | 2.54116 |
| E_XGBoost | 0.00276888 | 0.00276775 | 0.000917776 | 0.2848 | 0.5674 | 1.0713 |
| E_LightGBM | 0.00277857 | 0.00277353 | 0.000532557 | 0.43695 | 0.92338 | 1.22612 |
| E_CatBoost | 0.00276752 | 0.00277419 | 0.000928291 | 0.9037 | 1.58362 | 2.05924 |

ECE uses ten equal-count bins. Single prepared rows on local CPU, 50 warmups and 300 measured calls including calibration. Excludes feature retrieval and API overhead.

## D XGBoost by scenario

| Model | Attempts | Found | Recall | GrossINR | FlaggedINR |
|---|---|---|---|---|---|
| impersonation | 64 | 12 | 0.1875 | 196204 | 83772 |
| misdirected_qr | 57 | 8 | 0.140351 | 51878.1 | 7667.57 |
| investment_scam | 46 | 10 | 0.217391 | 215085 | 55795.2 |
| account_takeover | 74 | 23 | 0.310811 | 272502 | 143704 |
| merchant_scam | 45 | 6 | 0.133333 | 43024.9 | 7734 |
| unobserved_other | 8 | 0 | 0 | 3380 | 0 |

## D XGBoost feature sensitivity

| Model | AP_drop |
|---|---|
| pair_count | 0.0576904 |
| prior_1h | 0.0505772 |
| recipient_24h | 0.0471855 |
| seconds_since_prior | 0.040022 |
| recipient_30d | 0.0263471 |
| amount_paise | 0.0149122 |
| merchant | 0.0069928 |
| device_count | 0.00383637 |
| prior_24h | 0.00374822 |
| prior_count | 0.00304263 |
| amount_to_prior_mean | 0.00230245 |
| prior_30d | 0.00167517 |
| hour_ist | 0.00156319 |
| intent | 0 |
| cold_start | 0 |
| new_recipient | 0 |
| qr | -0.000293629 |
| known_failures_24h | -0.000555253 |
| unfamiliar_device | -0.000678643 |
| weekend | -0.0011583 |
| account_age_days | -0.0028606 |
| prior_mean_paise | -0.00510161 |

Each field was shuffled five times on June rows. Drops are not additive. Shuffling breaks correlations and can create impossible combinations. Treat this as reliance on simulated patterns. Pair counts drift with observation length. Benchmark bounded history variants separately.

95% payer bootstrap intervals for D XGBoost (1,000 draws, fixed model) span 15.0–24.9% for attempt recall and 22.8–51.9% for value recall. Only four June events involve previously unseen payers. This cannot establish bank performance or generalisation to new accounts.

## Reproduce

Run train.py, evaluate.py, diagnostics.py and report.py in order from this directory with the backend Python environment and research libraries. The local comparison directory under backend/data/synthetic/india_upi_v1 contains joblib bundles and aligned scores. Each bundle expects its ordered numeric features. Apply predict from train.py and compare with the saved threshold. No serving models were changed.
