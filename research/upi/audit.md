# UPI benchmark audit

Source amounts have no verified currency. Dates use source time. All signal metrics below are descriptive, with no fitted model.

## Time profile

| Period | Rows | Frauds | Rate | Customers | Merchants | Median amount | P99 amount |
|---|---|---|---|---|---|---|---|
| All | 100150 | 1689 | 0.0168647 | 36733 | 8000 | 2017.98 | 8004.71 |
| Train | 75108 | 1221 | 0.0162566 | 33838 | 8000 | 2018.25 | 8002.21 |
| Test | 25042 | 468 | 0.0186886 | 18666 | 7691 | 2016.72 | 8011.04 |
| 2023-01 | 8629 | 115 | 0.0133272 | 7748 | 5259 | 2008.04 | 8026.16 |
| 2023-02 | 7707 | 111 | 0.0144025 | 7016 | 4925 | 2016.47 | 8103.84 |
| 2023-03 | 8657 | 142 | 0.0164029 | 7795 | 5299 | 1974.93 | 7846.82 |
| 2023-04 | 8108 | 116 | 0.0143069 | 7345 | 5110 | 2071.16 | 8012.53 |
| 2023-05 | 8501 | 119 | 0.0139984 | 7666 | 5207 | 2053.75 | 8039.47 |
| 2023-06 | 8206 | 115 | 0.0140141 | 7388 | 5163 | 1999.31 | 7810.41 |
| 2023-07 | 8519 | 165 | 0.0193685 | 7674 | 5266 | 2017.62 | 7882.6 |
| 2023-08 | 8507 | 164 | 0.0192782 | 7654 | 5239 | 2008.84 | 7944.05 |
| 2023-09 | 8274 | 174 | 0.0210297 | 7521 | 5143 | 2030.94 | 8179.02 |
| 2023-10 | 8536 | 139 | 0.016284 | 7729 | 5294 | 2019.75 | 8255.77 |
| 2023-11 | 8205 | 161 | 0.0196222 | 7429 | 5139 | 2008.02 | 7843.3 |
| 2023-12 | 8301 | 168 | 0.0202385 | 7551 | 5202 | 2021.48 | 7932.51 |

## Quality checks and history replay

| Check | Result |
|---|---|
| Train max distinct account ages per customer | 1 |
| Train amount and deviation correlation | 0.998127 |
| Train maximum absolute error for amount minus monthly spend / 30 vs deviation | 1e-06 |
| Exact duplicates | 0 |
| Duplicate events ignoring transaction ID | 0 |
| Missing cells | 0 |
| Nonfinite numeric cells | 0 |
| Nonpositive amounts | 0 |
| Amounts with sub-paise precision if INR | 100143 |
| Risk scores outside unit interval | 0 |
| Negative ages, distances or counts (rows) | 0 |
| One hour exceeds daily count | 9344 |
| Failed exceeds total daily count | 1939 |
| Customers with one UPI event | 8228 |
| Customers with at least ten UPI events | 11 |
| Repeat payer-merchant events after first | 9 |
| Test rows with unseen customer | 3870 |
| Test rows with unseen merchant | 0 |
| Customers with decreasing account age | 0 |
| UPI only 1h prior count mismatch | 66553 |
| UPI only 1h mismatch including current | 63599 |
| UPI only 1h events with prior activity | 31 |
| UPI only 24h prior count mismatch | 96023 |
| UPI only 24h mismatch including current | 87050 |
| UPI only 24h events with prior activity | 666 |
| All channels 1h prior count mismatch | 66555 |
| All channels 1h mismatch including current | 63605 |
| All channels 1h events with prior activity | 120 |
| All channels 24h prior count mismatch | 95810 |
| All channels 24h mismatch including current | 86861 |
| All channels 24h events with prior activity | 2749 |

## All source columns

| Field | Type | Unique | Missing | Min | Median | Max |
|---|---|---|---|---|---|---|
| transaction_id | int64 | 100150 | 0 | 5 | 199846 | 399993 |
| transaction_time | datetime64[ns] | 100150 | 0 | 2023-01-01 00:09:11.294695623 | - | 2023-12-30 23:52:49.957986330 |
| customer_id | int64 | 36733 | 0 | 0 | 20062 | 39999 |
| merchant_id | int64 | 8000 | 0 | 0 | 4030.5 | 7999 |
| account_age_days | int64 | 1970 | 0 | 30 | 1016 | 1999 |
| credit_score_band | int64 | 5 | 0 | 1 | 3 | 5 |
| kyc_level | int64 | 3 | 0 | 1 | 2 | 3 |
| avg_monthly_spend | float64 | 36733 | 0 | 43.8554 | 4331.65 | 32362.6 |
| merchant_risk_score | float64 | 7941 | 0 | 0.001365 | 0.229705 | 0.837624 |
| transaction_amount | float64 | 100148 | 0 | 2.58233 | 2017.98 | 16500.1 |
| payment_channel | object | 1 | 0 | upi | - | upi |
| device_type | object | 3 | 0 | desktop | - | tablet |
| is_international | int64 | 2 | 0 | 0 | 0 | 1 |
| ip_risk_score | float64 | 91653 | 0 | 0.000783 | 0.264284 | 0.944763 |
| txn_count_1h | int64 | 9 | 0 | 0 | 1 | 8 |
| txn_count_24h | int64 | 14 | 0 | 0 | 3 | 13 |
| failed_txn_count_24h | int64 | 7 | 0 | 0 | 0 | 6 |
| geo_distance_from_last_txn | float64 | 100086 | 0 | 0.000209 | 28.8301 | 185.462 |
| amount_deviation_from_user_mean | float64 | 100148 | 0 | -686.118 | 1852.85 | 16378.9 |
| is_fraud | int64 | 2 | 0 | 0 | 0 | 1 |
| post_auth_risk_score | float64 | 88881 | 0 | 1.2e-05 | 0.203417 | 0.999627 |

## Train-only single-feature ranking and train-to-test shift

| Feature | Median legit | Median fraud | AUC | AP | PSI |
|---|---|---|---|---|---|
| account_age_days | 1015 | 1036 | 0.503305 | 0.0166244 | 0.000466975 |
| credit_score_band | 3 | 3 | 0.511439 | 0.0167028 | 0.00018674 |
| kyc_level | 2 | 2 | 0.508132 | 0.0165339 | 3.09368e-06 |
| avg_monthly_spend | 4322.19 | 4368.61 | 0.508609 | 0.0166327 | 0.000410779 |
| merchant_risk_score | 0.229639 | 0.246342 | 0.530381 | 0.0187008 | 0.000703038 |
| transaction_amount | 2020.45 | 1897.35 | 0.479986 | 0.0159997 | 0.000582978 |
| is_international | 0 | 0 | 0.543388 | 0.0193308 | 1.88838e-05 |
| ip_risk_score | 0.263208 | 0.274674 | 0.531931 | 0.0184949 | 0.000615597 |
| txn_count_1h | 1 | 1 | 0.503257 | 0.0167557 | 0.000465099 |
| txn_count_24h | 3 | 6 | 0.801166 | 0.205573 | 0.000534929 |
| failed_txn_count_24h | 0 | 1 | 0.62431 | 0.0285591 | 0.000103126 |
| geo_distance_from_last_txn | 28.8642 | 28.8518 | 0.503661 | 0.0167764 | 0.000332877 |
| amount_deviation_from_user_mean | 1855.66 | 1753.81 | 0.47972 | 0.0159856 | 0.000220707 |
| post_auth_risk_score | 0.200313 | 0.845829 | 1 | 1 | 0.000237222 |

Higher values rank first for AUC and average precision. PSI uses training quantiles or discrete bins with a 0.000001 frequency floor. Post-authorisation risk is a leakage diagnostic only.

## Training segments and share shift

| Field | Value | Rows | Fraud | Rate | Train share | Test share |
|---|---|---|---|---|---|---|
| device_type | desktop | 18817 | 316 | 0.0167933 | 0.250533 | 0.252496 |
| device_type | mobile | 52491 | 839 | 0.0159837 | 0.698874 | 0.69663 |
| device_type | tablet | 3800 | 66 | 0.0173684 | 0.0505938 | 0.0508745 |
| kyc_level | 1 | 25214 | 392 | 0.0155469 | 0.335703 | 0.335357 |
| kyc_level | 2 | 24885 | 411 | 0.016516 | 0.331323 | 0.330844 |
| kyc_level | 3 | 25009 | 418 | 0.016714 | 0.332974 | 0.333799 |
| credit_score_band | 1 | 14943 | 229 | 0.0153249 | 0.198954 | 0.197788 |
| credit_score_band | 2 | 15034 | 241 | 0.0160303 | 0.200165 | 0.203259 |
| credit_score_band | 3 | 15087 | 234 | 0.01551 | 0.200871 | 0.19635 |
| credit_score_band | 4 | 15080 | 265 | 0.0175729 | 0.200778 | 0.200942 |
| credit_score_band | 5 | 14964 | 252 | 0.0168404 | 0.199233 | 0.201661 |
| is_international | 0 | 69832 | 1031 | 0.014764 | 0.929754 | 0.92864 |
| is_international | 1 | 5276 | 190 | 0.0360121 | 0.0702455 | 0.0713601 |
