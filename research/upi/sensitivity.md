# Feature sensitivity

Mean loss in historical AP after five random shuffles per field. Device indicators move together. Positive loss indicates reliance, not causality. Correlated features can distort these estimates.

## A_Logistic

| Field | AP loss |
|---|---|
| is_international | 0.015689 |
| transaction_amount | 0.006261 |
| device_type | -0.000151 |

## B_XGBoost

| Field | AP loss |
|---|---|
| is_international | 0.013907 |
| transaction_amount | 0.005387 |
| prior_mean | 0.000559 |
| pair_prior_count | 0.000000 |
| prior_1h | 0.000000 |
| prior_24h | 0.000000 |
| prior_720h | 0.000000 |
| prior_count | -0.000172 |
| hours_since | -0.000233 |
| device_type | -0.000251 |
| merchant_prior_count | -0.000545 |

## C_Logistic

| Field | AP loss |
|---|---|
| txn_count_24h | 0.315862 |
| failed_txn_count_24h | 0.123857 |
| is_international | 0.054299 |
| ip_risk_score | 0.010601 |
| merchant_risk_score | 0.002782 |
| txn_count_1h | 0.001908 |
| amount_deviation_from_user_mean | 0.001832 |
| device_type | 0.001006 |
| transaction_amount | 0.000911 |
| geo_distance_from_last_txn | 0.000240 |
| account_age_days | 0.000002 |
