# Independent Data Quality & Schema Compatibility Assessment

**Primary Evaluated Candidate:** IEEE-CIS Fraud Detection (Vesta Corporation)
**Source URL:** https://www.kaggle.com/competitions/ieee-cis-fraud-detection
**Detexa Canonical Schema Inspected (Read-Only):** [backend/app/features/schema.py](../../backend/app/features/schema.py) (`FEATURE_SCHEMA_VERSION = "4.0.0"`, `TOTAL_FEATURE_COUNT = 58` numerical features + `3` raw context attributes = `61`-feature conceptual footprint)
**Full Feature Mapping:** [feature_mapping_to_detexa.csv](../../docs/independent_data/feature_mapping_to_detexa.csv)

---

## 1. Feature Mapping Summary (IEEE-CIS -> Detexa)

| Classification | Count (Canonical 58) | Count (61 Footprint incl. 3 Context) | Examples & Constraints |
|---|---:|---:|---|
| **Directly available** | 1 | 1 | `transaction_amount` <- `TransactionAmt` (USD, not INR) |
| **Derivable cleanly** | 3 | 3 | `log_transaction_amount`, `transaction_amount_sq`, `cust_type_change` (`ProductCD` switch `< t`) |
| **Partially available** | 28 | 30 | `transaction_hour` / `hour_sin` / `hour_cos` / `is_night_txn` (unknown UTC/local offset); `cust_*` & `velocity_*` / `rolling_amount_*` via `card1+card2+addr1+P_emaildomain` proxy; `device_change` / `cust_channel_change` / `graph_shared_device_users` (`24.4%` identity coverage, coarse `DeviceInfo` string); `ProductCD`, `DeviceType` |
| **Unavailable** | 26 | 27 | **All 9 balance/credit/EMI features**, **all 6 biometrics/VPN/Tor/risk_combo**, **all 4 failed-auth/prior-flag features**, `distinct_ips_15m`, `graph_shared_ip_*`, `graph_fraud_ring_size`, `graph_*_frauds` / `graph_risk_score`, `merchant_category` |

> [!CAUTION]
> **Schema Audit Finding on `schema.py` vs Legacy References:** Reading [schema.py](../../backend/app/features/schema.py) directly confirms `CANONICAL_FEATURE_DEFINITIONS` contains **58** numerical features (`TOTAL_FEATURE_COUNT = 58`), while `UnifiedFeatureVector.to_merged_dict()` and legacy banking pipelines pair those 58 numerical features with 3 categorical context fields (`transaction_type`, `channel`, `merchant_category`) for a 61-feature conceptual footprint. Our mapping covers all **58 + 3 = 61** slots without modifying `schema.py`.

---

## 2. IEEE-CIS Data Quality Risks & Leakage Hazards

1. **Identity Table Partial Coverage (`24.42%`):**
   - `train_identity.csv` contains `144,233` rows vs `590,540` in `train_transaction.csv` (`75.58%` missing `DeviceType`, `DeviceInfo`, `id_01–id_38`).
   - **Rule:** Never impute fake default devices or `0.0` channel-switch flags when identity is absent; leave missing values as `NaN` (or explicit `MISSING` category).
2. **No Explicit `customer_id` or `receiver_account_id`:**
   - Card/billing proxy `(card1, card2, addr1, P_emaildomain)` can suffer **multi-user collisions** (same issuing bank BIN + 3-digit ZIP + Gmail domain). Conversely, Vesta's `D1` delta (`TransactionDT/86400 - D1`) helps disambiguate card start dates, but `D1` semantics are partially masked and missing on some rows.
   - Our adapter ([ieee_cis_adapter.py](../../research/independent_data/ieee_cis_adapter.py)) isolates rows where all proxy fields are missing (`__UNLINKED__<TransactionID>`) so cold-start rows are never collapsed into one synthetic entity.
3. **Chargeback / Entity-Propagation Labeling Risk:**
   - In Vesta production labeling, once a card/account is confirmed fraudulent via chargeback, linked subsequent transactions in a multi-week window may also be flagged as `isFraud = 1`.
   - **Mitigation:** Report both standard chronological holdout metrics and **entity-disjoint sensitivity metrics** (evaluating holdout transactions whose `entity_proxy` never appeared in train/val), and strictly forbid target-derived `graph_shared_device_frauds` / `high_risk_flags_24h` because no `label_confirmed_at` timestamp exists.
4. **Undisclosed Time Epoch (`TransactionDT`) & Pre-Engineered `C*`/`D*`/`V*` Columns:**
   - `TransactionDT` lacks calendar dates and timezone offset, so `is_night_txn` (`< 6h` or `>= 22h`) is phase-shifted relative to IST.
   - `C1–C14`, `D1–D15`, and `V1–V339` are Vesta-computed historical aggregates; if benchmarked separately from Detexa's self-computed causal features, they must be tagged as Vesta-native features rather than Detexa pipeline equivalents.
5. **Local `indian_banking_transactions.csv` Negative Verification:**
   - Although [indian_banking_transactions.csv](../../backend/data/raw/indian_banking_transactions.csv) has Indian rail columns (`UPI`, `IMPS`, `NEFT`, `RTGS`), our empirical inspection (`550,000` rows, `0.886%` fraud) and existing pipeline metrics ([evaluation_results.json](../../backend/app/ml/saved/evaluation_results.json): `ROC-AUC = 0.5266`, `PR-AUC = 0.0138`) confirm it is synthetic and non-informative for fraud validation.

---

## 3. PaySim v3 Cross-Dataset Compatibility Assessment

**Verdict: ZERO-SHOT PAYSIM v3 EVALUATION ON IEEE-CIS IS INVALID.**

Evaluating the frozen `paysim_xgboost_v3` model ([artifacts/paysim_v3/](../../artifacts/paysim_v3/)) directly on IEEE-CIS without retraining fails formal semantic compatibility checks implemented in `assess_paysim_v3_compatibility()`:
1. **Incompatible Transaction Types:** `paysim_xgboost_v3` expects `{CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER}` (`is_risky_type`, `type_CASH_OUT`, `type_TRANSFER` are top SHAP drivers with combined mean `|SHAP| > 3.1`). IEEE-CIS has e-commerce `ProductCD` `{W, H, C, S, R}` with zero semantic equivalence.
2. **Missing Recipient-Account History (`14` of `27` v3 features):** PaySim v3 relies on cumulative destination account history (`dest_prev_tx_count`, `dest_prev_total_amount`, `dest_prev_unique_orig_count`, `dest_prev_*_share`, `dest_is_merchant`). IEEE-CIS has **no** recipient bank account or merchant account ID (`R_emaildomain` is missing on `~76.8%` of rows).
3. **Monetary Scale & Domain Mismatch:** PaySim simulated mobile-money amounts (median `~74,872`, fraud cap `10,000,000`) are not commensurable with real USD e-commerce card spend (`TransactionAmt`).

**Required Distinction:** Any evaluation on IEEE-CIS **must be clearly reported as adapter-retrained independent-data validation**, never zero-shot PaySim v3 transfer.
