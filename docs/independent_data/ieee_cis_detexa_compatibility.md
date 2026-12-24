# IEEE-CIS to Detexa Compatibility & Production Boundary Assessment

**Reference Schema (Unmodified):** [backend/app/features/schema.py](../../backend/app/features/schema.py) (`v4.0.0`, `58` numerical + `3` context = `61` conceptual footprint)
**Feature Mapping Table:** [feature_mapping_to_detexa.csv](../../docs/independent_data/feature_mapping_to_detexa.csv)

---

## 1. How Many Features Are Realistically Compatible with Detexa?

1. **Canonical 61-Feature Footprint Mapping:**
   - **32 / 58** numerical canonical features (**34 / 61** including `ProductCD` -> `transaction_type` and `DeviceType` -> `channel`) can be mapped causally from IEEE-CIS (`1` directly available, `3` derivable, `28` numerical / `30` total partially available).
   - **26 / 58** numerical features (**27 / 61** total) are **unavailable** in IEEE-CIS (account balance, credit score, loans/EMI, keystroke/mouse biometrics, VPN/Tor, IP velocity, failed authentication streaks, confirmed-fraud graph counts, and `merchant_category`).
   - When trained strictly on those **34 mapped features** (`Exp C`), XGBoost achieves `Val-Early ROC-AUC = 0.8031` / `PR-AUC = 0.2174` and `Val-Late ROC-AUC = 0.7769` / `PR-AUC = 0.1540`.
2. **Full `ieee_cis_xgb_v1.0.0` Model (`468` Features):**
   - **66.66%** of global SHAP importance comes from Vesta anonymized/undisclosed features (`V1`–`V339` = `27.25%`, `C1`–`C14` = `18.19%`, `D1`–`D15` = `11.10%`, `M1`–`M9` = `5.79%`, `id_01`–`id_38` = `4.33%`).
   - **33.34%** (**53 of 468** features: `31` `Detexa_Causal_Mapped` + `15` `Tier1_Transaction_Card_Addr` + `4` `Email_Domain` + `3` `Identity_Device`) represent interpretable signals realistically implementable or already present in Detexa.
   - **High-Value Signals Detexa Can Adopt in Future Banking Schemas:**
     - **Explicit Card / Instrument Age (`D1` proxy):** "Days since payment instrument first observed" (`D1`, SHAP rank #9: fraud median `0` days vs legit `15` days) — implementable as `days_since_account_or_card_first_seen` in Detexa's feature store.
     - **Bounded Rolling Counts (`C1`, `C2`, `C13`, `C14` equivalents):** Windowed (7d / 30d) rather than unbounded cumulative counters so PSI does not drift over time like `cust_txn_count_prior` (`PSI = 0.264`).
     - **Amount Cents & Checkout Telemetry:** `amt_cents`, purchaser/recipient domain match, and device-type flags when available.

---

## 2. Production & Domain Restrictions

> [!CAUTION]
> **DO NOT DEPLOY `ieee_cis_xgb_v1.0.0` TO LIVE DETEXA PRODUCTION.**
> 1. **Domain Mismatch:** IEEE-CIS captures US/global e-commerce card-not-present (CNP) checkout (`USD`, `ProductCD` `W/H/C/S/R`), **not** Indian retail banking rails (`UPI`, `IMPS`, `NEFT`, `RTGS`, `INR`).
> 2. **Schema Incompatibility:** Production Detexa ([schema.py](../../backend/app/features/schema.py)) runs a fixed 58-feature vector; `ieee_cis_xgb_v1.0.0` expects `468` features dominated by proprietary Vesta `V*`/`C*`/`D*` columns that do not exist in Detexa's API/Flink pipeline.
> 3. **Acceptance Gate:** `ieee_cis_xgb_v1.0.0` passed `3/6` criteria (`ROC-AUC = 0.9082`, `PR-AUC = 0.5493`, `Precision = 0.6124`) and failed `Recall >= 0.85` (`0.4781`), `FNR <= 0.15` (`0.5219`), and `F1 >= 0.65` (`0.5370`).

---

## 3. Remaining Blockers for Real Indian Banking Validation

1. **No Real Indian Banking / UPI Labeled Dataset:** Public Indian fraud datasets in the workspace (`indian_banking_transactions.csv`) are synthetic and non-informative (`ROC-AUC = 0.5266`).
2. **Partner Bank / PSP Data Execution (DPDP Act 2023 + RBI Governance):** Requires signed DPA, salted `HMAC-SHA256` pseudonymized customer/beneficiary/device/IP keys, pre-authorization account balances, and matured chargeback labels with `label_confirmed_at` timestamps across >= 6 months.
3. **Windowed Entity Counters:** Replace unbounded cumulative counts with fixed-horizon sliding windows (e.g., `7d`/`30d` in Redis/Flink) to eliminate cumulative horizon drift.
