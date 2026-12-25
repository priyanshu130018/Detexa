# Independent Indian Banking & Digital Payment Fraud Dataset Requirements

**Project:** Detexa Real-Time Fraud Detection Platform (Independent Data Readiness Specification)
**Context:** Companion specification to the PaySim v3 drift-resistant research study ([paysim_v3_model_report.md](../../docs/paysim/paysim_v3_model_report.md))
**Status:** Pre-acquisition Data Governance & Schema Specification (No fabricated production data)

---

## 1. Purpose & Motivation

Our PaySim v1, v2, and v3 experiments demonstrate why synthetic mobile-money simulation logs cannot validate production readiness for Indian banking or digital payment fraud detection:
1. **Ephemeral Origin Accounts:** `99.85%` of PaySim origin accounts (`nameOrig`) appear only once, preventing genuine customer behavioural baselining.
2. **Coarse Hourly Granularity:** Integer hourly `step` values prevent safe intra-hour velocity or sequential mule-chain features without leakage.
3. **Simulator Artifacts:** Uniform overnight fraud injection and severe legitimate volume collapse (`step 409+` and zero-legit Day 30) distort time-of-day and recency features.
4. **Missing Domain Signals:** PaySim lacks payment rails (UPI/IMPS/NEFT/RTGS/Card), device/IP telemetry, authentication failures, and pre-authorization account context.

Before any Detexa fraud model derived from PaySim research or trained on Detexa's 61-feature schema ([backend/app/features/schema.py](../../backend/app/features/schema.py)) can be promoted beyond synthetic-data research, it must be validated on an **independent, real-world (or ethically sourced, partner-bank) Indian banking / digital payment dataset** satisfying the requirements below.

> [!IMPORTANT]
> **Hard Governance Constraints:**
> - **Do not fabricate real Indian banking data** (e.g., do not synthesize fake UPI/NEFT logs and present them as real production validation). Note that [indian_banking_transactions.csv](../../backend/data/raw/indian_banking_transactions.csv) in the repository is a synthetic development dataset and does not substitute for real-world validation.
> - **Do not merge unrelated synthetic datasets** (e.g., PaySim + Kaggle Credit Card + synthetic Indian CSVs) without formal label-definition, currency/scale, temporal-horizon, and schema compatibility verification.

---

## 2. Mandatory & Recommended Data Requirements

### 2.1 Transaction-Level Timestamps
- **Required Field:** `event_timestamp_utc` (ISO-8601 with **millisecond or microsecond precision**, e.g., `2026-09-14T18:22:41.384Z`) plus local `ist_offset` / `transaction_timestamp_ist` (`UTC+05:30`).
- **Why Coarse Steps Fail:** Hourly buckets (`step` in PaySim) make sub-hour velocity (`1m`, `5m`, `15m`) and rapid `UPI collect -> IMPS/ATM cash-out` mule sequencing impossible to compute without intra-hour leakage.
- **Ingestion Timestamp Separation:** Record both `tx_initiated_at` (authorization time) and `record_persisted_at` so offline training never uses post-authorization updates as point-in-time inputs.

### 2.2 Reliable Fraud Labels & Investigation Lifecycle
- **Required Fields:**
  - `is_fraud` (`0` / `1` confirmed binary target, or multi-state `fraud_disposition`: `CONFIRMED_FRAUD`, `CONFIRMED_LEGIT`, `PENDING_INVESTIGATION`, `DISPUTED_FRIENDLY_FRAUD`, `INSUFFICIENT_EVIDENCE`).
  - `fraud_typology` (e.g., `UPI_PHISHING_COLLECT`, `ACCOUNT_TAKEOVER`, `MULE_CASH_OUT`, `SIM_SWAP`, `CARD_NOT_PRESENT`, `APP_IMPERSONATION`).
  - `label_source` (`NPCI_FRAUD_REGISTRY`, `BANK_FRMU_CONFIRMED`, `CHARGEBACK_CONFIRMED`, `CUSTOMER_DISPUTE`, `I4C_NCRP_TICKET`).
  - `label_confirmed_at` (timestamp when fraud determination was finalized).
- **Label Delay & Right-Censoring Controls:**
  - Real-world payment fraud suffers **label maturity lag** (typically `7–90` days for customer discovery, dispute filing, and chargeback adjudication).
  - **Maturity Cut-Off Rule:** Evaluation splits must exclude recent unmatured transactions (`tx_time > dataset_end - maturity_window`, e.g., last 30–60 days) from confirmed negative counts, or track `investigation_status` explicitly so uninvestigated frauds are not mislabeled as `is_fraud = 0`.
  - **No Post-Authorization / Rule-Flag Leakage:** Never use `is_flagged_by_legacy_rule`, `account_frozen_after_tx`, or post-settlement status (`SETTLED` / `REVERSED` / `DECLINED`) as model input features.

### 2.3 Transaction Amount & Pre-Authorization Financial State
- **Required Fields:**
  - `transaction_amount` (`float64`, in INR `₹`, strictly `>= 0`).
  - `currency` (`INR`, or `original_currency` + `fx_rate` for cross-border).
  - `pre_auth_available_balance` (strictly captured **before** authorization decision—never `newbalanceOrig` / post-settlement balance!).
- **Recommended Financial Context:**
  - Account tier / product (`SAVINGS`, `CURRENT`, `SALARY`, `WALLET`, `JAN_DHAN`), account tenure (`account_age_days`), KYC tier (`FULL_KYC`, `MIN_KYC`, `VIDEO_KYC`).
  - Micro-probe detection (`amount <= ₹10` / zero-amount mandate verification).

### 2.4 Transaction Type & Payment Rail Taxonomy
- **Required Fields:**
  - `payment_rail` / `transaction_type`: `UPI_P2P`, `UPI_P2M`, `UPI_COLLECT`, `UPI_MANDATE`, `IMPS`, `NEFT`, `RTGS`, `CARD_POS`, `CARD_CNP`, `NET_BANKING`, `AEPS`, `ATM_WITHDRAWAL`.
  - `transaction_direction`: `DEBIT` (outgoing) vs `CREDIT` (incoming).
  - `initiation_mode` (e.g., QR scan, intent deep-link, VPA entry, collect request, recurring mandate).
- **Why Needed:** Fraud typologies differ sharply by rail (e.g., `UPI_COLLECT` phishing vs `IMPS` rapid mule drain vs `AEPS` biometric cloning).

### 2.5 Account & Pseudonymous Customer Identifiers
- **Required Fields:**
  - `sender_account_token`: Irreversible, per-dataset keyed cryptographic pseudonym (`HMAC-SHA256(secret_salt, account_id)`) preserving longitudinal continuity across months.
  - `customer_token`: Customer-level CIF pseudonym linking multiple accounts owned by the same user.
  - `receiver_account_token`: Pseudonymous beneficiary/payee token (`VPA` / account + IFSC hash).
- **Critical Requirement:** Identifiers **must persist across multiple transactions** (unlike PaySim's 99.85% single-use `nameOrig`) to enable genuine sender and beneficiary behavioral baselining, while never being fed as raw categorical IDs to the model.

### 2.6 Sender & Receiver Behavioural Information (Where Permitted)
- **Sender-Side (Origin):**
  - Strictly prior (`< tx_initiated_at`) transaction count, amount mean/max/std over `1h`, `24h`, `7d`, `30d`, `90d`.
  - Prior distinct beneficiaries, new-beneficiary flag (`first_time_payee`), payee-cool-off period status (e.g., 24h ₹2,000 limit on new UPI beneficiary).
  - Prior failed authentication / wrong MPIN / OTP retries in `5m`, `1h`, `24h`.
- **Receiver-Side (Beneficiary / Mule Detection):**
  - Strictly prior incoming count, cumulative amount, unique sender fan-in (`distinct_senders_24h`, `7d`, `30d`), and ratio of rapid outgoing `IMPS`/`ATM` cash-outs relative to incoming credits (mule pass-through ratio, strictly `< tx_initiated_at`).
  - Payee classification (`P2P_INDIVIDUAL`, `VERIFIED_MERCHANT_MCC`, `UNVERIFIED_MERCHANT`) and `mcc_code` where applicable.

### 2.7 Device, Network & Channel Telemetry (Where Available)
- **Channel & App Context:** `channel` (`MOBILE_APP`, `UPI_PSP_THIRD_PARTY`, `WEB_NETBANKING`, `USSD`, `BRANCH`, `API`), PSP handle / app identifier.
- **Device & Security Signals:**
  - `device_fingerprint_token` (pseudonymized hardware/app install ID).
  - `device_is_new_for_customer`, `distinct_accounts_on_device_7d` (device-sharing / emulator farm signal).
  - `is_rooted_or_jailbroken`, `is_emulator`, `screen_sharing_active` (critical for Indian remote-access / AnyDesk UPI scams!).
  - `sim_swap_hours_since_change` / telecom binding change flag.
- **Network Signals:**
  - `ip_prefix_hash` / `asn` / `is_vpn_or_proxy` / `is_tor` / coarse city-state geo-velocity (`impossible_travel_flag` computed strictly from prior authenticated session).

### 2.8 Historical Behavioural Context & Point-in-Time Alignment
- **Zero-Leakage Point-in-Time Rule:** Every historical aggregate (`cust_txn_count_prior`, `velocity_15m`, `graph_shared_device_users`) must be materialized **as-of `tx_initiated_at`** (`event_time < current_tx_time`), so the worker uses only earlier payments stored in Redis.
- **Continuous Horizon:** Minimum **6–12 months** of continuous daily traffic so seasonal Indian events (salary days 1st–7th, Diwali/festive spikes, GST/tax deadlines) are separated from genuine fraud anomalies.

---

## 3. Privacy, Compliance & Permitted-Use Requirements (India Context)

| Governance Area | Requirement |
|---|---|
| **Statutory Alignment** | Comply with **Digital Personal Data Protection Act, 2023 (DPDP Act)**, **RBI Master Direction on Digital Payment Security Controls**, **RBI Cyber Security Framework**, and **NPCI UPI Procedural Guidelines**. |
| **PII Minimization** | Raw PAN, Aadhaar, mobile numbers, plain UPI VPAs, bank account numbers, customer names, and exact GPS coordinates **must NOT** be exported into ML research datasets. |
| **Cryptographic Pseudonymization** | Apply keyed `HMAC-SHA256` with hardware-protected / rotated research salts inside the bank/partner enclave prior to ML export; maintain separate key custody from ML researchers. |
| **Purpose Limitation & Access Control** | Dataset usage strictly scoped to fraud detection research/evaluation under documented Data Processing Agreements (DPA); forbid re-identification attempts and third-party redistribution. |
| **Retention & Auditability** | Record dataset SHA-256 checksum, extraction timestamp, label-maturity cutoff date, schema version, and access audit logs. |

---

## 4. Schema Compatibility Checklist for Detexa Integration

Before training or evaluating Detexa's 61-feature production pipeline ([schema.py](../../backend/app/features/schema.py)) or comparing against PaySim v3 on an independent dataset:
1. **Timestamp Precision Check:** Verify `< 0.1%` duplicate or missing timestamps and strict monotonic point-in-time replay capability.
2. **Label Maturity Check:** Verify label confirmation lag distribution; enforce a holdout maturity buffer before the evaluation cutoff.
3. **Target Equivalence Check:** Confirm whether `is_fraud` covers unauthorized ATO/scams only or also friendly fraud/merchant disputes; do not pool incompatible label definitions.
4. **Pre-Auth vs Post-Auth Audit:** Verify `pre_auth_available_balance` reflects pre-decision state (not post-transaction remaining balance) via empirical correlation and authorization-outcome checks (`DECLINED` transactions must not look systematically different due to post-decision balance zeroing).
5. **Chronological Split Integrity:** Enforce strict rolling-origin chronological splits (`train -> calibration/validation -> untouched holdout`), never random K-fold splits, and measure covariate drift (PSI) across months before deployment.
