# Independent Validation Roadmap (Phase 4 -> Production Evidence)

**Status:** Pre-Data-Acquisition Engineering Complete; Blocked Pending Authorized Dataset Download / Partner Banking Data Access
**Core Rule:** No synthetic dataset (PaySim, BankSim, IBM AML, Sparkov, BAF, or `indian_banking_transactions.csv`) may be used to claim production readiness.

---

## Phase A: Authorized Public Benchmark Validation (Immediate Next Milestone — IEEE-CIS)
1. **Owner Action (Blocked Without Human Account Authorization):**
   - Accept Kaggle competition rules at https://www.kaggle.com/competitions/ieee-cis-fraud-detection and download `train_transaction.csv` and `train_identity.csv` into an isolated local path (e.g., `research/independent_data/raw/ieee_cis/`, gitignored).
2. **Execute Leakage-Safe Adapter & Chronological Benchmark:**
   - Run `validate_ieee_cis_tables()`, `merge_ieee_cis_tables()`, and `split_chronological_with_entity_audit()` from [ieee_cis_adapter.py](../../research/independent_data/ieee_cis_adapter.py).
   - Run `run_leakage_safe_xgb_benchmark()` from [evaluation_pipeline.py](../../research/independent_data/evaluation_pipeline.py) on two isolated feature tiers:
     - **Tier 1 (Detexa-Mapped Causal Subset — 32 features):** Strictly features derivable from raw IEEE-CIS inputs using Detexa's causal sliding-window logic.
     - **Tier 2 (IEEE-CIS Full Anonymized Benchmark):** Adding Vesta's `C1–C14`, `D1–D15`, `M1–M9`, `V1–V339` solely as an upper-bound reference to quantify the signal gap caused by unavailable Detexa features (balances, IP, auth failures).
3. **Evaluate Against All 6 Detexa Acceptance Criteria:**
   - Report full Test metrics, entity-disjoint holdout sensitivity, calibration curves, and SHAP stability.
   - **Expected Boundary:** Even if IEEE-CIS passes, it validates **US/global e-commerce CNP card fraud**, NOT Indian UPI/IMPS/NEFT retail banking.

---

## Phase B: Real-World Indian Banking / UPI Data Acquisition (Required for Indian Production Readiness)
To validate Detexa's full 58-feature canonical schema ([schema.py](../../backend/app/features/schema.py)) for Indian retail banking:
1. **Partner Data Governance & Legal Execution:**
   - Execute a Data Processing Agreement (DPA) compliant with the **DPDP Act 2023** and **RBI Digital Payment Security Controls** with a partner bank, PSP, or payment aggregator sandbox.
   - Enforce salted `HMAC-SHA256` pseudonymization of `customer_id`, `sender_account`, `receiver_vpa`, `device_fingerprint`, and `ip_prefix` inside the partner enclave prior to export.
2. **Minimum Required Schema Coverage (per [independent_dataset_requirements.md](../../docs/paysim/independent_dataset_requirements.md)):**
   - Millisecond UTC/IST timestamps (`event_timestamp_utc`)
   - Matured fraud labels with `label_confirmed_at` and `investigation_status` (`30–90` day maturity buffer)
   - Payment rail (`UPI_P2P`, `UPI_P2M`, `UPI_COLLECT`, `IMPS`, `NEFT`, `RTGS`, `CARD`) and INR amount
   - Pre-authorization balance (`pre_auth_available_balance`, never post-settlement balance)
   - Persistent pseudonymous sender & beneficiary IDs, device/IP telemetry, and auth failure counters
3. **Shadow-Mode / Out-of-Time Evaluation:**
   - Run chronological evaluation across >= 6 months (capturing salary-day and festive-season spikes) before considering live Detexa backend integration.
