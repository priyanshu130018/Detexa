# IEEE-CIS Leakage & Feature Availability Audit

**Audit Script:** [ieee_cis_feature_audit.py](../../research/independent_data/ieee_cis_feature_audit.py)
**Full 434-Column Inventory:** [feature_inventory.csv](../../artifacts/ieee_cis_v1/feature_inventory.csv)
**Audit Summary JSON:** [leakage_and_mapping_summary.json](../../artifacts/ieee_cis_v1/leakage_and_mapping_summary.json)

---

## 1. Mandatory Exclusions from Model Inputs

Out of **434** combined columns (`394` transaction + `41` identity - `1` shared `TransactionID` join key), **3** columns are strictly excluded as raw model inputs, leaving **431** candidate features:

| Excluded Column | Feature Group | Exclusion Reason | Handling Rule |
|---|---|---|---|
| `isFraud` | Target | Ground-truth binary fraud label | Supervised label only; never an input feature or historical lag (`label_confirmed_at` unavailable). |
| `TransactionID` | Identifier | Monotonic surrogate key (`2,987,000`–`3,577,539`) | Left-join key and tie-breaker only; leaks sequence/time index if fed to model. |
| `TransactionDT` | Timestamp | Raw monotonic relative seconds (`86,400`–`15,811,131`) | Never feed raw `TransactionDT` to trees; use solely for sorting, `< t` windows, and cyclical hour-of-day. |

---

## 2. Candidate Feature Group Audit (431 Candidate Inputs)

| Tier / Group | Column Count | Authorization-Time Availability | Leakage / Drift Risks & Guardrails |
|---|---:|---|---|
| **Tier 1 — Raw Direct (`16` cols)** | | | |
| `TransactionAmt` | 1 | **Available** | Real-time USD amount; zero missingness, zero negative values. |
| `ProductCD` | 1 | **Available** | Known at checkout (`W`, `H`, `C`, `S`, `R`); zero missingness. |
| `card1`–`card6` | 6 | **Available** | Payment card BIN/network/type; `card1` has `13,553` unique values — fit any frequency/target encoding strictly within Train or causally `< t`. |
| `addr1`, `addr2`, `dist1`, `dist2` | 4 | **Partially Available** | `addr1`/`addr2` `11.13%` missing; `dist2` `93.63%` missing. Fit majority country (`addr2 = 87.0`) strictly on Train. |
| `P_emaildomain`, `R_emaildomain` | 2 | **Partially Available** | `P_emaildomain` `16.0%` missing; `R_emaildomain` `76.8%` missing. |
| `DeviceType`, `DeviceInfo` | 2 | **Partially Available** | Available only on `24.42%` identity-matched subset; `DeviceInfo` (`1,786` unique strings) is coarse OS/device string, not a unique hardware ID. |
| **Audit-Required `D*` Drift (`15` cols)** | | | |
| `D1`–`D15` | 15 | **Uncertain (Anonymized)** | **Verified Temporal Drift:** Several `D*` columns measure days since a prior reference event and drift upward over `TransactionDT`. See Section 3 below. |
| **Tier 2 — Vesta Anonymized (`400` cols)** | | | |
| `C1`–`C14` | 14 | **Uncertain (Anonymized)** | Pre-computed entity count aggregates; exact entity keys and lookback windows undisclosed by Vesta. |
| `M1`–`M9` | 9 | **Uncertain (Anonymized)** | Masked boolean/categorical match flags (`T`/`F`/`M0`–`M2`). |
| `V1`–`V339` | 339 | **Uncertain (Anonymized)** | Proprietary Vesta engineered features with undisclosed semantics and correlated block missingness. **Never assume `V*` availability in real-time Detexa banking APIs.** |
| `id_01`–`id_38` | 38 | **Partially Available / Uncertain** | Masked identity telemetry present only on identity-matched rows (`9` columns >99% missing overall). |

---

## 3. Empirical `D1`–`D15` Temporal Drift Audit (Train vs Holdout Test)

Comparing chronological Train (days `0–119.8`) against chronological Test (days `151.2–182.0`) confirms non-stationary upward drift in multiple `D*` columns:

| Column | Train Missing % | Test Missing % | Train Mean | Test Mean | Shift (Test - Train) | Train Median | Test Median | Corr(`TransactionDT`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D1` | 0.07% | 0.05% | 87.79 | 108.55 | **+20.76** | 0.0 | 13.0 | +0.068 |
| `D4` | 29.56% | 24.93% | 131.37 | 158.64 | **+27.28** | 19.0 | 37.0 | +0.051 |
| `D6` | 87.28% | 86.77% | 62.06 | 95.08 | **+33.03** | 0.0 | 0.0 | +0.084 |
| `D10` | 14.80% | 8.20% | 115.29 | 146.59 | **+31.30** | 9.0 | 32.0 | +0.053 |
| `D11` | 54.62% | 28.35% | 131.39 | 170.58 | **+39.19** | 28.0 | 63.0 | +0.099 |
| `D14` | 89.12% | 88.88% | 50.01 | 85.20 | **+35.19** | 0.0 | 0.0 | +0.102 |
| `D15` | 16.53% | 9.77% | 152.67 | 188.55 | **+35.87** | 41.0 | 72.0 | +0.064 |

**Mitigation for Phase 6:** In Tier 2 / full-feature IEEE-CIS experiments, convert drifting `D_i` timedelta columns into anchor-relative representations (`TransactionDT / 86400 - D_i` or Train-capped transformations) OR run an ablation comparing raw `D*` vs anchor-normalized `D*` vs `D*`-excluded models so tree splits do not exploit absolute dataset age.

---

## 4. Causal Historical Feature & Entity-Overlap Verification

- **Strict `< TransactionDT` Causality Verified:** `build_causal_detexa_mapped_features()` in [ieee_cis_adapter.py](../../research/independent_data/ieee_cis_adapter.py) passed future-truncation invariance (`1,000`-row prefix identical when computed standalone vs within a `2,000`-row window) and commits same-second (`2.91%` duplicate `TransactionDT`) rows only after reading prior state `< TransactionDT`.
- **Entity Proxy Coverage & Overlap:**
  - `entity_proxy` (`card1|card2|addr1|P_emaildomain`) identifies **92,690** unique entities (`0` unlinked rows; `84.30%` of transactions have `cust_txn_count_prior > 0`, `15.65%` have `velocity_1h > 0`, `39.33%` have `velocity_24h > 0`).
  - **High Cross-Split Entity Overlap:** `71.27%` of Validation entities appear in Train, and `71.60%` of Test entities appear in Train/Validation.
  - **Chargeback Label Propagation Risk:** Vesta labels linked subsequent transactions of a compromised card/account as fraud. Phase 6 **must** report both overall chronological Test metrics and **entity-disjoint Test subset metrics** (`entity_unseen` vs `entity_seen`) alongside `ROC-AUC`, `PR-AUC`, `Precision`, `Recall`, `FNR`, and `F1`.
- **Zero Target-Derived History:** Target-dependent Detexa features (`high_risk_flags_24h`, `graph_shared_device_frauds`, `graph_shared_ip_frauds`, `graph_risk_score`) remain strictly excluded (`100% NaN`) because IEEE-CIS provides no `label_confirmed_at` maturity timestamp.
