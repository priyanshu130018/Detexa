# IEEE-CIS Training Readiness & Detexa Schema Mapping Report

**Phase:** Detexa Phase 5 — Dataset Foundation Complete (No Model Trained Yet)
**Canonical Schema Reference (Unmodified):** [backend/app/features/schema.py](../../backend/app/features/schema.py) (`v4.0.0`, `58` numerical + `3` context = `61` conceptual footprint)
**Full 61-Feature Mapping Table:** [feature_mapping_to_detexa.csv](../../docs/independent_data/feature_mapping_to_detexa.csv)
**Split Metadata:** [split_metadata.json](../../artifacts/ieee_cis_v1/split_metadata.json)

---

## 1. Training Readiness Verdict

| Question | Verdict | Details |
|---|---|---|
| **Ready for Phase 6 IEEE-CIS Model Training?** | **YES** | Verified `590,540` labeled rows (`20,663` frauds / `3.499%`), validated 1:1 left-join (`434` columns), strict `< t` causal pipeline, and leakage-safe 70/15/15 chronological split. |
| **Ready for Live Detexa Production?** | **NO** | Phase 5 is dataset preparation only. No model is trained yet, and IEEE-CIS covers US/global e-commerce CNP cards (`27` of `61` Detexa banking/UPI/biometric/IP features are unavailable). |
| **PaySim v1/v2/v3 Reused?** | **NO** | Completely independent dataset & artifact namespace (`artifacts/ieee_cis_v1/`). PaySim artifacts and live backend remain untouched. |

---

## 2. Detexa Canonical Schema Mapping Summary (61-Feature Footprint)

Audited directly against `CANONICAL_FEATURE_DEFINITIONS` (`58` numerical features) plus the `3` raw context attributes (`transaction_type`, `channel`, `merchant_category`):

| Classification | Canonical (`58`) | 61-Feature Footprint | Key IEEE-CIS Source Mapping |
|---|---:|---:|---|
| **Directly available** | 1 | 1 | `transaction_amount` <- `TransactionAmt` (USD) |
| **Derivable from available historical data** | 3 | 3 | `log_transaction_amount`, `transaction_amount_sq`, `cust_type_change` (`ProductCD` switch `< t`) |
| **Partially available** | 28 | 30 | Cyclical relative time (`TransactionDT % 86400`), causal `entity_proxy` (`card1|card2|addr1|P_emaildomain`) counts/sums/velocities (`84.30%` prior-seen rate), `DeviceType`/`DeviceInfo` (`24.42%` identity coverage), `is_foreign_transaction` (`addr2 != 87.0` fit on Train), `ProductCD`, `DeviceType` |
| **Unavailable (kept `NaN` / excluded)** | 26 | 27 | **All 9** balance/credit/EMI features, **all 6** keystroke/mouse/VPN/Tor/risk_combo features, **all 4** failed-auth/prior-flag features, `distinct_ips_15m`, `graph_shared_ip_*`, `graph_fraud_ring_size`, `graph_*_frauds`, `graph_risk_score`, `merchant_category` |

- **Total Detexa features mapped (Directly available + Derivable + Partially available):**
  - **32 / 58** canonical numerical features (`55.2%`)
  - **34 / 61** conceptual footprint features (`55.7%`)
- **Zero Fabrication Guarantee:** Confirmed across all `590,540` rows that all `26` unavailable canonical features remain `100% NaN` in [ieee_cis_adapter.py](../../research/independent_data/ieee_cis_adapter.py).

---

## 3. Leakage-Safe Chronological Split Proposal (`70% / 15% / 15%`)

Sorted deterministically by `("TransactionDT", "TransactionID")` with strict same-second boundary separation (`train_max_dt < val_min_dt < test_min_dt`):

| Split | Rows | Share | Fraud Count | Legit Count | Fraud Rate | `TransactionDT` Range (s) | Relative Day Span |
|---|---:|---:|---:|---:|---:|---|---|
| **Train** | 413,378 | 70.00% | 14,538 | 398,840 | 3.5169% | `86,400` – `10,437,996` | Day `0.00` – `119.81` |
| **Validation** | 88,581 | 15.00% | 3,042 | 85,539 | 3.4341% | `10,438,003` – `13,151,840` | Day `119.81` – `151.22` |
| **Test (Holdout)** | 88,581 | 15.00% | 3,083 | 85,498 | 3.4804% | `13,151,880` – `15,811,131` | Day `151.22` – `182.00` |
| **Total** | **590,540** | **100.00%** | **20,663** | **569,877** | **3.4990%** | `86,400` – `15,811,131` | **182.00 Days** |

- `train_max_dt < val_min_dt`: `10,437,996 < 10,438,003` (`True`, 7-second gap)
- `val_max_dt < test_min_dt`: `13,151,840 < 13,151,880` (`True`, 40-second gap)
- `train_only_addr2_mode`: `87.0` (fitted strictly on Train)

---

## 4. Recommended Phase 6 Modeling Tracks

Phase 6 should train and compare **new, independent IEEE-CIS models** strictly on this verified chronological split (never reusing PaySim weights):

1. **Track A — Detexa-Mapped Causal Baseline (`32` numerical + `ProductCD`/`DeviceType`):** Quantifies real-world fraud detection performance using strictly causal features expressible in Detexa's schema.
2. **Track B — Tier 1 Raw + Causal IEEE-CIS Model:** Adds direct card, address, email-domain, and causal entity-velocity aggregates without undisclosed `V*`/`C*`/`D*` black-box columns.
3. **Track C — Full IEEE-CIS Benchmark (with `D*` Drift Mitigation):** Incorporates `C1`–`C14`, anchor-normalized `D1`–`D15`, `M1`–`M9`, `V1`–`V339`, and `id_01`–`id_38` (excluding `TransactionID`, `TransactionDT`, `isFraud`) as a performance reference, evaluated on both full Test and entity-disjoint Test subsets against all 6 Detexa acceptance criteria (`ROC-AUC >= 0.85`, `PR-AUC >= 0.40`, `Precision >= 0.60`, `Recall >= 0.85`, `FNR <= 0.15`, `F1 >= 0.65`).
