# Leakage-Safe Evaluation Protocol for Independent Fraud Validation

**Implemented Pipeline:** [evaluation_pipeline.py](../../research/independent_data/evaluation_pipeline.py) & [ieee_cis_adapter.py](../../research/independent_data/ieee_cis_adapter.py)
**Target Dataset (upon authorized access):** IEEE-CIS Fraud Detection (`train_transaction.csv` + `train_identity.csv`)

---

## 1. Chronological Split & Anti-Leakage Design

1. **Strict Chronological Ordering:** Sort all transactions by `(TransactionDT, TransactionID)` ascending using stable `mergesort`.
2. **Boundary-Clean 3-Way Chronological Split:**
   - **Train (`70%`):** Earliest continuous time interval (`TransactionDT < T1`, ~days `1–127`).
   - **Validation (`15%`):** Subsequent interval (`T1 <= TransactionDT < T2`, ~days `128–155`).
   - **Untouched Holdout Test (`15%`):** Final interval (`TransactionDT >= T2`, ~days `156–182`).
   - **Same-Second Boundary Enforcement:** Cutoffs `T1` and `T2` are strict timestamp inequalities (`train_max_dt < val_min_dt` and `val_max_dt < test_min_dt`) so transactions occurring at the same `TransactionDT` second never straddle two splits.
3. **No Random Splitting:** Random K-fold or random stratified train/test splitting is strictly prohibited as a primary evaluation method because it leaks future chargeback patterns and entity trajectories backward in time.
4. **Causal Feature Integrity (`< TransactionDT`):**
   - Rolling windows (`1m`, `5m`, `15m`, `1h`, `24h`) and entity-proxy history (`cust_txn_count_prior`, `cust_avg_amount_prior`, `cust_time_since_last_txn_hours`, `device_change`) read ONLY prior transactions with `event_dt < current_dt`.
   - Same-second transactions at `current_dt` are buffered and committed only after all features at `current_dt` are extracted.
   - Train-only fit for global parameters (`addr2` mode, missing-column pruning, Platt calibration, and decision threshold selection).
5. **Entity Overlap & Label-Delay Sensitivity Check:**
   - Report `val_entity_overlap_with_train_rate` and `test_entity_overlap_with_train_val_rate`.
   - Report both overall chronological Test metrics and **entity-disjoint Test subset metrics** (`entity_unseen` vs `entity_seen`) to verify performance is not inflated by Vesta chargeback-linked sequential entity labels.
   - **Label-Delay Rule:** Do not use `isFraud` in historical features (`graph_shared_device_frauds`, `high_risk_flags_24h` remain excluded) unless an explicit `label_confirmed_at` timestamp exists.

---

## 2. Preprocessing, Calibration & Threshold Rules

- **Missing Data:** Do NOT fabricate unavailable Detexa features (`account_balance`, `credit_score`, `emi_amount`, `typing_speed`, `mouse_velocity`, `is_vpn`, `is_tor`, `failed_auth_*`). All-`NaN` columns on Train are automatically excluded (`usable_cols`), and partial features (`DeviceInfo`, `DeviceType`, `addr2`) rely on native XGBoost missing-value routing.
- **No Oversampling on Validation/Test:** Validation and Test splits retain true real-world class prevalence and temporal drift.
- **Calibration:** Fit Platt sigmoid calibration on `logit(raw_prob)` strictly on Validation (or chronological Validation sub-split `Val-Fit -> Val-Eval` for calibration diagnostics) and verify Brier score, LogLoss, and 10-bin ECE.
- **Threshold Selection:** Select operating threshold strictly on Validation (`select_validation_threshold()`). Never inspect or optimize thresholds on the untouched Test split.

---

## 3. Mandatory Evaluation Metrics & Acceptance Gate

All **six** Detexa criteria must pass simultaneously on the untouched Test split:

| Criterion | Required Target | Notes |
|---|---|---|
| `ROC-AUC` | `>= 0.85` | Global rank discrimination |
| `PR-AUC` (Average Precision) | `>= 0.40` | Imbalanced precision-recall area |
| `Precision` | `>= 0.60` | Alert quality at Validation-selected threshold |
| `Recall` | `>= 0.85` | Strict target (`FNR <= 0.15` implies `Recall >= 0.85`) |
| `FNR` | `<= 0.15` | Missed fraud rate (`1 - Recall`) |
| `F1` | `>= 0.65` | Harmonic balance at selected threshold |

**Mandatory Diagnostic Outputs:**
- Confusion matrix (`TN`, `FP`, `FN`, `TP`), `FPR`, and `False Alerts per Detected Fraud` (`FP / TP`)
- ROC curve and Precision–Recall curve
- `Precision @ Recall >= 0.75`, `Precision @ Recall >= 0.85`, and `Recall @ Precision >= 0.60`
- Probability calibration (`Brier score`, `LogLoss`, `10-bin ECE`)
- Segmented evaluation by `ProductCD` (transaction type), `TransactionAmt` band (`<= $50`, `$50–$250`, `> $250`), and `entity_proxy` history (`entity_unseen` vs `entity_seen`)
- Prevalence and PSI covariate-shift comparison across Train, Validation, and Test
