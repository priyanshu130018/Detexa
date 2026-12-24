# Detexa PaySim v2 Model Robustness & Generalization Audit Report

**Project:** Detexa Real-Time Fraud Detection Platform (Isolated PaySim Research Audit)
**Model Audited:** `paysim_xgboost_v2` (`XGB-Beh41` + Platt Sigmoid Calibration)
**Frozen Snapshot:** [backend/artifacts/paysim_v2_frozen_snapshot/manifest.json](../../backend/artifacts/paysim_v2_frozen_snapshot/manifest.json)
**Verdict:** **NOT PASSED** for production acceptance; **partially generalizable account signal (`+0.15` PR-AUC from destination history interaction), paired with heavy reliance on PaySim's synthetic diurnal hour artifact (`+0.14` PR-AUC) and a drifting unbounded recency feature (`dest_hours_since_last_tx`, PSI = `4.25`).**

---

## 1. Executive Summary

We conducted an independent robustness and generalization audit of the frozen `paysim_v2` model to determine whether it has learned genuine, transferable fraud behaviour or is exploiting PaySim simulator artifacts.

### Key Findings
1. **What Drives `paysim_v2` Performance (Feature Ablations A–G on Validation `521–631`):**
   - **Origin History (`17` features) contributes zero net value:** Removing all origin-history features (`D_no_orig_history`, `24` features) yields `ROC-AUC = 0.9728`, `PR-AUC = 0.5794`, `F1 = 0.5398`, virtually identical to `Full Beh41` (`ROC-AUC = 0.9734`, `PR-AUC = 0.5779`, `F1 = 0.5372`), because `99.85%` of PaySim origin accounts appear only once.
   - **Destination History (`12` features) provides `+0.1500` Validation PR-AUC lift—only via interaction:** Removing destination history (`B_no_dest_history`) drops Validation `PR-AUC` from `0.5779` to `0.4279` (`ROC-AUC` `0.9734 -> 0.9519`). However, pure destination history alone (`C_dest_history_only`) scores `ROC-AUC = 0.4937`, `PR-AUC = 0.0064` (random), proving destination history only works when combined with `type` (`TRANSFER`/`CASH_OUT`) and `amount`.
   - **PaySim's Diurnal Hour Artifact (`hour`, `hour_sin`, `hour_cos`) provides `+0.1373` Validation PR-AUC lift:** Removing the 3 time-of-day features (`E_no_time_features`) drops Validation `PR-AUC` from `0.5779` to **`0.4406`** and `F1` from `0.5372` to `0.4288`. Comparing `F_basic_tx_only` (`PR-AUC = 0.2716`) vs `G_no_account_history` (`tx + time`, `PR-AUC = 0.4271`) shows `+0.1555` PR-AUC comes solely from PaySim's synthetic night-hour anomaly (`hours 0–7` have uniform fraud injection while legitimate traffic collapses).
2. **Error Structure (`TP=532, FP=79, FN=720` on Frozen Test Snapshot vs `534/79/718` in Initial Report):**
   - **59.40% (`316/532`) of detected frauds** occur in night hours `0–7`, where Test `Recall = 84.04%` (`F1 = 0.8305`), whereas **91.67% (`660/720`) of missed frauds** occur during daytime hours `8–23`, where Test `Recall` collapses to **`24.66%`** (`F1 = 0.3920`).
   - Meanwhile, **87.34% (`69/79`) of False Positives** occur in night hours `0–7`.
3. **Unbounded Recency Drift (`dest_hours_since_last_tx`, PSI = `4.25`):**
   - Because simulation age expands monotonically (`1..743h`) and legitimate activity collapses after `step 408`, `dest_hours_since_last_tx` undergoes massive covariate shift (`PSI = 3.37 -> 3.56 -> 4.25`), yet ranks among top SHAP drivers (`0.345` in Fold 3, `0.425` on Test).
4. **Zero Leakage & Exact Parity Confirmed:** All 6 automated audit tests in [test_paysim_audit.py](../../backend/scripts/paysim/test_paysim_audit.py) passed (`100%`), confirming no target leakage, no future leakage, strict same-step isolation, and batch/single parity.

---

## 2. Existing Model Results & Frozen Artifact Manifest

All existing `v1` and `v2` artifacts, notebooks, and reports were preserved untouched. An immutable copy of `backend/artifacts/paysim_v2/` was frozen in [backend/artifacts/paysim_v2_frozen_snapshot/](../../backend/artifacts/paysim_v2_frozen_snapshot) with SHA-256 checksums recorded in [manifest.json](../../backend/artifacts/paysim_v2_frozen_snapshot/manifest.json).

- **Reported `v2` Test Metrics (`docs/paysim/paysim_model_metrics.json`, threshold `0.38471235`):** `ROC-AUC = 0.9672`, `PR-AUC = 0.6386`, `Precision = 0.8711`, `Recall = 0.4265`, `F1 = 0.5727`, `FNR = 0.5735`, `TP = 534`, `FP = 79`, `FN = 718`, `TN = 88,135` (**NOT PASSED**).
- **Frozen Snapshot Boundary Note:** Re-scoring the notebook-saved `paysim_xgboost_v2.json` against `decision_threshold.json` (`0.38471235`) yields `TP = 532, FP = 79, FN = 720, TN = 88,135` (`Precision = 0.8707`, `Recall = 0.4249`, `F1 = 0.5711`) because 2 boundary fraud transactions lie within `~1e-6` of `0.384712` across Python 3.10/3.11 notebook saves. Both sets of numbers are documented transparently; all downstream error/segment audits below analyze the exact `720` FN / `79` FP frozen snapshot predictions.

---

## 3. Feature Ablation Results (Train `1–520` -> Validation `521–631`)

All 7 configurations used identical XGBoost hyperparameters (`max_depth=6, min_child_weight=10, lr=0.04, subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, scale_pos_weight=100.0, early_stopping_rounds=75`) without touching Test `632–743`. Full CSV: [paysim_feature_ablation_results.csv](../../docs/paysim/paysim_feature_ablation_results.csv).

| Config | Description | Features | Best Iter | Time (s) | Val ROC-AUC | Val PR-AUC | Val Precision | Val Recall | Val F1 | Val FNR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A_full_beh41** | Full Beh41 feature set | 41 | 44 | 56.3 | **0.9734** | 0.5779 | 0.6188 | 0.4746 | 0.5372 | 0.5254 |
| **B_no_dest_history** | Without destination-history features | 29 | 48 | 46.1 | 0.9519 | 0.4279 | 0.4879 | 0.4254 | 0.4545 | 0.5746 |
| **C_dest_history_only** | Destination-history features only (`10` `dest_*`) | 10 | 0 | 27.0 | 0.4937 | 0.0064 | 0.0069 | 0.8797 | 0.0136 | 0.1203 |
| **D_no_orig_history** | Without origin-history features | 24 | 42 | 42.9 | 0.9728 | **0.5794** | 0.5231 | **0.5576** | **0.5398** | **0.4424** |
| **E_no_time_features** | Without transaction-time (`hour*`) features | 38 | 33 | 52.3 | 0.9532 | 0.4406 | 0.3568 | 0.5373 | 0.4288 | 0.4627 |
| **F_basic_tx_only** | Basic tx only (`amount*`, `type_*`, `dest_is_merchant`) | 9 | 76 | 32.5 | 0.9218 | 0.2716 | 0.7727 | 0.2017 | 0.3199 | 0.7983 |
| **G_no_account_history** | Without account-history (`tx + time`) | 12 | 14 | 19.8 | 0.9479 | 0.4271 | 0.6584 | 0.3593 | 0.4649 | 0.6407 |

**Interpretation:**
- **Origin History = Zero Lift:** `D_no_orig_history` (`PR-AUC = 0.5794`) matches or slightly edges `A_full_beh41` (`0.5779`).
- **Destination History Interaction = `+0.1500` PR-AUC:** `A` (`0.5779`) vs `B` (`0.4279`), yet `C` alone is random (`0.4937` ROC-AUC), confirming destination history is informative only conditioned on transaction type and amount.
- **Time-of-Day Simulator Artifact = `+0.1373` to `+0.1555` PR-AUC:** `A` (`0.5779`) vs `E` (`0.4406`), and `G` (`0.4271`) vs `F` (`0.2716`). Without PaySim's synthetic diurnal volume pattern, `F_basic_tx_only` achieves only `0.2716` PR-AUC and `0.3199` F1.

![Feature Ablation Comparison](../../docs/paysim/figures/robustness/01_ablation_comparison.png)

---

## 4. Rolling-Origin Temporal Validation Results

Expanding-window chronological folds strictly within `steps 1..631` (full CSV: [paysim_temporal_robustness_results.csv](../../docs/paysim/paysim_temporal_robustness_results.csv)):

| Fold | Train Steps | Val Steps | Val Rows | Val Fraud | Val Prevalence | Best Iter | Time (s) | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fold_1** | `1–300` | `301–400` | 1,713,380 | 1,076 | 0.0628% | 105 | 131.6 | 0.9720 | 0.4329 | 0.6852 | 0.4247 | 0.5244 |
| **Fold_2** | `1–400` | `401–500` | 274,777 | 1,084 | 0.3945% | 43 | 57.9 | **0.9767** | 0.5243 | 0.5532 | 0.4751 | 0.5112 |
| **Fold_3** | `1–500` | `501–631` | 211,347 | 1,400 | 0.6624% | 44 | 64.3 | 0.9735 | **0.5900** | 0.5227 | **0.5686** | **0.5446** |

- **Rank Discrimination Stability:** `ROC-AUC` remains tight (`0.9720–0.9767`) across a **10.5x** increase in fraud prevalence (`0.0628% -> 0.6624%`).
- **Prevalence-Driven Metric Shift:** `PR-AUC` rises monotonically (`0.4329 -> 0.5243 -> 0.5900`) primarily because the baseline random PR-AUC scales linearly with fraud prevalence (`10.5x`), not because per-transaction separability improved.

![Rolling-Origin Temporal Stability](../../docs/paysim/figures/robustness/02_rolling_origin_temporal_stability.png)

---

## 5. Destination-History Dependence Audit

Evaluating the frozen `v2` model on Validation and Test across destination history segments ([paysim_destination_history_analysis.csv](../../docs/paysim/paysim_destination_history_analysis.csv)):

| Test Segment | Rows | Fraud | Fraud Rate | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unseen Dest (`prev_cnt == 0`)** | 39,676 | 795 | 2.00% | **0.9882** | **0.7313** | 0.8874 | 0.4063 | 0.5574 |
| **Seen Dest (`prev_cnt > 0`)** | 49,790 | 457 | 0.92% | 0.9209 | 0.5422 | 0.8462 | 0.4573 | 0.5938 |
| `1 prior tx` | 6,750 | 88 | 1.30% | 0.9262 | 0.5899 | 0.9737 | 0.4205 | 0.5873 |
| `2–5 prior tx` | 16,991 | 177 | 1.04% | 0.9194 | 0.5317 | 0.8438 | 0.4576 | 0.5934 |
| `6–20 prior tx` | 20,933 | 154 | 0.74% | 0.9223 | 0.5716 | 0.8298 | **0.5065** | **0.6290** |
| `>20 prior tx` | 5,116 | 38 | 0.74% | 0.9003 | 0.3922 | 0.6842 | 0.3421 | 0.4561 |
| **`TRANSFER` & Unseen Dest** | 1,699 | 626 | **36.85%** | 0.7751 | 0.7308 | 0.8582 | 0.3866 | 0.5330 |
| **`TRANSFER` & Seen Dest** | 7,128 | **0** | **0.00%** | — | — | — | — | — |
| **`CASH_OUT` & Unseen Dest** | 5,145 | 169 | 3.28% | 0.8495 | 0.6308 | **0.9878** | 0.4793 | **0.6454** |
| **`CASH_OUT` & Seen Dest** | 24,007 | 457 | 1.90% | 0.8384 | 0.5430 | 0.8462 | 0.4573 | 0.5938 |

**Key Structural Discovery:**
- **100% of Test `TRANSFER` frauds (`626/626`) target an unseen destination (`dest_prev_tx_count == 0`)**, whereas `7,128` `TRANSFER` transactions to previously seen destinations contain **`0` frauds** (same exact pattern in Validation: `590/590` `TRANSFER` frauds had `dest_prev_tx_count == 0`, `15,013` seen-dest `TRANSFER`s had `0` frauds!). This reflects PaySim's fraud script creating/selecting fresh mule accounts for the `TRANSFER` leg.
- **Can `v2` detect fraud without repeated destinations?** **Yes.** On `Unseen Dest`, `v2` achieves `PR-AUC = 0.7313` (`TP=323`), and on `Seen Dest` (`CASH_OUT`), `v2` achieves `PR-AUC = 0.5422` (`TP=209`, `Recall=45.7%`). However, when `dest_prev_tx_count > 20`, `PR-AUC` drops sharply to `0.3922` (`Recall = 34.2%`), and inside `TRANSFER & Unseen Dest` (`36.85%` base fraud rate), within-segment `ROC-AUC` is only `0.7751`—showing limited separation among `TRANSFER`s to fresh accounts.

![Destination Dependence Audit](../../docs/paysim/figures/robustness/03_destination_dependence_audit.png)

---

## 6. False-Negative Investigation (`720` FN in Frozen Snapshot)

Full breakdown table: [paysim_false_negative_analysis.csv](../../docs/paysim/paysim_false_negative_analysis.csv).

| Test Outcome Group | Count | Share `TRANSFER` | Share `CASH_OUT` | Median Amount | **Night (`0–7h`) Share** | **Day (`8–19h`) Share** | Unseen Dest Share | Median Cal. Prob |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TP (Detected Fraud)** | 532 | 45.49% | 54.51% | **1,290,225** | **59.40%** | 20.11% | 60.71% | 0.5752 |
| **FN (Missed Fraud)** | 720 | 53.33% | 46.67% | **228,206** | **8.33%** | **73.47%** | 65.56% | 0.1213 |
| **FP (False Alarm)** | 79 | 50.63% | 49.37% | 190,672 | **87.34%** | 1.27% | 51.90% | 0.4631 |
| **TN (Approved Legit)** | 88,135 | 9.26% | 32.32% | 72,801 | 3.11% | 86.31% | 44.07% | 0.00025 |

### Dominant Missed-Fraud (`FN`) Patterns
1. **Daytime Moderate-Amount Frauds (`68.06%` of FNs, `490/720`):** Hours `8–23` with `amount < 500k` (median `120,583`, mean `prob_cal = 0.1008`). Without PaySim's night-hour boost or `>1M` amount signal, daytime frauds blend into legitimate traffic (`Day 8–23h Recall = 24.66%` vs `Night 0–7h Recall = 84.04%`).
2. **`TRANSFER` to Unseen Destination (`53.33%` of FNs, `384/720`):** Even though `TRANSFER & Unseen Dest` has a `36.85%` fraud rate, `384` daytime/smaller-amount cases fall below `0.3847` (mean `prob_cal = 0.2002`).
3. **Near-Misses (`34.86%` of FNs, `251/720`):** Score between `0.20` and `0.3847` (mean `prob_cal = 0.2750`, mean distance `0.1097` below threshold) — recoverable via step-up review/challenge queues.
4. **Extremely Low-Score Blind Spot (`29.58%` of FNs, `213/720` with `prob < 0.01`):** Predominantly daytime `CASH_OUT` to previously seen destinations (`FN_daytime_8_to_23_and_seen_dest`: `211` cases, mean `prob_cal = 0.0268`), which look indistinguishable from legitimate `CASH_OUT`s without intra-hour sequencing or pre-auth balance ratios.
5. **Day 30 Zero-Legit Steps (`20.28%` of FNs, `146/720`):** Even on Day 30 where `100%` of transactions are fraud, the model misses `146/272` (`53.7%`) because `Beh-41` properly excludes macro step-volume features and judges each transaction solely on its own features.

---

## 7. False-Positive Investigation (`79` FP in Frozen Snapshot)

- **Night-Hour Concentration (`87.34%` of FPs, `69/79`):** Almost all false alarms are legitimate `TRANSFER` (`40/79`) or `CASH_OUT` (`39/79`) transactions occurring during `0–7 AM` (`median amount = 190,672`, max `834,503`, `0` FPs above `1M`).
- **Near-Threshold Borderline (`91.14%` of FPs, `72/79`):** Score between `0.3847` and `0.50` (median `0.4631`). Only `7` FPs score `>= 0.50`.
- **Zero False Positives on Non-Risky Types:** `CASH_IN`, `PAYMENT`, and `DEBIT` produce **`0` false positives** across all `51,487` Test transactions.

![FN and FP Error Analysis](../../docs/paysim/figures/robustness/04_fn_fp_error_analysis.png)

---

## 8. Temporal Distribution Drift Analysis

### Exact Collapse Timeline
| Simulation Regime | Steps | Rows | Legit / Step | Fraud / Step | Fraud Rate |
|---|---:|---:|---:|---:|---:|
| **High-Volume Baseline** | `1–408` (Days 0–16) | 5,987,417 | **14,663.8** | 11.25 | 0.0766% |
| **Collapsed Late Train** | `409–520` (Days 17–21) | 94,590 | **833.9** (`-94.3%`) | 10.64 | 1.2602% |
| **Collapsed Validation** | `521–631` (Days 21–26) | 191,147 | 1,711.4 | 10.63 | 0.6173% |
| **Collapsed Test (excl. Day 30)** | `632–720` (Days 26–29) | 89,194 | 991.2 | 11.01 | 1.0987% |
| **Zero-Legit Day 30** | `721–743` (Day 30) | 272 | **0.0** | 11.83 | **100.00%** |

*(Brief transient volume collapses also occur at `steps 27–32` and `steps 49–120` on Days 1–4.)*

### Feature Covariate Shift (`PSI` vs High-Volume Baseline `1–408`)
| Feature | Late Train (`409–520`) PSI | Val (`521–631`) PSI | Test (`632–743`) PSI | Stability Assessment |
|---|---:|---:|---:|---|
| `amount_log` | 0.0050 | 0.0071 | 0.0008 | Stable |
| `dest_prev_tx_count` | 0.0016 | 0.0008 | 0.0008 | Stable |
| `type_TRANSFER` | 0.0020 | 0.0009 | 0.0029 | Stable |
| `type_CASH_OUT` | 0.0104 | 0.0048 | 0.0033 | Stable |
| `dest_is_merchant` / `type_PAYMENT` | 0.0018 | 0.0011 | 0.00004 | Stable |
| **`hour`** | 0.1224 | **0.2304** | **0.5231** | **Severe Shift** (diurnal ratio skewed by collapse) |
| **`dest_hours_since_last_tx`** | **3.3666** | **3.5582** | **4.2542** | **Extreme Shift** (unbounded age growth + dormancy) |

- **Regime Impact on `v2`:** Removing Day 30 (`steps 632–720`) lowers Test `PR-AUC` from `0.6386` to `0.6057` (`ROC-AUC = 0.9675`, `Precision = 0.8371`, `Recall = 0.4143`), confirming that `v2`'s ranking is not solely a Day 30 artifact—yet its daytime vs night split (`PR-AUC = 0.5526` day vs `0.9012` night; `Recall = 24.66%` day vs `84.04%` night) proves heavy exploitation of PaySim's synthetic diurnal volume pattern.

![Temporal Drift and PSI](../../docs/paysim/figures/robustness/05_temporal_drift_and_psi.png)

---

## 9. Leakage & Inference Consistency Checks

Executed automated pytest suite [test_paysim_audit.py](../../backend/scripts/paysim/test_paysim_audit.py) (**6/6 passed in 3.58s**):
1. `test_no_leakage_columns_in_schema`: Verified `feature_schema.json` contains exact 41 `BEHAVIOURAL_41_FEATURE_COLUMNS` and zero forbidden columns (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `isFlaggedFraud`, `isFraud`, `nameOrig`, `nameDest`, `step`, `day`, platform volume).
2. `test_no_future_or_target_leakage_in_batch_features`: Appending future transactions and adversarial labels/balances leaves earlier steps bit-for-bit identical (`assert_frame_equal`).
3. `test_same_step_isolation`: Adding same-step transactions for identical `nameOrig`/`nameDest` leaves features at that step unchanged (`assert_series_equal`).
4. `test_cold_start_account_behaviour`: Verified zero-history accounts produce `0.0` counts/sums/velocities and `NaN` for `hours_since_last_tx` and amount deviations/ratios.
5. `test_inference_rejects_post_authorization_and_target_fields`: Verified `predict_fraud` raises `ValueError` and `predict_fraud_safe` returns `REJECT_INVALID` whenever any balance or target field is passed.
6. `test_batch_vs_single_inference_and_calibration_consistency`: Verified `predict_batch` vs `predict_one` parity (`< 1e-6`) and exact monotonicity/formula match of Platt calibration (`calibrator_params.json`).

---

## 10. SHAP & Feature Importance Stability Across Folds

*(Note: Feature importance and SHAP attributions measure predictive association within PaySim, not causation.)*

- **Cross-Fold Rank Correlation (`41` features):**
  - **XGBoost Gain Spearman $\rho$:** `0.9765` (Fold 1 vs 2), `0.9395` (Fold 2 vs 3), `0.9415` (Fold 1 vs 3).
  - **Mean $|$SHAP$|$ Spearman $\rho$:** **`0.9753`** (Fold 1 vs 2), **`0.9610`** (Fold 2 vs 3), **`0.9641`** (Fold 1 vs 3).
- **Consistent Top Features:** `dest_is_merchant`, `type_CASH_OUT`, `type_CASH_IN`, `type_TRANSFER`, `hour`, `amount`, `amount_log`, `dest_prev_unique_orig_count`, `dest_prev_tx_count`, `amount_ratio_dest_avg`, `amount_diff_dest_avg` remain top-ranked in all 3 folds, while `dest_hours_since_last_tx` jumps in importance in Fold 3 (`0.163 -> 0.083 -> 0.345` SHAP) precisely as its PSI spikes (`3.56 -> 4.25`).
- **Worked SHAP Explanations:**
  - **Detected `CASH_OUT` Fraud (`TP`, `step=633, hour=8, amt=4,128,854, dest_prev=22`, `prob_cal=0.5152`):** Driven by `amount` (`+2.399`), `type_CASH_OUT` (`+1.502`), `amount_log` (`+1.207`), `dest_hours_since_last_tx=229` (`+0.718`), outweighing `dest_prev_tx_count=22` (`-0.366`).
  - **Detected `TRANSFER` Fraud (`TP`, `step=632, hour=7, amt=52,541, dest_prev=0`, `prob_cal=0.4513`):** Driven by `type_TRANSFER` (`+1.967`), `hour=7` (`+1.617`), `dest_prev_tx_count=0` (`+0.382`), outweighing modest `amount` (`-0.186`).
  - **Near-Miss Fraud (`FN`, `step=719, hour=22, amt=119,306, dest_prev=0`, `prob_cal=0.3003`):** `type_TRANSFER` (`+2.203`) and `dest_prev_tx_count=0` (`+0.513`) push risk up, but `amount=119,306` (`-0.297`) and non-night `hour=22` keep it `0.084` below threshold.
  - **Low-Score Missed Fraud (`FN`, `step=717, hour=20, amt=116,798, dest_prev=4`, `prob_cal=0.0041`):** Moderate daytime `CASH_OUT` to an established destination (`dest_prev_tx_count=4`: `-0.210`, `amount`: `-0.436`, `amount_ratio_dest_avg=0.549`: `-0.146`) looks indistinguishable from legitimate activity.

![SHAP Fold Stability](../../docs/paysim/figures/robustness/06_shap_fold_stability.png)

---

## 11. Threshold Robustness (Validation Only)

| Split / Fold | Fraud Prevalence | Best-F1 Raw Thr | Best-F1 | Prec @ Rec=75% | Prec @ Rec=85% | Rec @ Prec=60% | Meets Gate (`P>=0.60 & R>=0.85`)? |
|---|---:|---:|---:|---:|---:|---:|---|
| `Fold_1 (301–400)` | 0.0628% | `0.8959` | 0.5244 | 0.0527 | 0.0190 | 0.4247 | **NO** |
| `Fold_2 (401–500)` | 0.3945% | `0.7611` | 0.5112 | 0.2367 | 0.1313 | 0.3755 | **NO** |
| `Fold_3 (501–631)` | 0.6624% | `0.7075` | 0.5446 | 0.3152 | 0.2127 | 0.4864 | **NO** |
| `Official Val (521–631)` | 0.6173% | `0.7687` (`0.3847` cal) | 0.5372 | 0.2989 | 0.1874 | 0.4746 | **NO** |

- **No fold or validation window comes close to `Precision >= 0.60` at `Recall >= 0.85`** (best `Prec@Rec=85%` is `0.2127`).
- Raw Best-F1 thresholds drift downward (`0.8959 -> 0.7611 -> 0.7075`) as fraud prevalence climbs 10.5x, reinforcing why raw scores require recalibration when base rates shift.

![Threshold Robustness Across Folds](../../docs/paysim/figures/robustness/07_threshold_robustness_across_folds.png)

---

## 12. Research Limitations

1. **Synthetic Simulator Bias:** Up to ~`0.14–0.16` of `v2`'s `PR-AUC` relies on PaySim's synthetic diurnal hour curve (`hours 0–7` night spike) and `~0.03` of Test `PR-AUC` reflects Day 30's zero-legit steps.
2. **Unbounded Recency Covariate Shift:** `dest_hours_since_last_tx` exhibits `PSI = 4.25` due to expanding simulation horizon and legitimate traffic collapse.
3. **Cold-Start Origin Accounts:** `99.85%` of `nameOrig` IDs appear only once, preventing true customer behavioural baselining (`orig_*` features contribute `0.0` net lift).
4. **Coarse 1-Hour Granularity:** Without sub-hour timestamps, paired `TRANSFER -> CASH_OUT` mule velocity within the same hour cannot be safely captured without leakage.
5. **Not Production-Ready / Non-Transferable:** `paysim_v2` fails Recall (`0.4265 < 0.75 / 0.85`) and F1 (`0.5727 < 0.65`) targets, and PaySim synthetic mobile-money patterns do not transfer to real-world banking or Indian UPI fraud.

---

## 13. Recommendations for the Next Model Iteration

1. **Cap or Window `dest_hours_since_last_tx`:** Replace unbounded lifetime recency with bounded indicators (e.g., `dest_seen_in_7d`, `dest_seen_in_30d`, or `min(hours_since_last_tx, 168)`) to eliminate the `PSI = 4.25` horizon drift.
2. **Evaluate Time-Invariant Models (`E_no_time_features`) Alongside `hour`:** Benchmark models without raw `hour` (or with prevalence-adjusted priors) during validation so true behavioural signal is measured independently of PaySim's synthetic diurnal artifact.
3. **Prune Dead Origin Features:** Drop the 17 zero-gain `orig_*` features on PaySim to simplify the schema (`24` features in `D_no_orig_history` achieved `0.5794` Val PR-AUC with faster training).
4. **Tiered Risk Decisioning:** For offline research analysis, evaluate two-tier thresholds: an auto-flag tier (`p >= 0.385`, high precision `~87%`) plus a review queue (`0.15 <= p < 0.385`) capturing the `34.9%` near-miss FNs.
5. **Focus Real-World Production Development on Richer Schemas:** For Detexa's real-time banking/UPI pipelines, sub-second timestamps, recurring customer IDs, device/IP graphs, and pre-authorization balance state—not PaySim—are required to achieve `>= 85%` recall at `>= 60%` precision.
