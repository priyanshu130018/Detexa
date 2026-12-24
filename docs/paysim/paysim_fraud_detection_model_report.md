# PaySim Fraud Detection Model Research & Evaluation Report

**Project:** Detexa Real-Time Fraud Detection Platform (Isolated ML Research Experiment)
**Selected Research Model:** `paysim_xgboost_v2` (XGBoost on 41 Causal Behavioural Features + Platt Sigmoid Calibration)
**Acceptance Gate Verdict:** **NOT PASSED** (3 of 6 numerical targets met on untouched Test; Recall `0.4265 < 0.75 / 0.85` and F1 `0.5727 < 0.65`)

---

## 1. Executive Summary

We audited, reproduced, and substantially improved Detexa's isolated PaySim fraud detection baseline without using any post-authorization balance fields, rule flags (`isFlaggedFraud`), raw account IDs, or intra-step/future leakage.

- **Baseline Reproduction (`v1`, 11 features):** Confirmed the existing notebook results on the chronological test split (`step 632..743`, `89,466` rows, `1,252` frauds): `ROC-AUC = 0.9351`, `Average Precision (PR-AUC) = 0.4285`, `Precision = 0.6112`, `Recall = 0.3315`, `F1 = 0.4298`, `FNR = 0.6685` (`TP=415, FP=264, FN=837`).
- **Causal Behavioural Feature Engineering & Drift Ablation:** Built a strict completed-step (`< current_step`) behavioural feature pipeline ([backend/scripts/paysim/paysim_features.py](../../backend/scripts/paysim/paysim_features.py)). Ablation experiments on Validation demonstrated that removing macro step-volume confounders (`prev_step_tx_count`, `prev_24h_mean_tx_per_step`) and raw `step` produced a drift-resistant **41-feature set (`Beh-41`)** that raised Validation `PR-AUC` from `0.4018` to **`0.5779`** and Validation `ROC-AUC` from `0.9446` to **`0.9734`**.
- **Improved Model Test Results (`v2`, `Beh-41 + Platt` at Validation Best-F1 threshold `0.384712`):**
  - **ROC-AUC:** `0.9672` (`+0.0321` vs baseline) — **PASS** (`>= 0.85`)
  - **Average Precision (PR-AUC):** `0.6386` (`+0.2101`, `+49.0%` relative) — **PASS** (`>= 0.40`)
  - **Precision:** `0.8711` (`+0.2599`, reducing False Positives from `264` to `79`) — **PASS** (`>= 0.60`)
  - **Recall:** `0.4265` (`+0.0950`, detecting `534` vs `415` frauds) — **FAIL** (`< 0.75` and `< 0.85`)
  - **FNR:** `0.5735` (`-0.0950` vs baseline) — **FAIL** (`> 0.15`)
  - **F1 Score:** `0.5727` (`+0.1429` vs baseline) — **FAIL** (`< 0.65`)
- **Probability Calibration:** Platt logistic calibration fitted strictly on Validation improved Test Expected Calibration Error (ECE) by **11.4x** (`0.05916 -> 0.00519`) and Test LogLoss by **2.4x** (`0.08357 -> 0.03457`) with zero ranking loss.
- **Honest Gate Assessment:** No threshold on Validation satisfies both `Precision >= 0.60` and `Recall >= 0.85` (best Validation Precision at `85%` Recall is **`0.1874`**; best Validation Recall at `60%` Precision is **`0.4746`**). Therefore, **`paysim_xgboost_v2` is NOT PASSED** for autonomous production deployment and remains an offline research artifact.

---

## 2. Dataset Provenance, Problem Statement & Acceptance Criteria

- **Dataset:** PaySim synthetic mobile-money simulation log ([PS_20174392719_1491204439457_log.csv](../../backend/data/raw/PS_20174392719_1491204439457_log.csv), `6,362,620` rows, `11` columns, `8,213` frauds = `0.1291%`, SHA-256 `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`).
- **Scope Constraint:** PaySim is synthetic mobile-money data and does **not** represent Indian UPI, card, or banking production traffic. Detexa's live FastAPI/Kafka/Redis/PostgreSQL/61-feature pipeline was left untouched.
- **Numerical Acceptance Targets:**
  - `ROC-AUC >= 0.85`
  - `Average Precision (PR-AUC) >= 0.40`
  - `Precision >= 0.60`
  - `Recall >= 0.75` and `FNR <= 0.15` (since $FNR = 1 - Recall$, `FNR <= 0.15` strictly requires **`Recall >= 0.85`**)
  - `F1 >= 0.65`

---

## 3. Chronological Data Preparation & Leakage Prevention

### Chronological Split (Intact Hourly Steps)
| Split | Step Range | Transactions | Fraud Cases | Fraud Rate |
|---|---|---:|---:|---:|
| **Training** | `1 .. 520` | 6,082,007 | 5,781 | 0.0951% |
| **Validation** | `521 .. 631` | 191,147 | 1,180 | 0.6173% |
| **Test (Untouched)** | `632 .. 743` | 89,466 | 1,252 | 1.3994% |

- **Excluded Leakage Fields:** `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `isFlaggedFraud`, `isFraud`, and raw `nameOrig`/`nameDest`. Full empirical leakage evidence is documented in [paysim_data_quality_report.md](../../docs/paysim/paysim_data_quality_report.md).
- **Strict Completed-Step Causal Rule:** Features for step $s$ are computed exclusively from completed steps $< s$ with zero same-step or future lookahead and zero target encoding. Comparing `Beh-41` computed on `Train` alone (`step <= 520`) against the full chronological pass yielded a maximum absolute difference of **`0.0`**.

---

## 4. Feature Engineering (`Beh-41`)

| Group | Features (41 Total) | Causal / Safety Notes |
|---|---|---|
| **Temporal (3)** | `hour`, `hour_sin`, `hour_cos` | Cyclical time-of-day only; raw `step` & `day` excluded to prevent step extrapolation |
| **Core Transaction (9)** | `amount`, `amount_log`, `is_zero_amount`, `dest_is_merchant`, 5 one-hot `type_*` | Pure authorization-time fields; `dest_is_merchant` derived from `M` prefix |
| **Origin History (14)** | `orig_prev_tx_count`, `orig_prev_total_amount`, `orig_prev_avg_amount`, `orig_prev_max_amount`, `orig_prev_unique_dest_count`, `orig_hours_since_last_tx`, `orig_tx_velocity`, `orig_prev_24h_count`, 5 `orig_prev_*_share`, `orig_prev_incoming_count` | Sparse in PaySim (`99.85%` of `nameOrig` appear once), computed strictly from steps `< s` |
| **Destination History (10)** | `dest_prev_tx_count`, `dest_prev_total_amount`, `dest_prev_avg_amount`, `dest_prev_max_amount`, `dest_prev_unique_orig_count`, `dest_hours_since_last_tx`, `dest_tx_velocity`, `dest_prev_24h_count`, `dest_prev_outgoing_count`, `dest_burst_ratio` | Dense & highly predictive (`84.9%` legit vs `36.7%` fraud prior-seen rate in `TRANSFER`/`CASH_OUT`) |
| **Relative Behaviour (5)** | `amount_diff_orig_avg`, `amount_ratio_orig_avg`, `amount_ratio_orig_total`, `amount_diff_dest_avg`, `amount_ratio_dest_avg` | `NaN` when prior count = 0 (XGBoost native missing-value routing) |

**Safely Excluded Proposed Features:**
- Any same-step statistics (same-hour `TRANSFER`+`CASH_OUT` pairing, intra-hour account velocity) because PaySim lacks intra-hour ordering.
- Prior fraud label averages (`orig_prev_fraud_rate`, `dest_prev_fraud_rate`) to avoid chargeback-delay / target leakage.
- Macro step-volume features (`prev_step_tx_count`, `prev_24h_mean_tx_per_step`), excluded after ablation showed they degraded cross-regime generalization.

---

## 5. Model Configurations, Weight Sweep & Hyperparameter Experiments

All model selection, weight sweeps, and hyperparameter tuning were performed strictly on **Training and Validation**.

### 5.1 `scale_pos_weight` Sweep (`Beh-43`, `max_depth=6, lr=0.05`)
| `scale_pos_weight` | Best Iter | Train Time (s) | Val ROC-AUC | Val PR-AUC | Val Best F1 | Val P@R=85% | Val R@P=60% |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | 1 | 37.0 | 0.9515 | 0.4492 | 0.5040 | 0.0454 | 0.3517 |
| `50.0` | 98 | 75.6 | 0.9666 | **0.5415** | **0.5123** | 0.0817 | **0.4424** |
| `100.0` | 124 | 82.5 | 0.9668 | 0.5268 | 0.5041 | 0.0900 | 0.4068 |
| `250.0` | 152 | 94.1 | **0.9673** | 0.5321 | 0.5050 | **0.0929** | 0.4254 |
| `500.0` | 25 | 50.1 | 0.9641 | 0.4979 | 0.4884 | 0.0598 | 0.3373 |
| `1051.07` (exact ratio) | 272 | 146.3 | 0.9667 | 0.5132 | 0.4883 | 0.0914 | 0.3992 |

Full class-ratio weighting (`1051.07`) slowed convergence (`272` trees) and hurt PR-AUC (`0.5132`), while moderate weights (`50–100`) improved gradient signal and Validation PR-AUC.

### 5.2 Feature Set Ablations & Hyperparameter Tuning (`Beh-41` Selection)
| Experiment | Features | Config (`depth/mcw/lr/spw`) | Best Iter | Time (s) | Val ROC-AUC | Val PR-AUC | Val F1 | Val P@R=85% |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `baseline_v1_repro` | Baseline-11 | `6 / 5 / 0.05 / 1051.07` | 71 | 31.5 | 0.9446 | 0.4018 | 0.4510 | 0.0449 |
| `beh43_spw_50` | Beh-43 | `6 / 5 / 0.05 / 50` | 98 | 75.6 | 0.9666 | 0.5415 | 0.5123 | 0.0817 |
| `hp_d5_mcw10_lr03_spw10` | Beh-43 | `5 / 10 / 0.03 / 10` | 42 | 51.5 | 0.9615 | 0.5449 | 0.5153 | 0.1131 |
| `hgb_unweighted` | Beh-43 | `HistGB (max_iter=200)` | — | 134.8 | 0.9458 | 0.3036 | 0.3138 | 0.0399 |
| `hgb_balanced` | Beh-43 | `HistGB (balanced)` | — | 138.7 | 0.9650 | 0.5276 | 0.4911 | 0.0834 |
| `hgb_beh41_balanced` | Beh-41 | `HistGB (balanced)` | — | 161.7 | 0.9730 | 0.5597 | 0.5368 | — |
| `beh41_d5_mcw10_lr03_spw10` | Beh-41 | `5 / 10 / 0.03 / 10` | 109 | 77.0 | 0.9727 | 0.5751 | 0.5421 | 0.1739 |
| `beh41_d6_mcw5_lr05_spw50` | Beh-41 | `6 / 5 / 0.05 / 50` | 41 | 59.7 | **0.9737** | 0.5681 | **0.5451** | **0.1974** |
| `beh41_d6_mcw20_lr03_spw25` | Beh-41 | `6 / 20 / 0.03 / 25` | 50 | 61.4 | 0.9719 | 0.5748 | 0.5450 | 0.1787 |
| **`beh41_d6_mcw10_lr04_spw100` (Selected)** | **Beh-41** | **`6 / 10 / 0.04 / 100`** | **44** | **74.6** | **0.9734** | **0.5779** | **0.5372** | **0.1874** |

### 5.3 Rolling-Origin Validation Stability (`Beh-41`, Selected Config)
| Rolling Fold | Train Steps | Val Steps | Val Rows | Val Fraud Rate | Best Iter | Val ROC-AUC | Val PR-AUC | Val F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Fold 1 (`normal -> normal`) | `1..312` | `313..408` | 1,600,518 | 0.0667% | 93 | 0.9718 | 0.4689 | 0.5246 |
| Fold 2 (`high -> drift`) | `1..408` | `409..520` | 94,590 | 1.2602% | 45 | 0.9751 | 0.5859 | 0.5351 |
| Fold 3 (`official val`) | `1..520` | `521..631` | 191,147 | 0.6173% | 44 | 0.9734 | 0.5779 | 0.5372 |

Notice that on Fold 2 (crossing the Day 17 volume collapse), `Beh-43` (with platform step volume) dropped to `ROC-AUC = 0.8876`, whereas `Beh-41` maintained **`ROC-AUC = 0.9751`** and **`PR-AUC = 0.5859`**.

![Rolling-Origin Stability Across Drift Regimes](../../docs/paysim/figures/15_rolling_origin_stability.png)

---

## 6. Calibration & Threshold Analysis (Validation Only)

### 6.1 Probability Calibration
Because `scale_pos_weight = 100` shifts log-odds upward (`uncalibrated mean predicted prob = 0.0658` vs actual `~0.0082` on `Val-Eval`), we tested Platt logistic regression on `logit(raw_prob)` and Isotonic regression on a chronological Validation split (`Val-Fit steps 521..576` -> `Val-Eval steps 577..631`):

| Calibration Method (`Val-Eval`) | Brier Score | Log Loss | ECE (10 bins) | PR-AUC | ROC-AUC | Mean Pred Prob |
|---|---:|---:|---:|---:|---:|---:|
| Uncalibrated | 0.01262 | 0.07457 | 0.05759 | 0.6439 | 0.9739 | 0.06576 |
| **Platt Sigmoid (Selected)** | **0.00490** | **0.01965** | **0.00290** | **0.6439** | **0.9739** | **0.00725** |
| Isotonic Regression | 0.00434 | 0.01873 | 0.00121 | 0.6132 | 0.9733 | 0.00776 |

Platt scaling was selected and fitted on full Validation (`coef = 1.6724`, `intercept = -2.4778`) because it preserves exact monotonic ranking (`PR-AUC = 0.6439`) while cutting ECE ~20x, whereas Isotonic step-binning degraded `PR-AUC` (`0.6439 -> 0.6132`). On untouched Test, Platt calibration reduced ECE from **`0.05916` to `0.00519`**, Brier from `0.01555` to `0.00833`, and LogLoss from `0.08357` to `0.03457`.

![Test Reliability Calibration Curve](../../docs/paysim/figures/11_test_calibration_curve.png)

### 6.2 Validation Threshold & Precision-Recall Trade-off
- **Combined Gate Feasibility:** **No threshold** on Validation satisfies both `Precision >= 0.60` and `Recall >= 0.85`.
- **At `Recall >= 0.85` (FNR <= 0.15):** Best Validation Precision is **`0.1874`** (threshold `0.012649`).
- **At `Recall >= 0.75`:** Best Validation Precision is **`0.2989`** (threshold `0.108145`).
- **At `Precision >= 0.60`:** Best Validation Recall is **`0.4746`** (same as Best-F1 point).
- **Selected Diagnostic Threshold (Best Validation F1):** **`0.384712`** calibrated (`0.768660` raw), yielding Validation `Precision = 0.6188`, `Recall = 0.4746`, `F1 = 0.5372`, `FNR = 0.5254`.

| Target Recall | Actual Val Recall | Best Val Precision | Val F1 | Calibrated Threshold |
|---:|---:|---:|---:|---:|
| 30% | 0.3169 | 0.9421 | 0.4743 | 0.526511 |
| 40% | 0.4042 | 0.7583 | 0.5274 | 0.468573 |
| 50% | 0.5000 | 0.5646 | 0.5303 | 0.327487 |
| 60% | 0.6000 | 0.4081 | 0.4858 | 0.230605 |
| 70% | 0.7000 | 0.3355 | 0.4536 | 0.151403 |
| 75% | 0.7500 | 0.2989 | 0.4274 | 0.108145 |
| 80% | 0.8000 | 0.2660 | 0.3992 | 0.093751 |
| 85% | 0.8500 | 0.1874 | 0.3071 | 0.012649 |
| 90% | 0.9000 | 0.0617 | 0.1155 | 0.001766 |

---

## 7. Final Untouched Test Set Results & Model Comparison

### 7.1 Model Comparison on Validation and Test (`89,466` rows, `1,252` frauds)
| Model | Split | ROC-AUC | PR-AUC (AP) | Precision | Recall | F1 | FNR | FPR | TP | FP | FN | False Alerts / Fraud |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline v1 (`XGB-11`) | Val | 0.9446 | 0.4018 | 0.5724 | 0.3720 | 0.4510 | 0.6280 | 0.00173 | 439 | 328 | 741 | 0.747 |
| Improved v2 (`XGB-Beh41+Platt`) | Val | **0.9734** | **0.5779** | **0.6188** | 0.4746 | **0.5372** | 0.5254 | 0.00182 | 560 | 345 | 620 | **0.616** |
| **Baseline v1 (`XGB-11`)** | **Test** | 0.9351 | 0.4285 | 0.6112 | 0.3315 | 0.4298 | 0.6685 | 0.00299 | 415 | 264 | 837 | 0.636 |
| `HGB-Beh41 (balanced)` | Test | **0.9676** | **0.6670** | 0.7584 | **0.4888** | **0.5945** | **0.5112** | 0.00221 | **612** | 195 | **640** | 0.319 |
| **Improved v2 (`XGB-Beh41+Platt`)** | **Test** | **0.9672** | **0.6386** | **0.8711** | **0.4265** | **0.5727** | **0.5735** | **0.00090** | **534** | **79** | **718** | **0.148** |

*(For reference only: applying the Validation `85%`-recall threshold `0.012649` on Test yields `Precision = 0.2816`, `Recall = 0.8235`, `F1 = 0.4197`, `TP = 1,031`, `FP = 2,630`, `2.55` false alerts per detected fraud.)*

### 7.2 Confusion Matrix (`Improved v2`, Test Threshold = `0.384712`)
- **True Negatives (TN):** `88,135`
- **False Positives (FP):** `79` (`FPR = 0.00090`, **70.1% fewer false alerts** than Baseline's `264`)
- **False Negatives (FN):** `718`
- **True Positives (TP):** `534` (`Fraud Detection Rate = 42.65%`, `0.148` false alerts per detected fraud)

![Test Precision-Recall Curves](../../docs/paysim/figures/09_test_pr_curves.png)

![Test ROC Curves](../../docs/paysim/figures/10_test_roc_curves.png)

![Confusion Matrix and Validation Threshold Trade-off](../../docs/paysim/figures/12_confusion_matrix_and_threshold_tradeoff.png)

### 7.3 Test Breakdown by Transaction Type & Time Segment
| Segment | Rows | Fraud | Fraud Rate | ROC-AUC | PR-AUC | Precision | Recall | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CASH_OUT` | 29,152 | 626 | 2.15% | 0.8361 | 0.5627 | 0.8815 | 0.4633 | 290 | 39 | 336 |
| `TRANSFER` | 8,827 | 626 | 7.09% | 0.9705 | 0.7306 | 0.8592 | 0.3898 | 244 | 40 | 382 |
| `CASH_IN` / `PAYMENT` / `DEBIT` | 51,487 | 0 | 0.00% | — | — | — | — | 0 | **0** | 0 |
| Early Test (`steps 632..668`) | 20,618 | 406 | 1.97% | 0.9520 | 0.5163 | 0.8354 | 0.3374 | 137 | 27 | 269 |
| Mid Test (`steps 669..705`) | 59,845 | 422 | 0.71% | 0.9815 | 0.7104 | 0.8143 | 0.5403 | 228 | 52 | 194 |
| Late Test (`steps 706..743`) | 9,003 | 424 | 4.71% | 0.9620 | 0.7929 | 1.0000 | 0.3986 | 169 | 0 | 255 |
| Day 30 (`steps 721..743`) | 272 | 272 | 100.00% | — | — | 1.0000 | 0.4632 | 126 | 0 | 146 |

---

## 8. Model Explainability (XGBoost Gain & Native TreeSHAP)

*Note: Feature importance and SHAP attributions quantify predictive association within the PaySim dataset and do not prove causal mechanisms.*

| Rank (Gain) | Feature | XGBoost Gain | Split Weight | Mean \|SHAP\| (n=5,000) | Interpretation |
|---:|---|---:|---:|---:|---|
| 1 | `dest_prev_unique_orig_count` | 77,456.3 | 11 | 0.0356 | First-time / low-fan-in destination accounts carry higher fraud concentration |
| 2 | `type_TRANSFER` | 24,248.2 | 138 | 0.3773 | Separates `TRANSFER` risk regime from non-fraudulent types |
| 3 | `dest_is_merchant` | 16,439.1 | 93 | **0.8218** | Merchant destinations (`M*`) have 0% fraud rate |
| 4 | `amount_log` | 15,791.3 | 150 | 0.1779 | Large transaction sizes strongly associate with fraud |
| 5 | `dest_prev_tx_count` | 12,002.2 | 204 | 0.2584 | Established destinations (`85%` legit vs `37%` fraud) sharply lower risk |
| 6 | `amount_ratio_dest_avg` | 10,935.2 | 99 | 0.1177 | Outsized incoming amount relative to destination's prior average |
| 7 | `hour` | 10,277.2 | 550 | 0.4425 | Off-peak night hours (`0–7`) carry dramatically higher fraud odds |
| 8 | `type_CASH_OUT` | 9,936.1 | 239 | 0.5277 | Second fraud-eligible transaction category |
| 12 | `amount_diff_dest_avg` | 6,142.3 | 123 | 0.0891 | Dollar-scale anomaly relative to destination baseline |
| 13 | `dest_hours_since_last_tx` | 4,671.6 | 237 | 0.4248 | Recency of prior activity on destination account |

![Top 15 Features by XGBoost Gain](../../docs/paysim/figures/13_feature_importance_gain.png)

![SHAP Summary Plot](../../docs/paysim/figures/14_shap_summary.png)

### Concrete Test Prediction Examples
1. **True Positive Fraud Example (`step=695`, `TRANSFER`, `amount=1,305,754.13`, `isFraud=1`):**
   - `raw_score = 0.8123`, `calibrated_probability = 0.4932`, **Decision: `FLAG_FRAUD`** (threshold `0.3847`).
   - Top positive SHAP drivers (log-odds from base `-2.628`): `amount` (`+1.122`), `type_TRANSFER` (`+0.883`), `amount_log` (`+0.612`), `hour_cos` at `hour=22` (`+0.540`), `amount_ratio_dest_avg=NaN` (`+0.477`), `dest_prev_tx_count=0` (`+0.342`).
2. **True Negative Legitimate Example (`step=687`, `CASH_OUT`, `amount=196,997.33`, `isFraud=0`):**
   - `raw_score = 0.0827`, `calibrated_probability = 0.0015`, **Decision: `APPROVE`**.
   - Key risk-reducing SHAP drivers: `amount` (`-0.382`), daytime `hour=14` (`-0.287`), established destination `dest_prev_tx_count=25` (`-0.167`), `amount_log` (`-0.136`), outweighing `CASH_OUT` (`+0.396`) and `dest_hours_since_last_tx=448` (`+1.010`).

---

## 9. Acceptance Criteria Verdict

| Metric | Target | Baseline v1 (Test) | Improved v2 (Test) | Status |
|---|---|---|---|---|
| ROC-AUC | `>= 0.85` | 0.9351 | **0.9672** | **PASS** |
| Average Precision (PR-AUC) | `>= 0.40` | 0.4285 | **0.6386** | **PASS** |
| Precision | `>= 0.60` | 0.6112 | **0.8711** | **PASS** |
| Recall | `>= 0.75` | 0.3315 | **0.4265** | **FAIL** |
| FNR (`<= 0.15` => `Recall >= 0.85`) | `<= 0.15` | 0.6685 | **0.5735** | **FAIL** |
| F1 Score | `>= 0.65` | 0.4298 | **0.5727** | **FAIL** |

**Overall Verdict:** **NOT PASSED** — Despite large improvements across every metric (`+0.2101` PR-AUC, `+0.2599` Precision, `3.3x` fewer false positives), without leaked post-authorization balances and without intra-hour ordering or recurring sender history (`99.85%` of `nameOrig` appear once), `Recall` at `Precision >= 0.60` cannot reach `0.85` (or `0.75`).

---

## 10. Recommendations for Future Work

1. **Sub-Hour / Exact Timestamps in Production:** In real-time platforms (like Detexa's streaming pipeline), exact millisecond timestamps enable safe intra-hour origin velocity and sequential `TRANSFER -> CASH_OUT` mule detection without leakage.
2. **Pre-Authorization Balance State:** Real payment gateways know an account's **actual pre-transaction balance** (`oldbalanceOrg`) before authorization without knowing post-transaction cancellation status—evaluating `amount / pre_auth_balance` safely in real systems can close the recall gap without post-authorization leakage.
3. **Two-Tier Triage Workflow:** Instead of a single hard block threshold, pair a high-precision auto-block tier (`p >= 0.385`, `87.1%` precision) with a step-up authentication / analyst review tier (`0.094 <= p < 0.385`, reaching `~80%` recall).
4. **Explore `HistGradientBoostingClassifier` Hyperparameter Tuning:** Un-tuned `HGB-Beh41` achieved `0.6670` Test PR-AUC (`0.5945` F1), suggesting further validation-driven tuning of `HistGradientBoostingClassifier` or LightGBM/CatBoost could yield modest additional gains.
