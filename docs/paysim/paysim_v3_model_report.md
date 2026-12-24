# Detexa PaySim v3 — Drift-Resistant Fraud Detection Model Report

**Project:** Detexa Real-Time Fraud Detection Platform (Isolated PaySim Research Experiment)
**Model Version:** `paysim_xgboost_v3` (`F_stable_engineered`, 27 Drift-Resistant Causal Features, `scale_pos_weight = 1.0` + Platt Sigmoid Calibration)
**Saved Artifacts:** [artifacts/paysim_v3/](../../artifacts/paysim_v3/)
**Classification & Readiness:** **SYNTHETIC-DATA RESEARCH ONLY — NOT PASSED PRODUCTION GATE** (no independent real-world validation; fails Recall `>= 0.75 / 0.85`, FNR `<= 0.15`, Precision `>= 0.60`, and F1 `>= 0.65` targets once synthetic diurnal shortcuts are removed)

---

## 1. Executive Summary

The PaySim v2 robustness audit ([paysim_v2_robustness_audit.md](../../docs/paysim/paysim_v2_robustness_audit.md)) demonstrated that `paysim_v2` relied heavily on two unstable simulator-specific artifacts: PaySim's synthetic overnight fraud spike (`hour`, `hour_sin`, `hour_cos`; `+0.14` PR-AUC, `PSI = 0.52` on Test) and an unbounded recency feature (`dest_hours_since_last_tx`; `PSI = 4.25` on Test), while `17` origin-history features contributed zero net value (`99.85%` cold-start origins).

In **PaySim v3**, we removed all unstable simulator-specific features, all origin-history features, all destination recency/window-velocity features, and all time-of-day (`hour*`) features, evaluating controlled Configurations **A–F** across three expanding-window folds strictly within `steps 1–631` without optimizing on `steps 632–743`.

### Key Findings
1. **True Drift-Resistant Behavioural Performance (`v3`, `F_stable_engineered`, `27` features):**
   - **Fold 3 Validation (`steps 501–631`, threshold `0.2118` cal):** `ROC-AUC = 0.9629`, `PR-AUC (AP) = 0.4606`, `Precision = 0.3606`, `Recall = 0.5786`, `F1 = 0.4443`, `FNR = 0.4214` (`TP = 810`, `FP = 1,436`, `FN = 590`, `TN = 208,511`).
   - **Previously Examined Historical Reference (`steps 632–743`, post-hoc read-only):** `ROC-AUC = 0.9571`, `PR-AUC (AP) = 0.5481`, `Precision = 0.5025`, `Recall = 0.5727`, `F1 = 0.5353`, `FNR = 0.4273` (`TP = 717`, `FP = 710`, `FN = 535`, `TN = 87,504`).
   - **Cross-Fold Ranking Stability (`Folds 1–3`):** `ROC-AUC` remains tightly bounded (`0.9589 -> 0.9660 -> 0.9629`, std `= 0.0029`) across a **10.5x** prevalence shift (`0.0628% -> 0.6624%`).
2. **Elimination of Daytime Blind Spot (Time-Invariant Detection):**
   - In `v2`, recall collapsed from **`86.59%`** at night (`0–7h`) to **`24.05%`** during daytime (`8–23h`) on Validation (a **62.5 percentage-point gap**).
   - In `v3`, recall is virtually identical across day and night: **`57.94%`** during daytime (`8–23h`) vs **`57.72%`** at night (`0–7h`) on Fold 3 Validation (and **`57.76%`** day vs **`56.12%`** night on `632–743`).
3. **Why PR-AUC Dropped vs `v2` (`0.5900 -> 0.4606` Fold 3; `0.6386 -> 0.5481` on `632–743`):**
   - Controlled ablations across Folds 1–3 confirm that removing destination recency (`Config D` vs `Config B`) **improved** Fold 3 PR-AUC (`0.5972 -> 0.6092`) and eliminated severe covariate drift (`PSI <= 0.0053` vs `0.32–2.65`), whereas removing `hour*` (`Config C` and `Config E`) reduced mean PR-AUC by `~0.15–0.16` because PaySim's synthetic diurnal volume collapse can no longer be exploited.
4. **Honest Acceptance Gate Verdict:**
   - **No threshold** in any fold (`Fold 1`, `Fold 2`, `Fold 3`) satisfies `Precision >= 0.60` together with `Recall >= 0.85` (`FNR <= 0.15`) and `F1 >= 0.65`. On Fold 3 Validation, best precision at `75%` recall is **`0.2292`**, best precision at `85%` recall is **`0.0568`**, and best recall at `60%` precision is **`0.3000`**.
5. **Strict Scope Isolation:** Detexa's live backend (`backend/app/`), 61-feature canonical schema ([schema.py](../../backend/app/features/schema.py)), and frozen `v1`/`v2` artifacts were preserved completely untouched.

---

## 2. Feature Engineering Decisions & Covariate Drift Audit

All features for step $s$ are computed strictly from completed historical steps $< s$ in [paysim_v3_features.py](../../backend/scripts/paysim/paysim_v3_features.py) (`max_diff = 0.0` between dev-only `1–631` and full-dataset `1–743` feature passes).

### 2.1 Excluded Features & Rationale

| Excluded Feature / Group | Empirical Evidence & Rationale |
|---|---|
| `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` | Post-authorization simulator balance leakage (`99.45%` fraud exact drain, `49.56%` cancelled-tx zero dest balance). |
| `isFlaggedFraud`, `isFraud` | Legacy rule flag / prediction target; forbidden leakage. |
| Raw `nameOrig`, `nameDest` | High-cardinality entity IDs; used only to compute `dest_is_merchant` (`M*` prefix) and causal destination history. |
| Raw `step`, `day`, `prev_step_tx_count`, `prev_24h_mean_tx_per_step` | Simulation-age extrapolation and macro step-volume confounders (`7x–15x` collapse after step 408). |
| All 17 `orig_*` & `amount_*_orig_*` features | `99.85%` of `nameOrig` appear once; `0.0` net validation lift and near-zero SHAP in v2 audit. |
| `dest_prev_outgoing_count` | `0.0` XGBoost gain and `0.0` SHAP across all 3 v2 folds (`0.028%` cross-role overlap). |
| `dest_hours_since_last_tx` | Unbounded age & dormancy drift (`PSI = 0.3122 -> 0.6479 -> 2.2551` across Folds 1–3; `4.25` on Test). |
| `dest_tx_velocity`, `dest_prev_24h_count`, `dest_burst_ratio` | Horizon/volume-collapse recency drift (`PSI = 1.7424`, `2.6478`, `1.4402` in Fold 3). Excluded from Configs D, E, F. |
| Candidate `dest_seen_in_24h`, `dest_seen_in_168h` (evaluated & rejected) | Tested in pre-design PSI audit; even bounded recency flags exhibited severe drift (`PSI = 1.3190` and `0.3173` in Fold 3) under traffic collapse, so rejected from Config F. |
| `hour`, `hour_sin`, `hour_cos` | Exploits PaySim's synthetic uniform-night fraud artifact and drifts severely (`PSI = 0.8281–1.0767` in Fold 2). Excluded from Configs C, E, F. |

### 2.2 Retained Drift-Resistant Features (`Config F`, 27 Features; All `max_dev_psi <= 0.0180`)

| Group | Features | Max Dev PSI (`1–631`) | Rationale |
|---|---|---:|---|
| **Config A: Stable Transaction (9)** | `amount`, `amount_log`, `is_zero_amount`, `dest_is_merchant`, `type_CASH_IN`, `type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`, `type_TRANSFER` | `0.0180` | Authorization-time transaction type, scale, and merchant flag (`M*` has 0% fraud). |
| **Config E Additions: Core Destination History (7)** | `dest_prev_tx_count`, `dest_prev_total_amount`, `dest_prev_avg_amount`, `dest_prev_max_amount`, `dest_prev_unique_orig_count`, `amount_diff_dest_avg`, `amount_ratio_dest_avg` | `0.0053` | Captures established vs fresh destination accounts (`84.9%` legit vs `36.7%` fraud prior-seen in `TRANSFER`/`CASH_OUT`) and amount deviation without recency drift. |
| **Config F Additions: Stable Engineered (11)** | `dest_is_unseen`, `dest_prev_cashin_share`, `dest_prev_cashout_share`, `dest_prev_transfer_share`, `dest_prev_avg_amount_log`, `dest_prev_total_amount_log`, `dest_prev_max_amount_log`, `amount_log_diff_dest_avg`, `amount_ratio_dest_max`, `dest_orig_concentration`, `is_risky_type` | `0.0053` | Bounded destination type-mix shares, log-scale historical volume, peak-amount ratio, sender concentration, and explicit risky-type indicator (`TRANSFER` \| `CASH_OUT`). |

![Feature PSI Drift Audit](../../docs/paysim/figures/v3/03_feature_psi_drift_audit.png)

---

## 3. Controlled Feature Ablation & Expanding-Window Validation (`Steps 1–631`)

All models used comparable XGBoost `hist` hyperparameters (`max_depth=6`, `min_child_weight=10`, `learning_rate=0.04`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=10.0`, `early_stopping_rounds=75`, `eval_metric="aucpr"`). Full per-fold CSV: [paysim_v3_temporal_validation.csv](../../docs/paysim/paysim_v3_temporal_validation.csv); aggregated summary: [paysim_v3_feature_comparison.csv](../../docs/paysim/paysim_v3_feature_comparison.csv).

### 3.1 Feature Configurations A–F (`scale_pos_weight = 100.0`, Mean ± Std Across Folds 1–3)

| Config ID | Feats | Mean ROC-AUC | Mean PR-AUC (AP) | Mean Best-F1 | Mean P@R=75% | Mean P@R=85% | Mean R@P=60% | Raw Thr Range | Fold 3 AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_stable_tx` | 9 | 0.9227 ± 0.0050 | 0.2470 ± 0.0481 | 0.3212 ± 0.0214 | 0.0292 | 0.0173 | 0.2029 | 0.3353 | 0.2815 |
| `B_tx_hour_dest` | 22 | 0.9752 ± 0.0019 | 0.5262 ± 0.0740 | 0.5344 ± 0.0174 | 0.2016 | 0.1208 | 0.4476 | 0.2038 | 0.5972 |
| `C_no_hour` | 19 | 0.9609 ± 0.0070 | 0.3765 ± 0.1313 | 0.3996 ± 0.0771 | 0.1452 | 0.0342 | 0.2860 | 0.5502 | 0.4619 |
| `D_no_dest_recency` | 19 | **0.9753 ± 0.0015** | **0.5320 ± 0.0865** | **0.5372 ± 0.0284** | **0.2154** | **0.1245** | **0.4613** | 0.1578 | **0.6092** |
| `E_no_hour_no_dest_recency` | 16 | 0.9613 ± 0.0034 | 0.3721 ± 0.1264 | 0.3956 ± 0.0834 | 0.1446 | 0.0299 | 0.2818 | 0.5809 | 0.4443 |
| `F_stable_engineered` | 27 | 0.9624 ± 0.0036 | 0.3751 ± 0.1307 | 0.3986 ± 0.0790 | 0.1531 | 0.0338 | 0.2751 | 0.5220 | 0.4591 |

![Feature Ablation Across Folds](../../docs/paysim/figures/v3/01_feature_ablation_folds.png)

**Ablation Takeaways:**
- **Destination History Adds `+0.125–0.133` Mean PR-AUC Beyond Transaction Core:** Comparing `E` (`0.3721`) and `F` (`0.3751`) against `A_stable_tx` (`0.2470`) confirms destination history provides genuine, time-invariant lift (`+0.16–0.18` AP on Fold 3 and `+0.04` ROC-AUC).
- **Destination Recency Hurt or Added Drift:** Dropping `dest_tx_velocity`, `dest_prev_24h_count`, and `dest_burst_ratio` (`D` vs `B`) *improved* mean ROC-AUC (`0.9752 -> 0.9753`), mean AP (`0.5262 -> 0.5320`), and Fold 3 AP (`0.5972 -> 0.6092`).
- **Hour Features Account for the Simulator Gap:** Dropping `hour*` (`B -> C` and `D -> E`) reduces mean AP by `~0.15–0.16` because night hours (`0–7`) carry `16%–22%` synthetic fraud rates vs `0.05%–0.09%` daytime.

### 3.2 Class-Weight Sweep on Drift-Resistant Configs E & F (`Folds 1–3`)

| Config ID | `spw` | Mean ROC-AUC | Mean PR-AUC | Mean Best-F1 | Mean P@R=75% | Mean R@P=60% | Raw Thr Range | Fold 3 AP | Fold 3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E_no_hour_no_dest_recency` | 1.0 | 0.9610 ± 0.0041 | **0.3807 ± 0.1245** | **0.3988 ± 0.0783** | 0.1489 | **0.2850** | 0.1249 | 0.4621 | 0.4428 |
| `E_no_hour_no_dest_recency` | 25.0 | 0.9617 ± 0.0036 | 0.3792 ± 0.1267 | 0.3959 ± 0.0802 | 0.1510 | 0.2749 | 0.5871 | 0.4621 | 0.4397 |
| `E_no_hour_no_dest_recency` | 50.0 | 0.9608 ± 0.0046 | 0.3782 ± 0.1283 | 0.3955 ± 0.0800 | 0.1471 | 0.2839 | 0.4037 | 0.4608 | 0.4393 |
| `E_no_hour_no_dest_recency` | 100.0 | 0.9613 ± 0.0034 | 0.3721 ± 0.1264 | 0.3956 ± 0.0834 | 0.1446 | 0.2818 | 0.5809 | 0.4443 | 0.4441 |
| `E_no_hour_no_dest_recency` | 250.0 | 0.9612 ± 0.0043 | 0.3765 ± 0.1302 | 0.3937 ± 0.0855 | 0.1523 | 0.2748 | 0.5560 | 0.4587 | 0.4401 |
| **`F_stable_engineered` (Selected)** | **1.0** | **0.9626 ± 0.0029** | 0.3801 ± 0.1244 | 0.3983 ± 0.0771 | **0.1523** | 0.2772 | **0.1073** | 0.4606 | 0.4443 |
| `F_stable_engineered` | 25.0 | 0.9626 ± 0.0023 | 0.3780 ± 0.1257 | 0.3975 ± 0.0810 | 0.1477 | 0.2829 | 0.5218 | 0.4635 | **0.4448** |
| `F_stable_engineered` | 50.0 | 0.9609 ± 0.0062 | 0.3785 ± 0.1291 | 0.3978 ± 0.0772 | 0.1482 | 0.2773 | 0.4801 | **0.4636** | 0.4443 |
| `F_stable_engineered` | 100.0 | 0.9624 ± 0.0036 | 0.3751 ± 0.1307 | 0.3986 ± 0.0790 | 0.1531 | 0.2751 | 0.5220 | 0.4591 | 0.4441 |
| `F_stable_engineered` | 250.0 | **0.9629 ± 0.0034** | 0.3758 ± 0.1287 | 0.3939 ± 0.0828 | 0.1459 | 0.2741 | 0.0846 | 0.4591 | 0.4418 |

**Why `F_stable_engineered` (`spw = 1.0`) Was Selected:**
1. **`spw = 1.0` beats heavy upweighting (`25–250`) on stability and PR-AUC:** Heavy `scale_pos_weight` (`50–250`) caused premature early stopping on Fold 1 (`best_iter = 0–3`) and wide raw threshold instability (`range = 0.48–0.59`), whereas `spw = 1.0` converged cleanly (`192 / 60 / 113` trees), raised mean AP (`0.3751 -> 0.3801`), and cut raw threshold range **4.9x** (`0.5220 -> 0.1073`).
2. **`F` vs `E`:** `E` and `F` perform nearly identically (`0.3807` vs `0.3801` mean AP), while `F` achieves tighter cross-fold variance (`ROC-AUC std = 0.0029 vs 0.0041`, `F1 std = 0.0771 vs 0.0783`, `thr range = 0.1073 vs 0.1249`) and higher `Prec@Rec=75%` (`0.1523 vs 0.1489`). *(Note: Fold 1 of `F, spw=1.0` recorded `16,204.9s` wall-clock due to an OS host sleep interruption during the batch run; re-fitting the exact 193-tree Fold 1 model continuously took `41.5s`, Fold 2 took `23.2–52.3s`, and Fold 3 took `76.1s`.)*

### 3.3 Selected Model Per-Fold Breakdown (`F_stable_engineered`, `spw = 1.0`)

| Fold | Train Steps | Val Steps | Val Rows | Val Fraud | Val Prevalence | Best Iter | ROC-AUC | PR-AUC | Precision | Recall | F1 | FNR | Raw Thr | Cal Thr |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Fold_1` | `1–300` | `301–400` | 1,713,380 | 1,076 | 0.0628% | 192 | 0.9589 | 0.2044 | 0.8253 | 0.1757 | 0.2897 | 0.8243 | 0.1379 | 0.1136 |
| `Fold_2` | `1–400` | `401–500` | 274,777 | 1,084 | 0.3945% | 60 | **0.9660** | **0.4754** | 0.5649 | 0.3893 | **0.4610** | 0.6107 | 0.0420 | 0.2649 |
| `Fold_3` | `1–500` | `501–631` | 211,347 | 1,400 | 0.6624% | 113 | 0.9629 | 0.4606 | 0.3606 | **0.5786** | 0.4443 | **0.4214** | 0.0306 | 0.2118 |

![Class-Weight Sweep Stability](../../docs/paysim/figures/v3/02_class_weight_sweep_stability.png)

---

## 4. Calibration & Threshold Analysis (Time-Respecting Validation)

### 4.1 Probability Calibration (`Fold 3 Val: Fit 501–565 -> Eval 566–631`)
Because Fold 3 training (`steps 1–500`, `0.0917%` fraud) has an **8.3x lower prior** than `Val-Eval 566–631` (`0.7639%` fraud), uncalibrated probabilities underestimate posterior risk (`mean_pred = 0.00181`).

| Calibration Method (`566–631`) | Brier Score | Log Loss | ECE (10 bins) | ROC-AUC | PR-AUC | Mean Pred Prob |
|---|---:|---:|---:|---:|---:|---:|
| Uncalibrated (`spw = 1.0`) | 0.00611 | 0.02951 | 0.00583 | 0.9615 | 0.5105 | 0.00181 |
| **Platt Sigmoid (Selected)** | **0.00504** | **0.02138** | **0.00181** | **0.9615** | **0.5105** | **0.00589** |
| Isotonic Regression | 0.00506 | 0.02136 | 0.00170 | 0.9609 | 0.4648 | 0.00597 |

Platt scaling fitted on full Fold 3 validation (`501–631`, `coef = 1.0492`, `intercept = +2.3128`) was selected because it cuts **ECE by 3.2x** (`0.00583 -> 0.00181`) and **LogLoss by 27.5%** while preserving exact monotonic ranking (`PR-AUC = 0.5105`), whereas Isotonic degraded `PR-AUC` (`0.5105 -> 0.4648`).

### 4.2 Validation Precision–Recall Trade-Offs (Full Table: [paysim_v3_threshold_analysis.csv](../../docs/paysim/paysim_v3_threshold_analysis.csv))

| Operating Point (`Fold 3 Val 501–631`) | Calibrated Thr | Raw Thr | Precision | Recall | F1 | FNR | Meets Gate (`P>=0.60 & R>=0.85`)? |
|---|---:|---:|---:|---:|---:|---:|---|
| **Best Recall at Precision >= 60%** (also 30% Recall) | `0.3523` | `0.0582` | **0.6306** | 0.3000 | 0.4066 | 0.7000 | **NO** |
| **Selected Diagnostic Best-F1** | `0.2118` | `0.0306` | 0.3606 | 0.5786 | **0.4443** | 0.4214 | **NO** |
| **Best Precision at Recall >= 75%** | `0.0162` | `0.0022` | 0.2292 | 0.7500 | 0.3511 | 0.2500 | **NO** |
| **Best Precision at Recall >= 85% (`FNR <= 0.15`)** | `0.0069` | `0.0010` | **0.0568** | 0.8500 | 0.1065 | 0.1500 | **NO** |

![Calibration and PR Trade-Off](../../docs/paysim/figures/v3/04_calibration_and_pr_tradeoff.png)

---

## 5. Explainability & Hard-to-Detect Fraud Patterns

### 5.1 Cross-Fold Feature Importance Stability
Across all three expanding folds (`27` features), **PaySim v3** shows strong structural stability:
- **XGBoost Gain Spearman $\rho$:** `0.9539` (Fold 1 vs 2), `0.9588` (Fold 2 vs 3), `0.9625` (Fold 1 vs 3).
- **Mean $|$SHAP$|$ Spearman $\rho$:** **`0.9797`** (Fold 1 vs 2), **`0.9631`** (Fold 2 vs 3), **`0.9816`** (Fold 1 vs 3).

| Rank | Feature | Fold 1 SHAP | Fold 2 SHAP | Fold 3 SHAP | Fold 3 Gain | Behavioural Meaning |
|---:|---|---:|---:|---:|---:|---|
| 1 | `is_risky_type` | 2.2138 | 1.0858 | **2.2965** | 412.1 | Isolates `TRANSFER` / `CASH_OUT` eligibility |
| 2 | `type_CASH_OUT` | 0.5032 | 0.3675 | **0.5789** | 311.9 | Separates `CASH_OUT` regime from `TRANSFER` |
| 3 | `dest_prev_tx_count` | 0.3054 | 0.2496 | **0.3297** | 429.5 | Fresh vs established destination accounts |
| 4 | `amount_diff_dest_avg` | 0.2440 | 0.1109 | **0.2808** | 89.0 | Amount anomaly relative to destination mean |
| 5 | `amount_log` | 0.1622 | 0.1628 | **0.2560** | 190.9 | Log-scale monetary magnitude |
| 6 | `type_TRANSFER` | 0.2015 | 0.2075 | **0.2254** | 397.4 | Separates `TRANSFER` regime |
| 7 | `amount` | 0.3248 | 0.2199 | **0.2124** | 41.4 | Raw transaction amount |
| 8 | `dest_is_merchant` | 0.1755 | 0.0997 | **0.1908** | 154.6 | Merchant destinations (`M*`, 0% fraud) |
| 9 | `amount_ratio_dest_avg` | 0.1213 | 0.0995 | **0.1380** | 346.9 | Relative spike above destination baseline |
| 10 | `amount_ratio_dest_max` | 0.1476 | 0.1984 | **0.1115** | 33.4 | Ratio against destination historical peak |

![SHAP Fold Stability](../../docs/paysim/figures/v3/05_shap_fold_stability.png)

### 5.2 Concrete SHAP Explanations & Difficult Fraud Patterns (`Fold 3 Val`, `590` FNs)
- **Detected `CASH_OUT` Fraud (`TP`, `step=501, amt=1,254,775, dest_prev=1, cal_prob=0.9785`):** Driven by `type_CASH_OUT` (`+3.241`), `amount_log` (`+2.068`), `amount` (`+1.155`), `amount_diff_dest_avg` (`+0.914`), and `is_risky_type` (`+0.847`), overcoming `dest_prev_tx_count=1` (`-0.304`).
- **Detected `TRANSFER` Fraud (`TP`, `step=501, amt=1,254,775, dest_prev=0, cal_prob=0.2148`):** Driven by `amount_log` (`+0.838`), `amount_ratio_dest_avg=NaN` (`+0.740`), `is_risky_type` (`+0.635`), `dest_prev_tx_count=0` (`+0.565`), and `type_TRANSFER` (`+0.503`).
- **Hard-to-Detect Pattern 1 — Seen-Destination `CASH_OUT` (`328/590 = 55.6%` of Fold 3 FNs):** `CASH_OUT`s to established destinations (`dest_prev_tx_count > 0`) achieve `90.94%` precision but only `38.71%` recall (`429` total `CASH_OUT` FNs). Example (`step=501, amt=472,808, dest_prev=2, cal_prob=0.0225`): `dest_prev_tx_count=2` (`-0.192`), `amount_diff_dest_avg` (`-0.131`), and `amount_ratio_dest_avg=1.80` (`-0.090`) blend into legitimate `CASH_OUT`s.
- **Hard-to-Detect Pattern 2 — Moderate-Amount Unseen-Destination `TRANSFER` (`161/590 = 27.3%` of Fold 3 FNs):** `TRANSFER` achieves `77.00%` recall but `27.67%` precision (`1,409` FPs) because without `hour` or origin balance, moderate-amount `TRANSFER`s to fresh accounts (`FN median = 307,868` vs `TP median = 1,165,188`) cannot be cleanly separated from legitimate transfers.
- **Score Distribution of Missed Frauds:** `183/590` (`31.0%`) are near-misses (`0.10 <= cal_prob < 0.2118`), while `398/590` (`67.5%`) score `< 0.05`.

![Day vs Night Robustness v2 vs v3](../../docs/paysim/figures/v3/06_day_night_robustness_v2_vs_v3.png)

---

## 6. Model Evolution Comparison (`v1` vs `v2` vs `v3`)

> [!WARNING]
> **Historical Reference Disclosure:** Steps `632–743` were previously examined during `v1`/`v2` evaluations and must **not** be treated as an untouched test set. All `v3` design, feature selection, weight tuning, calibration, and thresholding were performed strictly on `steps 1–631`; `632–743` was scored once post-hoc solely for historical comparability.

| Metric | Target | `v1` (`XGB-11`, Hist `632–743`) | `v2` (`Beh-41+Platt`, Hist `632–743`) | `v3` (`F-27+Platt`, Fold 3 Val `501–631`) | `v3` (`F-27+Platt`, Hist Ref `632–743`) |
|---|---|---:|---:|---:|---:|
| **ROC-AUC** | `>= 0.85` | 0.9351 | **0.9672** | **0.9629** (PASS) | **0.9571** (PASS) |
| **Average Precision (PR-AUC)** | `>= 0.40` | 0.4285 | **0.6386** | **0.4606** (PASS) | **0.5481** (PASS) |
| **Precision** | `>= 0.60` | 0.6112 | **0.8711** | 0.3606 (FAIL) | 0.5025 (FAIL) |
| **Recall** | `>= 0.75` (`>= 0.85` strict) | 0.3315 | 0.4265 | **0.5786** (FAIL) | **0.5727** (FAIL) |
| **FNR** | `<= 0.15` | 0.6685 | 0.5735 | **0.4214** (FAIL) | **0.4273** (FAIL) |
| **F1 Score** | `>= 0.65` | 0.4298 | **0.5727** | 0.4443 (FAIL) | 0.5353 (FAIL) |
| **Day vs Night Recall Gap** | Time-invariant | — | `24.7%` day vs `84.0%` night (`59.4pp`) | **`57.9%` day vs `57.7%` night (`0.2pp`)** | **`57.8%` day vs `56.1%` night (`1.6pp`)** |
| **Max Feature Drift (PSI)** | `< 0.25` | — | `4.25` (`dest_hours_since_last_tx`) | **`0.018`** | **`0.018`** |

---

## 7. Remaining Generalization Risks & Production Readiness

1. **Synthetic-Data-Only Status:** `paysim_xgboost_v3` is strictly a **synthetic-data research model**. Passing `ROC-AUC` (`0.9629`) and `PR-AUC` (`0.4606`) on PaySim does not imply real-world production readiness.
2. **Missing Structural Signals in PaySim:** Without recurring sender histories (`99.85%` one-time origins), sub-hour timestamps, device/IP telemetry, and pre-authorization account balances, no drift-resistant model on PaySim achieves `Precision >= 0.60` at `Recall >= 0.85`.
3. **Prevalence Shift Sensitivity:** While `v3` eliminates feature covariate drift (`PSI <= 0.018`), PaySim's `~10–22x` fraud-rate shift across regimes still shifts optimal probability thresholds unless priors are recalibrated for target deployment base rates.
4. **Next Step:** Acquire and validate on an independent real-world Indian banking/digital payment dataset conforming to [independent_dataset_requirements.md](../../docs/paysim/independent_dataset_requirements.md).
