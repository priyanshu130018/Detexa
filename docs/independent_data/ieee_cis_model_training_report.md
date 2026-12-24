# IEEE-CIS Fraud Detection Model Training Report (`ieee_cis_xgb_v1.0.0`)

**Phase:** Detexa Phase 6 — Independent IEEE-CIS Model Development
**Training Pipeline:** [ieee_cis_train_pipeline.py](../../research/independent_data/ieee_cis_train_pipeline.py)
**Model Artifacts:** [artifacts/ieee_cis_v1/models/](../../artifacts/ieee_cis_v1/models/)
**Model Comparison CSV:** [ieee_cis_model_comparison.csv](../../docs/independent_data/ieee_cis_model_comparison.csv)

---

## 1. Independent Development & Isolation Confirmation

- Trained completely from scratch (`random_state = 42`) on verified IEEE-CIS data (`590,540` transactions, `20,663` frauds / `3.4990%`).
- Zero reuse of PaySim v1, v2, or v3 weights, calibrators, thresholds, or preprocessing artifacts.
- Zero modifications to `backend/app/`, [schema.py](../../backend/app/features/schema.py), or live production APIs/infrastructure.

### Chronological Partitioning (Zero Overlap, No Validation Shuffling)

| Partition | Rows | Fraud Count | Fraud Prevalence | Purpose |
|---|---:|---:|---:|---|
| **Train** (`dt < 10,438,003`) | 413,378 | 14,538 | 3.5169% | Preprocessor fitting & model weight training |
| **Val-Early** (`10,438,003 <= dt < val_mid`) | 44,290 | 1,593 | 3.5967% | Early stopping, feature selection & model selection |
| **Val-Late** (`val_mid <= dt < 13,151,880`) | 44,291 | 1,449 | 3.2715% | Unbiased calibration & threshold freezing |
| **Test (Holdout)** (`dt >= 13,151,880`) | 88,581 | 3,083 | 3.4804% | One-shot final evaluation (never touched during tuning) |

---

## 2. Candidate Model & Class-Weight Comparison (`468` Features, `exp_E1_raw_D`)

| Candidate | Family | Best Iter | Train (s) | Val-Early ROC-AUC | Val-Early PR-AUC | Val-Late ROC-AUC | Val-Late PR-AUC | Val-Late Best-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`xgb_tuned_spw3_depth8`** | XGBoost | **1198** | 252.95 | **0.9398** | **0.6888** | 0.9139 | **0.5334** | **0.5229** |
| `xgb_tuned_spw1_depth8` | XGBoost | 1195 | 240.03 | 0.9386 | 0.6853 | **0.9154** | 0.5297 | 0.5193 |
| `xgb_spw_3_depth6` | XGBoost | 799 | 144.19 | 0.9333 | 0.6684 | 0.9109 | 0.5162 | 0.5112 |
| `xgb_spw_1_depth6` | XGBoost | 792 | 144.77 | 0.9315 | 0.6669 | 0.9098 | 0.5121 | 0.5090 |
| `xgb_spw_sqrt_depth6` (`spw=5.24`) | XGBoost | 797 | 147.04 | 0.9339 | 0.6634 | 0.9060 | 0.5059 | 0.4998 |
| `xgb_spw_balanced_depth6` (`spw=27.43`) | XGBoost | 770 | 150.45 | 0.9315 | 0.6380 | 0.9011 | 0.4866 | 0.4915 |
| `hgb_unweighted` | HistGB | 300 | 79.01 | 0.9189 | 0.6307 | 0.8981 | 0.4834 | 0.4830 |
| `hgb_balanced` | HistGB | 300 | 80.97 | 0.9220 | 0.6076 | 0.8994 | 0.4551 | 0.4584 |

### Key Findings on Model & Weighting Selection
- **Selected Model (`xgb_tuned_spw3_depth8`):** Ranked #1 on `Val-Early` PR-AUC (`0.6888`) and also achieved the highest `Val-Late` PR-AUC (`0.5334`) and Best-F1 (`0.5229`).
- **Class-Weighting Lesson:** Moderate weighting (`scale_pos_weight = 3.0`) consistently improved PR-AUC over `spw = 1.0`, whereas aggressive `sqrt` (`5.24`) and full inverse (`27.43`) weighting **degraded PR-AUC** (`0.6634` / `0.6380`) and severely distorted probability calibration (`Val-Early` LogLoss worsened from `0.0747` to `0.1859`).
- **XGBoost vs HistGradientBoosting:** Regularized `XGBoost` (`depth=8, colsample_bytree=0.6, subsample=0.8, min_child_weight=10, reg_alpha=1.0, reg_lambda=5.0`) outperformed `HistGradientBoostingClassifier` by `+0.0581` Val-Early PR-AUC (`0.6888` vs `0.6307`).

![Model and Weighting Comparison](figures/model_v1/model_and_weighting_comparison.png)

---

## 3. Final Frozen Holdout Test Evaluation (`88,581` Rows, `3,083` Frauds)

Frozen configuration: `xgb_tuned_spw3_depth8` + `Platt scaling` (`coef = 0.9779, intercept = -0.3214`) + frozen threshold `0.27974`.

| Acceptance Criterion | Target | Observed Test | Status |
|---|---:|---:|:---:|
| **ROC-AUC** | `>= 0.85` | **0.9082** | **PASS** |
| **PR-AUC (Average Precision)** | `>= 0.40` | **0.5493** | **PASS** |
| **Precision** | `>= 0.60` | **0.6124** | **PASS** |
| **Recall** | `>= 0.85` | **0.4781** | **FAIL** |
| **FNR** | `<= 0.15` | **0.5219** | **FAIL** |
| **F1 Score** | `>= 0.65` | **0.5370** | **FAIL** |
| **Overall Gate** | **All 6 Pass** | **3 / 6 Passed** | **FAIL** |

- **Confusion Matrix (Test):** `TN = 84,565`, `FP = 933`, `FN = 1,609`, `TP = 1,474`
- **Operational Error Rates:** `FPR = 1.09%`, `False Alerts per Detected Fraud = 0.633`
- **Calibration on Test:** `Brier = 0.02167`, `LogLoss = 0.08944`, `10-bin ECE = 0.00285`

> [!WARNING]
> **Honest Gate Assessment:** While `ieee_cis_xgb_v1.0.0` achieves strong rank discrimination (`ROC-AUC = 0.9082`, `PR-AUC = 0.5493`) and high alert precision (`61.24%`), **no threshold on IEEE-CIS simultaneously reaches `Recall >= 0.85` and `Precision >= 0.60`**. Forcing `Recall >= 0.85` drops Test precision to `13.13%` (`6.62` false alerts per fraud).

![ROC and PR Curves on Test](figures/model_v1/roc_and_pr_curves_test.png)
