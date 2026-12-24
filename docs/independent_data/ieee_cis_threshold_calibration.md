# IEEE-CIS Calibration & Threshold Analysis Report

**Calibrator Config:** [calibrator_config.json](../../artifacts/ieee_cis_v1/models/calibrator_config.json)
**Threshold Config:** [threshold_config.json](../../artifacts/ieee_cis_v1/models/threshold_config.json)
**Threshold Analysis CSV:** [ieee_cis_threshold_analysis.csv](../../docs/independent_data/ieee_cis_threshold_analysis.csv)

---

## 1. Probability Calibration Comparison (`Val-Late` Chronological Holdout)

Because `xgb_tuned_spw3_depth8` was trained with `scale_pos_weight = 3.0`, raw predicted scores are shifted upward relative to true `3.5%` fraud prevalence. We compared calibration strictly on the `Val-Late` partition (chronologically split `Val-Late-Fit -> Val-Late-Eval` for unbiased selection, then refitted on full `Val-Late`):

| Method | `Val-Late-Eval` LogLoss | `Val-Late-Eval` Brier | `Val-Late-Eval` 10-bin ECE | `Val-Late-Eval` ROC-AUC | `Val-Late-Eval` PR-AUC |
|---|---:|---:|---:|---:|---:|
| **Uncalibrated (`none`)** | 0.08424 | 0.02035 | 0.00878 | 0.9096 | 0.5200 |
| **Platt Scaling (Selected)** | **0.08327** | **0.02015** | **0.00538** | **0.9096** | **0.5200** |
| **Isotonic Regression** | 0.08417 | 0.02054 | 0.00603 | 0.9086 | 0.4930 |

- **Selected Calibrator:** **Platt scaling** (`coef = 0.97787, intercept = -0.32135`), achieving the lowest LogLoss (`0.08327`), lowest Brier (`0.02015`), and lowest ECE (`0.00538`) without discretizing ranking (`PR-AUC` preserved at `0.5200`, whereas isotonic overfit probability plateaus and dropped `PR-AUC` to `0.4930`).
- **Out-of-Time Test Calibration:** On the untouched `88,581`-row Test partition, Platt scaling achieved **`ECE = 0.00285`**, **`Brier = 0.02167`**, and **`LogLoss = 0.08944`**.

![Calibration Curves](figures/model_v1/calibration_curves.png)

---

## 2. Operating Threshold Behavior (`Val-Late` Selection & Frozen Test Evaluation)

| Split | Policy | Threshold | Precision | Recall | F1 | FNR | FPR | False Alerts / Fraud |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `val_late` | **`best_f1` (Frozen Policy)** | **0.27974** | **0.6336** | 0.4451 | 0.5229 | 0.5549 | 0.0087 | 0.578 |
| `val_late` | `recall >= 0.75` | 0.04794 | 0.2138 | 0.7502 | 0.3328 | 0.2498 | 0.0933 | 3.677 |
| `val_late` | `recall >= 0.85` | 0.02404 | 0.1285 | 0.8502 | 0.2232 | 0.1498 | 0.1951 | 6.784 |
| `val_late` | `precision >= 0.60` | 0.27974 | 0.6336 | 0.4451 | 0.5229 | 0.5549 | 0.0087 | 0.578 |
| **`test` (Frozen)** | **Frozen `val_late` Threshold** | **0.27974** | **0.6124** | **0.4781** | **0.5370** | **0.5219** | **0.0109** | **0.633** |
| `test` (Diagnostic) | `recall >= 0.75` | 0.05499 | 0.2219 | 0.7502 | 0.3425 | 0.2498 | 0.0949 | 3.506 |
| `test` (Diagnostic) | `recall >= 0.85` | 0.02585 | 0.1313 | 0.8505 | 0.2275 | 0.1495 | 0.2029 | 6.617 |

### Acceptance Gate Transparency
- No threshold on `Val-Late` simultaneously satisfies `Precision >= 0.60`, `Recall >= 0.85`, and `F1 >= 0.65` (`val_late_meets_full_gate = False`).
- Rather than lowering precision below `15%` to artificially force `Recall >= 0.85`, the pipeline froze the `Val-Late` Best-F1 threshold (`0.27974`), which also satisfies `Precision >= 0.60` (`61.24%` on Test) and honestly fails the `Recall >= 0.85`, `FNR <= 0.15`, and `F1 >= 0.65` checks.

![Threshold Tradeoff Curve](figures/model_v1/threshold_tradeoff_curve.png)
