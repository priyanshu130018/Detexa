# IEEE-CIS Temporal Drift & Ablation Report

**Temporal Metrics CSV:** [ieee_cis_temporal_metrics.csv](../../docs/independent_data/ieee_cis_temporal_metrics.csv)
**SHAP & PSI Summary:** [shap_and_psi_summary.csv](../../artifacts/ieee_cis_v1/models/shap_and_psi_summary.csv)

---

## 1. Temporal Drift Ablation (Experiment E1 vs E2 vs E3)

Evaluated with fixed `XGBoost (max_depth=6, scale_pos_weight=1.0, random_state=42)`:

| Variant | Feature Count | Val-Early ROC-AUC | Val-Early PR-AUC | Val-Late ROC-AUC | Val-Late PR-AUC | Val-Late Best-F1 |
|---|---:|---:|---:|---:|---:|---:|
| **E1: Raw Eligible `D1`–`D15`** | 468 | 0.9315 | **0.6669** | **0.9098** | 0.5121 | 0.5090 |
| **E2: Anchor-Normalized `D1`–`D15`** (`TransactionDT/86400 - D_i`, `D9` kept) | 468 | **0.9332** | 0.6651 | 0.9094 | **0.5246** | **0.5172** |
| **E3: Exclude All `D1`–`D15`** | 453 | 0.9258 | 0.6556 | 0.8988 | 0.5056 | 0.5088 |

### Did Anchor Normalization (`E2`) Help?
- **Mixed / Nuanced Empirical Answer:**
  1. On **`Val-Late`** (further out in time, days `135.5–151.2`), `E2` improved `PR-AUC` (`0.5246` vs `0.5121`) and `Best-F1` (`0.5172` vs `0.5090`), while `E1` barely edged `E2` on `Val-Early` PR-AUC (`0.6669` vs `0.6651`) — so automated `Val-Early` selection picked `E1`.
  2. **Crucial Covariate-Shift Diagnostic (PSI):** Subtracting `D_i` from `TransactionDT / 86400` **dramatically increased PSI** from Train to Test across every `D*` column (`D1` PSI: `0.0226 -> 1.8304`, `D3`: `0.0351 -> 2.2125`, `D10`: `0.0745 -> 1.2908`, `D15`: `0.0900 -> 0.9977`).
  3. **Why PSI Spiked:** For brand-new cards (`D1 = 0`), `TransactionDT / 86400 - 0` equals the **current dataset day** (`151–182` in Test vs `0–120` in Train), shifting new-card values outside Train's support and re-introducing monotonic time-index leakage into tree splits.
  4. **Takeaway:** Anchor normalization should **not** be applied blindly when `D_i == 0` encodes cold-start cards; excluding unstable `D*` (`E3`) is safer against horizon drift (`Val-Late PR-AUC = 0.5056`), while raw `D*` (`E1`) retains low-to-moderate PSI except `D11` (`PSI = 0.331`).

---

## 2. Performance Over Chronological Holdout Test Windows

Test (`88,581` rows, days `151.2–182.0`) split into three consecutive equal-count chronological windows (`29,527` rows each):

| Window | `TransactionDT` Range | Rows | Fraud Count | Prevalence | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Test Window 1** | `13,151,880–13,990,904` | 29,527 | 870 | 2.95% | 0.9086 | 0.5599 | 0.6154 | 0.4966 | 0.5496 | 0.0182 | 0.0049 |
| **Test Window 2** | `13,990,941–14,857,872` | 29,527 | 1,044 | 3.54% | 0.8951 | 0.5136 | 0.5858 | 0.4416 | 0.5035 | 0.0233 | 0.0027 |
| **Test Window 3** | `14,857,875–15,811,131` | 29,527 | 1,169 | 3.96% | **0.9186** | **0.5729** | **0.6329** | **0.4970** | **0.5568** | 0.0235 | 0.0027 |

Performance remains consistent across the final 31 days (`ROC-AUC` `0.895–0.919`, `PR-AUC` `0.514–0.573`, `ECE < 0.005`), with no monotonic late-horizon collapse.

![Segment and Temporal Performance](figures/model_v1/segment_and_temporal_performance.png)

---

## 3. Top Covariate-Drift Features (Train -> Test PSI)

| Feature | Origin | PSI (Train->Val) | PSI (Train->Test) | Mean `|SHAP|` | Drift Cause |
|---|---|---:|---:|---:|---|
| `id_13` | `Identity_id` | 0.6272 | **0.6493** | 0.0234 | Masked browser/ID version evolution |
| `id_31` | `Identity_id` | 0.6297 | **0.5810** | 0.0270 | Browser/OS string distribution shift |
| `graph_shared_device_users` | `Detexa_Causal_Mapped` | 0.4050 | **0.3794** | 0.0498 | Cumulative unique users per `DeviceInfo` grows with dataset age |
| `D11` | `Vesta_D_Timedelta` | 0.2441 | **0.3310** | 0.0466 | Missingness drops `54.6%` (Train) -> `28.3%` (Test) |
| `M9` / `M8` / `M7` | `Vesta_M_Match` | 0.2995 | **0.3302** | 0.011–0.028 | Missingness shift aligned with `D11` block |
| `V4`–`V11` | `Vesta_V_Anonymized` | 0.211–0.214 | **0.2923** | 0.002–0.011 | Missingness shift in early `V*` block |
| `cust_txn_count_prior` | `Detexa_Causal_Mapped` | 0.2027 | **0.2635** | 0.0569 | Cumulative prior count grows monotonically over 6 months |

![Top 25 Feature PSI Drift](figures/model_v1/feature_drift_psi_top25.png)
