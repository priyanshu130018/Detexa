# IEEE-CIS Controlled Feature Experiments & Explainability

**Experiment Comparison CSV:** [ieee_cis_feature_comparison.csv](../../docs/independent_data/ieee_cis_feature_comparison.csv)
**SHAP & PSI Summary:** [shap_and_psi_summary.csv](../../artifacts/ieee_cis_v1/models/shap_and_psi_summary.csv)

---

## 1. Controlled Feature Ablation (Experiments A–E, Fixed `XGBoost depth=6, spw=1.0`)

| Experiment | Features | Best Iter | Val-Early ROC-AUC | Val-Early PR-AUC | Val-Late ROC-AUC | Val-Late PR-AUC | Val-Late Best-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Exp A: Transaction Baseline** | 20 | 793 | 0.8381 | 0.2804 | 0.8210 | 0.2027 | 0.2902 |
| **Exp B: Transaction + Identity** | 65 | 797 | 0.8725 | 0.4590 | 0.8464 | 0.3565 | 0.4022 |
| **Exp C: Detexa-Mapped Causal** | 34 | 231 | 0.8031 | 0.2174 | 0.7769 | 0.1540 | 0.2233 |
| **Exp D / E1: Full Eligible (Raw `D*`)** | 468 | 792 | 0.9315 | **0.6669** | **0.9098** | 0.5121 | 0.5090 |
| **Exp E2: Full Eligible (Anchor `D*`)** | 468 | 799 | **0.9332** | 0.6651 | 0.9094 | **0.5246** | **0.5172** |
| **Exp E3: Full Eligible (Exclude `D*`)** | 453 | 799 | 0.9258 | 0.6556 | 0.8988 | 0.5056 | 0.5088 |

### What Contributed Real Predictive Value?
1. **Email, Device & Identity Telemetry (`Exp A -> Exp B`, +45 features):** Adding `P_emaildomain`, `R_emaildomain`, `DeviceType`, `DeviceInfo`, and `id_01`–`id_38` increased `Val-Early` PR-AUC by **+0.1786** (`0.2804 -> 0.4590`) and `Val-Late` PR-AUC by **+0.1538** (`0.2027 -> 0.3565`), even though identity telemetry only covers `24.42%` of transactions.
2. **Vesta Engineered `V*` / `C*` / `D*` / `M*` Blocks (`Exp B -> Exp D/E1`):** Adding Vesta's historical count (`C1`–`C14`), timedelta (`D1`–`D15`), match (`M1`–`M9`), and anonymized (`V1`–`V339`) features raised `Val-Early` PR-AUC from `0.4590` to `0.6669` (`+0.2079`) and `Val-Late` PR-AUC from `0.3565` to `0.5121` (`+0.1556`).
3. **Detexa-Mapped Causal Subset Alone (`Exp C`, 34 features):** Strictly causal card-address-email proxy velocities + `TransactionAmt` + `ProductCD` + `DeviceType` achieved `Val-Early` ROC-AUC `0.8031` / PR-AUC `0.2174` (`Val-Late` ROC-AUC `0.7769` / PR-AUC `0.1540`). This confirms that without Detexa's unavailable banking/balance/IP/auth features, the 34 mapped slots cannot match Vesta's proprietary `V*`/`C*`/`D*` features.

![Controlled Feature Experiments](figures/model_v1/experiment_comparison_auc_pr.png)

---

## 2. Global SHAP Attribution Analysis (`5,000`-Row Test Sample)

Using XGBoost native C++ TreeSHAP (`pred_contribs=True`) on the selected `xgb_tuned_spw3_depth8` model:

### Attribution Concentration by Feature Origin

| Feature Origin Group | Share of Total `|SHAP|` | Detexa Implementability |
|---|---:|---|
| `Vesta_V_Anonymized` (`V1`–`V339`) | **27.25%** | Not implementable directly (undisclosed proprietary definitions) |
| `Tier1_Transaction_Card_Addr` (`TransactionAmt`, `card*`, `addr*`, `dist1`) | **18.66%** | Implementable / mapped via card/account/address context |
| `Vesta_C_Count` (`C1`–`C14`) | **18.19%** | Conceptually reproducible via Redis entity/card/device counters |
| `Vesta_D_Timedelta` (`D1`–`D15`) | **11.10%** | Conceptually reproducible via `time_since_first/last` entity state |
| `Detexa_Causal_Mapped` (`log_amt`, `amt_cents`, `hour_*`, `cust_*`, `graph_shared_device_users`) | **11.07%** | Directly implementable in Detexa's Redis feature store |
| `Vesta_M_Match` (`M1`–`M9`) | **5.79%** | Partially reproducible (address/card/name match flags) |
| `Identity_id` (`id_01`–`id_38`) | **4.33%** | Undisclosed semantics, `75.6%` missing outside e-commerce |
| `Email_Domain` (`P_emaildomain`, `R_emaildomain`) | **2.84%** | Implementable for e-commerce / checkout flows |
| `Identity_Device` (`DeviceType`, `DeviceInfo`) | **0.77%** | Implementable via device fingerprinting |

**Total Dependence on Undocumented Vesta Features (`V*` + `C*` + `D*` + `M*` + `id_*`):** **66.66%** of total global `|SHAP|` magnitude.

### Top 15 Global SHAP Features (with Fraud vs Legit Test Medians)

| Rank | Feature | Origin | Mean `|SHAP|` | Test Fraud Median | Test Legit Median | Train->Test PSI |
|---:|---|---|---:|---:|---:|---:|
| 1 | `C13` | `Vesta_C_Count` | 0.3317 | 1.0 | 4.0 | 0.0248 |
| 2 | `C1` | `Vesta_C_Count` | 0.1814 | 3.0 | 1.0 | 0.0127 |
| 3 | `card6` | `Tier1_Transaction_Card_Addr` | 0.1773 | 2.0 (`debit/credit` code) | 2.0 | 0.0136 |
| 4 | `TransactionAmt` | `Tier1_Transaction_Card_Addr` | 0.1576 | $63.95 | $68.53 | 0.0048 |
| 5 | `card1_freq` | `Tier1_Transaction_Card_Addr` | 0.1570 | 0.00156 | 0.00149 | 0.0038 |
| 6 | `C5` | `Vesta_C_Count` | 0.1550 | 0.0 | 0.0 | 0.0023 |
| 7 | `C14` | `Vesta_C_Count` | 0.1400 | 1.0 | 1.0 | 0.0070 |
| 8 | `card1` | `Tier1_Transaction_Card_Addr` | 0.1279 | 9633.0 | 10004.0 | 0.0040 |
| 9 | `D1` | `Vesta_D_Timedelta` | 0.1155 | **0.0** | **15.0** | 0.0226 |
| 10 | `V70` | `Vesta_V_Anonymized` | 0.1130 | 0.0 | 0.0 | 0.0395 |
| 11 | `C2` | `Vesta_C_Count` | 0.1083 | 3.0 | 1.0 | 0.0164 |
| 12 | `card2_freq` | `Tier1_Transaction_Card_Addr` | 0.1080 | 0.01151 | 0.01587 | 0.0048 |
| 13 | `card2` | `Tier1_Transaction_Card_Addr` | 0.1046 | 375.0 | 361.0 | 0.0102 |
| 14 | `C11` | `Vesta_C_Count` | 0.1033 | 2.0 | 1.0 | 0.0131 |
| 15 | `V258` | `Vesta_V_Anonymized` | 0.1019 | **2.0** | **1.0** | 0.0291 |

![Top 30 Global SHAP Feature Importances](figures/model_v1/shap_top30_importance.png)
