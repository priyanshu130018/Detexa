# PaySim Data Quality, EDA & Leakage Audit Report

**Project:** Detexa Real-Time Fraud Detection Platform (Isolated ML Research Experiment)
**Dataset File:** [PS_20174392719_1491204439457_log.csv](../../backend/data/raw/PS_20174392719_1491204439457_log.csv)
**SHA-256:** `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`
**File Size:** 493,534,783 bytes (~470.67 MiB)

---

## 1. Dataset Overview & Baseline Notebook Discrepancy Audit

The PaySim CSV in `backend/data/raw/PS_20174392719_1491204439457_log.csv` contains **6,362,620 rows and all 11 standard PaySim columns**.

### Reconciliation with Existing Notebook (`backend/notebook/paysim_fraud_training.ipynb`)
- **Columns Loaded in Baseline:** Cell 1 of [paysim_fraud_training.ipynb](../../backend/notebook/paysim_fraud_training.ipynb) explicitly loads only 4 raw columns (`usecols=["step", "type", "amount", "isFraud"]`), intentionally omitting `nameOrig`, `nameDest`, the 4 balance fields, and `isFlaggedFraud`.
- **Why `df.shape` Printed `(6362620, 9)` in Cell 2:** Cell 2 had `execution_count: 13`, meaning it was re-run *after* Cell 4 (`execution_count: 4`) mutated `df` in-place by adding 5 derived columns (`day`, `hour`, `hour_sin`, `hour_cos`, `amount_log`), changing `(6362620, 4)` to `(6362620, 9)`.
- **Threshold Diagnostics Reconciliation:** Cell 8 (`execution_count: 8`) and Cell 12 (`execution_count: 12`) used the exact same validation probability array (`val_prob`) from the 11-feature XGBoost baseline (`best_iteration=71`). Our clean end-to-end reproduction confirms every baseline metric identically (`Test ROC-AUC = 0.9351`, `Test AP = 0.4285`, `Test Precision = 0.6112`, `Test Recall = 0.3315`, `Test F1 = 0.4298`, `Validation precision@75%-recall = 0.0642`, `Validation precision@85%-recall = 0.0449`). Note that Cell 13 (`Save the trained model` to `artifacts/paysim_v1`) had `execution_count: null` and had not been executed.

---

## 2. Schema & Data Validation Results

| Column | Observed Dtype | Missing Values | Role in Experiment |
|---|---|---:|---|
| `step` | `int16` | 0 | Simulation hour (`1..743`); used for splitting & time-of-day (`hour`) |
| `type` | `category` | 0 | Authorization-time transaction category (5 types) |
| `amount` | `float64` | 0 | Authorization-time transaction amount |
| `nameOrig` | `string` | 0 | Used ONLY to compute causal prior-step origin features (not raw ID) |
| `oldbalanceOrg` | `float64` | 0 | **EXCLUDED** (post-authorization / simulator leakage) |
| `newbalanceOrig` | `float64` | 0 | **EXCLUDED** (post-authorization / simulator leakage) |
| `nameDest` | `string` | 0 | Used ONLY for `M`/`C` prefix & causal prior-step dest features |
| `oldbalanceDest` | `float64` | 0 | **EXCLUDED** (post-authorization / simulator leakage) |
| `newbalanceDest` | `float64` | 0 | **EXCLUDED** (post-authorization / simulator leakage) |
| `isFraud` | `int8` | 0 | Binary prediction target (`0` = legit, `1` = fraud) |
| `isFlaggedFraud` | `int8` | 0 | **EXCLUDED** (legacy rule flag) |

### Integrity, Duplicate & Validity Checks
- **Missing Values:** **0** missing values across all 11 columns (`69,988,820` non-null cells).
- **Exact Row Duplicates:** **0** duplicate rows.
- **Duplicate Transaction Identity `(step, type, amount, nameOrig, nameDest)`:** **0** duplicates.
- **Duplicate `(step, type, amount)` Collisions:** **7,604** duplicate occurrences (`12,520` rows involved, containing `172` frauds at a `1.374%` fraud rate vs `0.129%` overall).
- **Negative Amounts:** **0** rows (`min_amount = 0.0`, `max_amount = 92,445,516.64`).
- **Zero Amounts (`amount == 0.0`):** **16** rows across the entire dataset (`steps 212..741`), and **all 16 (100.0%) are `CASH_OUT` fraud (`isFraud == 1`)**.

---

## 3. Target Label & Transaction Category Distribution

- **Legitimate (`isFraud = 0`):** **6,354,407** (`99.870918%`)
- **Fraudulent (`isFraud = 1`):** **8,213** (`0.129082%`, imbalance ratio `~773.7 : 1`)
- **Rule Flag (`isFlaggedFraud = 1`):** **16** transactions total (all 16 are `TRANSFER` and true frauds: `100%` precision, `0.195%` recall).

| Transaction Type | Total Rows | Share of Tx | Fraud Count | Fraud Rate | Share of All Fraud | Mean Amount | Median Amount | Max Amount |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CASH_OUT` | 2,237,500 | 35.17% | 4,116 | 0.1840% | 50.12% | 176,273.96 | 147,072.19 | 10,000,000.00 |
| `PAYMENT` | 2,151,495 | 33.81% | 0 | 0.0000% | 0.00% | 13,057.60 | 9,482.19 | 238,637.98 |
| `CASH_IN` | 1,399,284 | 21.99% | 0 | 0.0000% | 0.00% | 168,920.24 | 143,427.71 | 1,915,267.90 |
| `TRANSFER` | 532,909 | 8.38% | 4,097 | 0.7688% | 49.88% | 910,647.01 | 486,308.39 | 92,445,516.64 |
| `DEBIT` | 41,432 | 0.65% | 0 | 0.0000% | 0.00% | 5,483.67 | 3,048.99 | 569,077.51 |

**Key Observations:**
1. **100% of fraud occurs in `CASH_OUT` (50.12%) and `TRANSFER` (49.88%)**; `PAYMENT`, `CASH_IN`, and `DEBIT` have **0 fraud cases**. Within `TRANSFER` + `CASH_OUT` combined (`2,770,409` rows), the conditional fraud rate is `0.2965%`.
2. **Paired Fraud Mechanism:** Grouping the 8,213 fraud cases by `(step, amount)` yields `4,080` groups, of which **`4,023` (`98.60%`) contain both a `TRANSFER` and a `CASH_OUT` for the exact same amount in the same hour**, reflecting PaySim's simulated account-takeover followed by immediate cash-out.

![Fraud Class Distribution](../../docs/paysim/figures/01_fraud_distribution.png)

![Transaction Type Volume and Fraud Rate](../../docs/paysim/figures/02_transaction_type_and_fraud_rate.png)

---

## 4. Transaction Amount Distributions

| Subset | Count | Mean | Std Dev | Skewness | P25 | Median (P50) | P75 | P95 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 6,362,620 | 179,861.90 | 603,858.23 | 30.99 | 13,389.57 | 74,871.94 | 208,721.48 | 518,634.20 | 1,615,979.47 | 92,445,516.64 |
| Legitimate | 6,354,407 | 178,197.04 | 596,236.98 | 31.90 | 13,368.40 | 74,684.72 | 208,364.76 | 515,610.42 | 1,586,064.17 | 92,445,516.64 |
| Fraud | 8,213 | 1,467,967.30 | 2,404,252.95 | 2.39 | 127,091.33 | 441,423.44 | 1,517,771.48 | 8,006,429.04 | 10,000,000.00 | 10,000,000.00 |

- Fraudulent transactions have a **~5.9x higher median amount** (`441,423.44` vs `74,684.72`) and **~8.2x higher mean amount** (`1,467,967.30` vs `178,197.04`) than legitimate transactions.
- **Simulator Cap Artifact:** Fraud amounts never exceed **`10,000,000.00`**, and **287 fraud transactions (`3.49%` of all frauds)** sit exactly at `10,000,000.00`. Meanwhile, legitimate `TRANSFER` transactions reach up to `92,445,516.64`.

![Transaction Amount Distributions](../../docs/paysim/figures/03_amount_distributions.png)

---

## 5. Account Activity & Behavioural Structure

- **Origin Accounts (`nameOrig`):**
  - **6,353,307** unique origin accounts across `6,362,620` transactions (**`99.85%` unique**; 100% start with prefix `C` for Customer).
  - **`6,344,009` accounts (`99.854%`) appear only ONCE**; `9,283` appear twice; `15` appear 3 times (maximum = 3).
  - Among the 8,213 fraud transactions, all 8,213 have distinct `nameOrig` values, and only **28** appear more than once across the full dataset. Consequently, origin account history is absent (`orig_prev_tx_count == 0`) for **99.85%** of transactions.
- **Destination Accounts (`nameDest`):**
  - **2,722,362** unique destination accounts (`42.79%` of row count).
  - Prefix breakdown: **`C` (Customer)** = `4,211,125` rows (`8,213` frauds, 100% of fraud); **`M` (Merchant)** = `2,151,495` rows (exact match with `PAYMENT` count, **`0` frauds**).
  - **`459,658` destination accounts (`16.88%`) receive >1 transaction** (up to max **113** transactions).
  - **Cross-role overlap:** Only **1,769** accounts appear as both `nameOrig` and `nameDest`.
  - **Strong Invariant Signal on Risky Types (`TRANSFER` / `CASH_OUT`):** Using strictly prior completed steps (`< current_step`), **`84.89%` of legitimate `TRANSFER`/`CASH_OUT` transactions** target a destination account with prior incoming history (mean `7.63` prior transactions), compared to only **`36.73%` of fraudulent transactions** (mean `2.69` prior transactions). This ratio holds virtually unchanged across Train (`84.90%` vs `36.74%`), Validation (`85.01%` vs `36.95%`), and Test (`83.53%` vs `36.50%`).

![Account Activity Distributions](../../docs/paysim/figures/06_account_activity.png)

---

## 6. Temporal Distribution & Drift Investigation

- **Simulation Range:** `step 1` through `step 743` (743 consecutive hourly steps, **0 missing steps**, spanning ~31 simulation days).
- **Diurnal Cycle Artifact:** Fraud generation is nearly uniform across all 24 hours (**274 to 375 frauds per hour of day**), whereas legitimate volume drops sharply overnight (e.g., hours `2–4` have only `1,241–2,007` total transactions/hour vs `416k–648k`/hour during `9–19`). As a result, hours `2–4` have fraud rates of **`16.24%–22.30%`** vs **`0.05%–0.09%`** during daytime hours.
- **Severe Macro Volume Collapse & Chronological Drift:**

| Split | Step Range | Steps | Rows | Fraud | Fraud Rate | Mean Tx / Step | Mean Fraud / Step | `TRANSFER`/`CASH_OUT` Fraud Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Training** | `1 .. 520` | 520 | 6,082,007 | 5,781 | **0.0951%** | 11,696.2 | **11.12** | 0.2178% |
| **Validation** | `521 .. 631` | 111 | 191,147 | 1,180 | **0.6173%** | 1,722.0 | **10.63** | 1.4993% |
| **Testing** | `632 .. 743` | 112 | 89,466 | 1,252 | **1.3994%** | 798.8 | **11.18** | 3.2966% |

**Root Cause of the 14.7x Fraud-Rate Shift:**
1. **Constant Fraud Injection Rate:** The simulator injects **~10.6–11.2 frauds per step** consistently across Training, Validation, and Testing.
2. **Legitimate Volume Collapse:** Starting on Day 17 (`step 409`, inside late Training) and continuing through Validation and Testing, legitimate transaction volume drops by **10x–40x** (and drops to **0** on Day 30 `steps 721–743`, where all `272` transactions are 100% fraud!). Similar volume collapses also occurred briefly on Days `2–4` (Day 2 has `1,070` transactions and `310` frauds = `28.97%` fraud rate).
3. **Implications for Modeling:** This is a textbook **prior / covariate shift**. Models using raw `step` or macro platform step-volume features (`prev_step_tx_count`) overfit the high-volume vs low-volume split boundary rather than transaction-level fraud behaviour.

![Hourly Volume and Fraud Rate Over Time](../../docs/paysim/figures/04_temporal_volume_and_fraud_rate.png)

![Volume and Fraud Rate by Hour and Day](../../docs/paysim/figures/05_fraud_by_hour_and_day.png)

![Transaction Type Composition Across Days](../../docs/paysim/figures/08_temporal_type_composition.png)

---

## 7. Data Leakage Investigation

Empirical audit on `TRANSFER` and `CASH_OUT` rows (`8,213` frauds, `2,762,196` legits) confirms severe post-authorization leakage in the excluded fields:
- **Origin Balance Drain (`oldbalanceOrg - newbalanceOrig == amount`):** Holds for **`8,168 / 8,213` (`99.45%`)** of frauds vs only **`273,590 / 2,762,196` (`9.90%`)** of legitimate `TRANSFER`/`CASH_OUT` transactions (`8,012 / 8,213` = `97.55%` drain `newbalanceOrig` to exact `0.0`).
- **Destination Balance Unchanged (`oldbalanceDest == 0 & newbalanceDest == 0` with `amount > 0`):** Holds for **`4,070 / 8,213` (`49.56%`)** of frauds (cancelled simulator transfers) vs only **`1,706 / 2,762,196` (`0.062%`)** of legitimate transactions.
- **Temporal Intra-Step Rule:** Because `step` is an integer hour with no sub-hour timestamps, using same-step transactions as historical context would leak future/concurrent events (such as paired `TRANSFER` + `CASH_OUT` within the same hour). All engineered behavioural features strictly aggregate completed steps `< current_step`, verified to `0.0` numerical difference between train-only and full-dataset causal passes.

![Valid Numeric Correlation Heatmap](../../docs/paysim/figures/07_valid_numeric_correlation_heatmap.png)

---

## 8. Data Limitations

1. **Synthetic Simulator Artifacts:** PaySim is generated by an agent-based simulator with fixed caps (`10,000,000.00`), uniform hourly fraud injection, and synthetic legitimate volume collapse after Day 16 and Day 30.
2. **Ephemeral Origin Identifiers:** `99.85%` of `nameOrig` accounts appear only once, severely limiting origin-side behavioural profiling compared to real banking/UPI customer histories.
3. **Coarse Hourly Timestamps:** Without sub-hour timestamps or ordering within `step`, intra-hour velocity and same-hour `TRANSFER`→`CASH_OUT` mule chaining cannot be safely computed at authorization time.
4. **Domain Non-Transferability:** Findings on PaySim do not establish fraud detection performance on Indian UPI, card networks, or real-world banking streams.
