# IEEE-CIS Data Quality Report

**Dataset:** IEEE-CIS Fraud Detection (`train_transaction.csv` + `train_identity.csv`)
**Machine-Readable Metrics:** [data_quality_metrics.json](../../artifacts/ieee_cis_v1/data_quality_metrics.json)
**Feature Inventory (434 columns):** [feature_inventory.csv](../../artifacts/ieee_cis_v1/feature_inventory.csv)

---

## 1. Core Integrity Checks

| Check | `train_transaction.csv` | `train_identity.csv` | Combined Left-Join |
|---|---:|---:|---:|
| Row Count | 590,540 | 144,233 | 590,540 |
| Column Count | 394 | 41 | 434 |
| Duplicate `TransactionID` | 0 | 0 | 0 |
| Exact Duplicate Rows | 0 | 0 | — |
| Duplicate Rows (excl. `TransactionID`) | 3 | — | — |
| Duplicate Rows (excl. `TransactionID`, `TransactionDT`) | 1,486 | — | — |
| Missing `isFraud` / `TransactionDT` / `TransactionAmt` | 0 / 0 / 0 | N/A | 0 / 0 / 0 |
| Negative / Zero `TransactionAmt` | 0 / 0 | N/A | 0 / 0 |

- **Same-Second Timestamps:** `TransactionDT` is monotonically non-decreasing in the raw CSV (`86,400` to `15,811,131` seconds; span `15,724,731` seconds = `182.00` days), with **2.9111%** duplicate `TransactionDT` rate (`573,349` unique seconds across `590,540` rows).
- **Duplicate Feature Rows (excl. `TransactionID` & `TransactionDT`):** `1,486` repeated attribute vectors across distinct timestamps (typical for recurring subscription/repeat merchant purchases on the same card). No raw rows are dropped, and chronological causal ordering handles repeat card activity explicitly.

---

## 2. Missingness Profile

| Table | Total Columns | 0% Missing | >50% Missing | >80% Missing | >90% Missing | Overall Cell Missing Rate |
|---|---:|---:|---:|---:|---:|---:|
| `train_transaction.csv` | 394 | 20 | 174 | 55 | 2 | 41.07% |
| `train_identity.csv` (native) | 41 | 3 | 12 | 9 | 9 | 35.58% |
| Merged Left-Join | 434 | 20 | 214 | 74 | 12 | 45.07% |

### Highest-Missingness Columns (Merged Table)

- **>90% Missing (`12` columns):** `id_24` (99.20%), `id_25` (99.13%), `id_07` (99.13%), `id_08` (99.13%), `id_21` (99.13%), `id_26` (99.13%), `id_27` (99.12%), `id_23` (99.12%), `id_22` (99.12%), `dist2` (93.63%), `D7` (93.41%), `id_18` (92.36%).
- **Key Domain Fields:**
  - `card1`: 0.00% missing (`13,553` unique values); `card2`: 1.51% missing (`500` unique); `card4`/`card5`/`card6`: `<0.75%` missing.
  - `addr1` / `addr2`: 11.13% missing (`332` and `74` unique values; `addr2 = 87.0` accounts for **99.17%** of non-null billing country codes).
  - `P_emaildomain`: 15.99% missing (`59` unique domains).
  - `R_emaildomain`: **76.75%** missing (`60` unique domains).
  - `DeviceType`: **76.16%** missing (`desktop` 14.42%, `mobile` 9.42%); `DeviceInfo`: **79.91%** missing across all rows (`1,786` unique normalized strings).

> [!IMPORTANT]
> Missingness in IEEE-CIS is **structurally informative (MNAR)** rather than random noise: transactions **with** an identity match have a **7.85%** fraud rate (`11,318 / 144,233`), compared to **2.09%** (`9,345 / 446,307`) for transactions **without** identity telemetry (`3.75x` risk ratio). Tree-based models should retain native `NaN` routing or explicit `MISSING` categories rather than mean/median imputation.

---

## 3. Identity Join & Segment Quality Summary

| Identity Segment | Transactions | Share | Fraud Count | Fraud Rate |
|---|---:|---:|---:|---:|
| Identity Matched (`train_identity`) | 144,233 | 24.42% | 11,318 | 7.85% |
| No Identity Record | 446,307 | 75.58% | 9,345 | 2.09% |
| `DeviceType = desktop` | 85,165 | 14.42% | 5,554 | 6.52% |
| `DeviceType = mobile` | 55,645 | 9.42% | 5,657 | 10.17% |
| `DeviceType = MISSING` | 449,730 | 76.16% | 9,452 | 2.10% |

---

## 4. Data-Quality Recommendations for Phase 6

1. **Preserve Native Missingness:** Do not impute `0.0` or medians onto missing `id_*`, `D*`, `V*`, or `Device*` fields; use native GBDT missing branching and explicit `"MISSING"` categorical tokens.
2. **Memory Precision:** Downcasting non-key `float64` `V*`/`C*`/`D*` blocks to `float32` cuts memory footprint by ~50% while preserving exact `TransactionID` (`int64`), `TransactionDT` (`int64`), `TransactionAmt` (`float64`), and `isFraud` (`int64`).
3. **High-Cardinality Categoricals:** `card1` (`13,553` levels), `DeviceInfo` (`1,786` levels), and `id_30`/`id_31`/`id_33` require out-of-fold / causal frequency encoding or regularized categorical splits to avoid overfitting.
