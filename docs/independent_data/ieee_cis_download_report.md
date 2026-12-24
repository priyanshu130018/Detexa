# IEEE-CIS Dataset Acquisition & Verification Report

**Phase:** Detexa Phase 5 — IEEE-CIS Dataset Inspection & Preparation
**Source Directory:** [backend/data/raw/](../../backend/data/raw/)
**Verification Script:** [ieee_cis_data_inspection.py](../../research/independent_data/ieee_cis_data_inspection.py)
**Machine-Readable Metadata:** [dataset_metadata.json](../../artifacts/ieee_cis_v1/dataset_metadata.json)

---

## 1. Acquisition Summary

The project owner manually downloaded the official Kaggle **IEEE-CIS Fraud Detection (Vesta Corporation)** competition dataset into [backend/data/raw/](../../backend/data/raw/).
All original raw CSV files remain unmodified in place (read-only access, zero duplication of ~710 MiB training files).

### Required Supervised Training Files (Verified Present)

| File | Relative Path | Size (Bytes) | Size (MiB) | Rows | Columns | SHA-256 |
|---|---|---:|---:|---:|---:|---|
| `train_transaction.csv` | [train_transaction.csv](../../backend/data/raw/train_transaction.csv) | 683,351,067 | 651.694 | 590,540 | 394 | `3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642` |
| `train_identity.csv` | [train_identity.csv](../../backend/data/raw/train_identity.csv) | 26,529,680 | 25.301 | 144,233 | 41 | `b63c725d8377be90a995268d97f347c17d456b95db45807adcf9f59cd603c37c` |

### Additional Competition Files Present (Strictly Excluded from Supervised Training)

| File | Relative Path | Size (Bytes) | Size (MiB) | SHA-256 | Handling Policy |
|---|---|---:|---:|---|---|
| `test_transaction.csv` | [test_transaction.csv](../../backend/data/raw/test_transaction.csv) | 613,194,934 | 584.788 | `2a8e51f1d335a86025d2b7f45beb9b78d0ab1edd726ef531d8b71a8a0065c011` | Excluded — no `isFraud` labels |
| `test_identity.csv` | [test_identity.csv](../../backend/data/raw/test_identity.csv) | 25,797,161 | 24.602 | `3e5978cb13ca5e72f52babc4349ae0125e14b87ca8bfabe952ab67bb4ff1e10b` | Excluded — no `isFraud` labels |
| `sample_submission.csv` | [sample_submission.csv](../../backend/data/raw/sample_submission.csv) | 6,080,314 | 5.799 | `50d7e0d6fcfc6e498efc297001f252101512ccdcb34aefbde6db98f8242a3626` | Excluded — Kaggle submission template only |

---

## 2. Structural & Join Verification

- **CSV Readability:** Both `train_transaction.csv` and `train_identity.csv` parsed cleanly with no malformed rows.
- **Target Verification:** `isFraud` exists in `train_transaction.csv` with `0` missing values and strictly binary values `{0, 1}`.
  - Total labeled transactions: **590,540**
  - Fraud cases (`isFraud == 1`): **20,663** (**3.4990%**)
  - Legitimate cases (`isFraud == 0`): **569,877** (**96.5010%**)
- **Primary Key Verification (`TransactionID`):**
  - `train_transaction.csv`: 590,540 unique IDs (`2,987,000` to `3,577,539`), `0` duplicates.
  - `train_identity.csv`: 144,233 unique IDs, `0` duplicates.
- **Left Join Validation (`train_transaction` LEFT JOIN `train_identity` on `TransactionID`):**
  - Enforced `validate="one_to_one"`.
  - Combined shape: **590,540 rows × 434 columns** (`394 + 41 - 1` shared `TransactionID`).
  - Row count preserved (`590,540 == 590,540`), zero unexpected row multiplication.
  - Matched transactions with identity record: **144,233** (**24.4239%**).
  - Unmatched transactions without identity record: **446,307** (**75.5761%**).
  - Unmatched identity records (identity rows missing from transaction table): **0**.

---

## 3. Project Isolation Check

- `backend/app/`, [schema.py](../../backend/app/features/schema.py), existing production models, and PaySim v1/v2/v3 artifacts remain untouched.
- All Phase 5 inspection scripts, metrics, reports, plots, and tests reside strictly under `research/independent_data/`, `artifacts/ieee_cis_v1/`, `docs/independent_data/`, and `tests/independent_data/`.
