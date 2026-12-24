# Independent Banking & Digital Payment Fraud Dataset Landscape

**Project:** Detexa Real-Time Fraud Detection Platform (Phase 4: Independent Data Readiness)
**Prerequisite Specification:** [independent_dataset_requirements.md](../../docs/paysim/independent_dataset_requirements.md)
**Comparison Matrix:** [dataset_comparison.csv](../../docs/independent_data/dataset_comparison.csv)

---

## 1. Executive Summary & Access Reality

PaySim v1, v2, and v3 established that without sub-hour timestamps, recurring sender histories, pre-authorization balances, and device/network telemetry, PaySim models cannot meet Detexa's production acceptance targets (`Precision >= 0.60`, `Recall >= 0.85`, `F1 >= 0.65`) and remain **synthetic-data research only**.

A systematic audit of public and local fraud datasets establishes two core findings:
1. **No public real-world Indian banking or UPI dataset exists:** Due to Reserve Bank of India (RBI) banking secrecy mandates, National Payments Corporation of India (NPCI) security rules, and India's Digital Personal Data Protection Act, 2023 (DPDP Act), granular real-world UPI/IMPS/NEFT transaction logs are non-public. Every publicly accessible "Indian UPI/banking fraud" CSV on Kaggle—as well as the repository's local [indian_banking_transactions.csv](../../backend/data/raw/indian_banking_transactions.csv)—is **synthetic** and unsuitable as independent validation evidence.
2. **Best Public Independent Candidate — IEEE-CIS Fraud Detection (Vesta Corporation):** Among legitimately accessible public datasets, **IEEE-CIS Fraud Detection** (`590,540` labeled real-world anonymized e-commerce card-not-present transactions spanning `~182` days with `20,663` frauds = `3.499%`) is the **only candidate classified as Suitable for Independent Model Evaluation** of Detexa's leakage-free chronological pipeline—subject to explicit domain-gap caveats (US/global CNP e-commerce rather than Indian UPI/banking, and partial feature coverage).

> [!IMPORTANT]
> **Hard Policy:** Unrelated datasets (e.g., PaySim + IEEE-CIS + European Credit Card + local synthetic Indian CSV) must **never** be merged or pooled simply to inflate row counts or simulate missing columns.

---

## 2. Candidate Dataset Profiles

### 2.1 IEEE-CIS Fraud Detection (Vesta Corporation) — **Suitable for Independent Model Evaluation**
- **Source URL:** https://www.kaggle.com/competitions/ieee-cis-fraud-detection
- **Origin:** **Real-world, heavily anonymized** e-commerce card-not-present (CNP) payment transactions collected by Vesta Corporation.
- **Country & Payment System:** United States / Global e-commerce CNP cards and digital payments (`ProductCD` codes `W`, `H`, `C`, `S`, `R`).
- **Scale & Prevalence:** `590,540` labeled training rows (`20,663` frauds, `569,877` legitimate; **`3.499%`** fraud prevalence) + `506,691` unlabeled test rows (not usable for local supervised evaluation without Kaggle submission).
- **Available Features (`434` columns total):**
  - `train_transaction.csv` (`394` columns): `TransactionID`, `isFraud`, `TransactionDT`, `TransactionAmt`, `ProductCD`, `card1–card6`, `addr1–addr2`, `dist1–dist2`, `P_emaildomain`, `R_emaildomain`, `C1–C14` (entity counts), `D1–D15` (time deltas in days), `M1–M9` (match indicators), `V1–V339` (Vesta engineered features).
  - `train_identity.csv` (`41` columns, covers `144,233` = `24.42%` of training rows): `id_01–id_38`, `DeviceType`, `DeviceInfo`.
- **Label Definition & Reliability:** Real production chargeback / confirmed fraud labels. Known caveat: Vesta propagated fraud flags across linked card/account sequences within a multi-week chargeback window (`D1` / `card1` / `addr1`), so entity-group awareness across train/test boundaries is mandatory to avoid optimistic leakage.
- **Timestamp Granularity & Chronological Evaluation:** `TransactionDT` is elapsed **seconds** from an undisclosed reference epoch spanning `~182 days` (`~6 months`), enabling true chronological train/validation/test evaluation and multi-month drift analysis.
- **Identifiers:** No raw PII or receiver bank IDs; provides masked card metadata (`card1–card6`), billing region (`addr1`), email domains (`P_emaildomain`, `R_emaildomain`), and partial device/browser strings (`DeviceInfo`, `id_30`, `id_31`).
- **License & Access:** Kaggle competition rules / Vesta non-commercial research use only; requires authenticated Kaggle account agreement. Not downloaded automatically into the repository.

### 2.2 European Credit Card Fraud Detection (ULB / Worldline) — **Unsuitable**
- **Source URL:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Origin:** **Real-world, PCA-anonymized** European credit card transactions (September 2013, ULB MLG & Worldline).
- **Scale & Prevalence:** `284,807` transactions (`492` frauds, `284,315` legitimate; **`0.1727%`** prevalence).
- **Features:** `Time` (elapsed seconds over **48 hours**), `Amount`, PCA components `V1–V28`, `Class`.
- **Why Unsuitable:** Covers only `2` days (cannot test seasonal/monthly drift), contains zero entity/card/device/merchant/channel identifiers (`90%+` of Detexa's 58-feature schema cannot be mapped), and `V1–V28` reflect a global PCA transformation fitted across the full 48-hour window (potential temporal leakage).

### 2.3 DGraphFin (FinVolution Group) — **Suitable Only for Research**
- **Source URL:** https://github.com/DGraphXinye/DGraphFin (paper: NeurIPS 2022)
- **Origin:** **Real-world, anonymized** Chinese consumer fintech borrower social-network graph from FinVolution Group.
- **Scale & Prevalence:** `3,700,550` nodes (`1,225,601` labeled target borrowers: `15,509` fraud = `1.265%`, `1,210,092` normal; plus `~2.47M` background nodes) and `4,300,999` directed emergency-contact edges across `11` edge types.
- **Features & Timestamps:** `17` anonymized node attributes + desensitized edge timestamps (`821` normalized time units).
- **Why Research-Only:** Models borrower credit/fraud classification on an emergency-contact graph rather than transaction-level payment authorization streams; lacks transaction amounts, payment rails, and real-time velocity windows.

### 2.4 Bank Account Fraud (BAF) Suite (Feedzai, NeurIPS 2022) — **Suitable Only for Research**
- **Source URL:** https://github.com/feedzai/bank-account-fraud
- **Origin:** **Synthetic** (`CTGAN` + differential privacy) generated from a real anonymized bank account-opening dataset (`CC BY-NC-ND 4.0`).
- **Scale & Prevalence:** `1,000,000` rows per variant (`6` bias/drift variants), `~1.10%` prevalence, `30` features, `month` `0..7`.
- **Why Research-Only:** Synthetic CTGAN output and **account-opening application fraud**, not payment/transfer authorization; coarse monthly timestamps (`0..7`).

### 2.5 IBM Transactions for Anti-Money Laundering (IBM AML) — **Suitable Only for Research**
- **Source URL:** https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- **Origin:** **Synthetic** multi-agent virtual-world simulator (`CDLA-Sharing-1.0`).
- **Scale & Prevalence:** Millions of simulated bank transfers (e.g., `HI-Small`: `~5.08M` transactions, `5,177` laundering = `0.102%`) across Wire, ACH, Cheque, Card, Cash, and Bitcoin.
- **Why Research-Only:** Useful for graph/AML prototyping, but purely synthetic agent simulation—cannot provide real-world generalization evidence.

### 2.6 Local Indian Banking CSV (`backend/data/raw/indian_banking_transactions.csv`) — **Unsuitable**
- **Origin:** **Synthetic / simulated** local CSV (`550,000` rows, `20` columns, `4,873` frauds = `0.886%`, `2019-01-01` to `2024-01-01`).
- **Empirical Audit:** In-repo evaluation ([evaluation_results.json](../../backend/app/ml/saved/evaluation_results.json)) shows Detexa's XGBoost pipeline achieves only `ROC-AUC = 0.5266`, `PR-AUC = 0.0138`, and `F1 = 0.0601` on chronological splits—fraud rates are nearly uniform across channels (`0.81%–0.90%`), transaction statuses (`0.88%–0.95%`), and KYC states (`0.84%–0.89%`).
- **Why Unsuitable:** Synthetic with weak/non-realistic behavioural structure; must not be cited as real Indian banking validation.

### 2.7 Public Kaggle Synthetic UPI / Sparkov / BankSim Datasets — **Unsuitable**
- **Public Kaggle Indian UPI Datasets:** Synthetic community mocks without real banking provenance.
- **Sparkov Credit Card (`kartik2112/fraud-detection`):** Synthetic Python generator (`1.85M` rows, `0.52%` fraud).
- **BankSim (`ealaxi/banksim1`):** Synthetic agent-based simulator (`594,643` rows, `1.21%` fraud) from the **same simulator lineage as PaySim** (Lopez-Rojas et al.)—neither real-world nor independent of PaySim.

---

## 3. Qualification Scoring Rubric (1–5 Scale)

Weighted score (`0.20` Independence + `0.20` Label Quality + `0.15` Feature Availability + `0.15` Temporal Coverage + `0.10` Banking/Payment Relevance + `0.10` Detexa Use-Case Fit + `0.05` Prevalence + `0.05` Licensing/Privacy):
- **IEEE-CIS Fraud Detection:** **`4.15 / 5.00`** — **Suitable for Independent Model Evaluation** (highest-scoring accessible real payment dataset).
- **DGraphFin:** **`3.25 / 5.00`** — **Suitable Only for Research** (graph-ring research only).
- **IBM AML:** **`3.15 / 5.00`** — **Suitable Only for Research** (synthetic AML graph prototyping).
- **Feedzai BAF:** **`3.05 / 5.00`** — **Suitable Only for Research** (synthetic CTGAN drift/fairness research).
- **European Credit Card (ULB):** **`3.00 / 5.00`** — **Unsuitable** (`48h` span + global PCA + zero entity IDs).
- **Sparkov / Local Indian CSV / BankSim / Kaggle Synthetic UPI:** **`2.25–2.85 / 5.00`** — **Unsuitable** (synthetic / non-independent).
