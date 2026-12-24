# IEEE-CIS Exploratory Data Analysis

**Figures Directory:** [docs/independent_data/figures/ieee_cis/](../../docs/independent_data/figures/ieee_cis/)
**Source Metrics:** [data_quality_metrics.json](../../artifacts/ieee_cis_v1/data_quality_metrics.json)

---

## 1. Class Imbalance (`isFraud`)

- **Total Labeled Transactions:** `590,540`
- **Legitimate (`0`):** `569,877` (`96.5010%`)
- **Fraud (`1`):** `20,663` (`3.4990%`)
- **Imbalance Ratio:** `27.58 : 1` (legit : fraud)

![Fraud Class Distribution](figures/ieee_cis/fraud_class_distribution.png)

---

## 2. Transaction Amount Distribution & Amount Bands

- **Overall `TransactionAmt` (USD):** Min `$0.251`, Median `$68.77`, Mean `$135.03`, p95 `$445.00`, p99 `$1,104.00`, Max `$31,937.39`.
- **Fraud vs Legitimate:** Fraud transactions skew slightly higher at the median and upper tail (Fraud median `$75.00`, mean `$149.24`, p95 `$500.00` vs Legitimate median `$68.50`, mean `$134.51`, p95 `$435.00`), while **micro-transactions `<= $10` carry the highest fraud rate (`7.77%`)** (classic card-testing behavior).

| Amount Band | Count | Share | Fraud Count | Fraud Rate |
|---|---:|---:|---:|---:|
| `<= $10` | 7,829 | 1.33% | 608 | **7.77%** |
| `($10, $50]` | 196,695 | 33.31% | 7,225 | 3.67% |
| `($50, $100]` | 164,095 | 27.79% | 4,788 | 2.92% |
| `($100, $250]` | 158,907 | 26.91% | 4,880 | 3.07% |
| `($250, $500]` | 40,135 | 6.80% | 2,154 | **5.37%** |
| `($500, $1,000]` | 15,612 | 2.64% | 829 | **5.31%** |
| `> $1,000` | 7,267 | 1.23% | 179 | 2.46% |

![Transaction Amount Distribution](figures/ieee_cis/transaction_amount_distribution.png)

![Fraud by Amount Band](figures/ieee_cis/fraud_by_amount_band.png)

---

## 3. Temporal Dynamics (`TransactionDT`)

- **Observed Horizon:** `182` days (`86,400` s to `15,811,131` s).
- **Daily Transaction Volume:** `2,048` to `6,852` tx/day (median `3,049.5` tx/day).
- **Daily Fraud Rate:** Ranges from `1.10%` to `6.99%` (median `3.56%`), showing clear temporal spikes and seasonal volume surges (notably around the holiday peak in the first third of the series).

![Fraud Prevalence Over Time](figures/ieee_cis/fraud_prevalence_over_time.png)

---

## 4. Fraud Rate by `ProductCD`

| `ProductCD` | Count | Share | Fraud Count | Fraud Rate |
|---|---:|---:|---:|---:|
| `W` | 439,670 | 74.45% | 8,969 | 2.04% |
| `C` | 68,519 | 11.60% | 8,008 | **11.69%** |
| `R` | 37,699 | 6.38% | 1,426 | 3.78% |
| `H` | 33,024 | 5.59% | 1,574 | 4.77% |
| `S` | 11,628 | 1.97% | 686 | 5.90% |

`ProductCD = C` accounts for only **11.60%** of volume yet generates **38.76%** of all fraud cases (`8,008 / 20,663`).

![Fraud Rate by ProductCD](figures/ieee_cis/fraud_rate_by_product_cd.png)

---

## 5. Card Network, Card Type & Email Findings

- **Card Type (`card6`):** `credit` cards (`148,986` tx) have a **6.68%** fraud rate vs `2.43%` for `debit` cards (`439,938` tx).
- **Card Network (`card4`):** `visa` (`384,767` tx, `3.48%` fraud) and `mastercard` (`189,217` tx, `3.43%` fraud) dominate volume, while `discover` (`6,651` tx) exhibits the highest network fraud rate (**7.73%**).
- **Purchaser Email (`P_emaildomain`):** Top domains include `gmail.com` (`228,355` tx, `4.35%` fraud), `yahoo.com` (`100,934`, `2.28%`), `hotmail.com` (`45,250`, `5.30%`), and `outlook.com` (`5,096`, `9.46%`).

---

## 6. Missingness & Identity Coverage

![Missingness by Feature](figures/ieee_cis/missingness_by_feature.png)

![Identity Join Coverage](figures/ieee_cis/identity_join_coverage.png)
