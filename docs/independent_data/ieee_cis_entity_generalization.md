# IEEE-CIS Entity Generalization & Overlap Sensitivity Report

**Entity Metrics CSV:** [ieee_cis_entity_metrics.csv](../../docs/independent_data/ieee_cis_entity_metrics.csv)
**Split Audit Metadata:** [split_metadata.json](../../artifacts/ieee_cis_v1/split_metadata.json)

---

## 1. Entity Proxy Definition & Limitations

IEEE-CIS provides no explicit `customer_id`. Following [ieee_cis_adapter.py](../../research/independent_data/ieee_cis_adapter.py), we construct the conservative composite key:

`entity_proxy = card1 | card2 | addr1 | P_emaildomain`

- **Limitations of Proxy-Based Entity Separation:**
  1. **Multi-User Collisions:** Two distinct cardholders who share a common issuing bank BIN (`card1`/`card2`), 3-digit ZIP prefix (`addr1`), and popular email provider (`gmail.com`) map to the same proxy string.
  2. **Single-User Fragmentation:** One customer using multiple cards, billing addresses, or email addresses receives distinct proxies.
  3. **Implication:** Proxy-disjoint evaluation provides an informative **entity-overlap sensitivity check**, NOT a mathematical proof of true customer-level independence.

---

## 2. Standard Chronological vs Entity-Unseen Holdout Comparison

All evaluations use the exact frozen `ieee_cis_xgb_v1.0.0` model, Platt calibrator, and frozen threshold (`0.27974`).

| Test Subset | Rows | Share of Test | Excluded Share | Fraud Count | Prevalence | ROC-AUC | PR-AUC | Precision | Recall | F1 | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. Overall Chronological Test** | **88,581** | **100.00%** | 0.00% | 3,083 | 3.480% | **0.9082** | **0.5493** | **0.6124** | 0.4781 | 0.5370 | 0.5219 |
| `test_entity_seen_in_train` | 76,006 | 85.80% | 14.20% | 2,676 | 3.521% | 0.9089 | 0.5526 | 0.6254 | 0.4772 | 0.5413 | 0.5228 |
| **B1. Entity-Unseen in Train** | **12,575** | **14.20%** | **85.80%** | 407 | 3.237% | **0.9083** | **0.5354** | 0.5397 | 0.4840 | 0.5104 | 0.5160 |
| **B2. Entity-Unseen in Train & Val** | **10,376** | **11.71%** | **88.29%** | 357 | 3.441% | **0.9134** | **0.5718** | 0.5589 | 0.5182 | 0.5378 | 0.4818 |

### Interpretation (Accounting for Prevalence & Composition)
- **Ranking Generalization Holds:** On transactions whose `entity_proxy` never appeared in Train (`12,575` rows, `85.80%` of Test excluded), `ROC-AUC` remains **0.9083** (virtually identical to `0.9089` on seen entities). On entities unseen in both Train and Validation (`10,376` rows, `88.29%` excluded), `ROC-AUC` is `0.9134` and `PR-AUC` is `0.5718`.
- **Precision Sensitivity at Fixed Threshold:** Precision drops from `62.54%` on seen entities to `53.97%` on Train-unseen entities (`false alerts per fraud`: `0.60 -> 0.85`), partly because Train-unseen entities have slightly lower fraud prevalence (`3.24%` vs `3.52%`) and higher calibration error (`ECE = 0.0103` vs `0.0016`) due to cold-start `card1_freq` / `cust_txn_count_prior = 0`.
- **Conclusion:** Unlike PaySim's recipient-history memorization, `ieee_cis_xgb_v1.0.0` does **not** collapse when evaluated on unseen entity proxies, though threshold calibration drifts slightly on cold-start entities.

---

## 3. Segment Performance (`ProductCD` & `TransactionAmt` Bands)

| Segment | Rows | Fraud Count | Prevalence | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ProductCD = W` | 69,468 | 1,293 | 1.86% | 0.8711 | 0.2053 | 0.3644 | 0.1725 | 0.2341 |
| `ProductCD = C` | 9,388 | 1,270 | 13.53% | 0.9174 | **0.7602** | 0.6978 | **0.7472** | 0.7217 |
| `ProductCD = R` | 4,190 | 212 | 5.06% | **0.9586** | **0.8204** | 0.7549 | 0.7264 | **0.7404** |
| `ProductCD = S` | 2,973 | 144 | 4.84% | 0.8772 | 0.6296 | **0.8312** | 0.4444 | 0.5792 |
| `ProductCD = H` | 2,562 | 164 | 6.40% | 0.8776 | 0.5703 | 0.5455 | 0.5122 | 0.5283 |
| `<= $10` | 1,449 | 150 | 10.35% | 0.8943 | 0.5962 | 0.5249 | 0.6333 | 0.5740 |
| `($10, $50]` | 28,406 | 1,107 | 3.90% | 0.9163 | 0.6379 | 0.7017 | 0.5736 | 0.6312 |
| `($50, $100]` | 24,484 | 678 | 2.77% | 0.9073 | 0.4893 | 0.5949 | 0.4115 | 0.4865 |
| `($100, $250]` | 24,999 | 683 | 2.73% | 0.8999 | 0.4727 | 0.5667 | 0.4041 | 0.4718 |
| `($250, $500]` | 5,666 | 271 | 4.78% | 0.8939 | 0.5496 | 0.5894 | 0.4502 | 0.5105 |
| `($500, $1,000]` | 2,286 | 151 | 6.61% | 0.9117 | 0.4342 | 0.4724 | 0.3974 | 0.4317 |
| `> $1,000` | 1,291 | 43 | 3.33% | **0.7430** | **0.1594** | 0.2258 | 0.1628 | 0.1892 |

Notice the sharp composition difference across `ProductCD`: `W` (`78.4%` of Test volume, `1.86%` prevalence) has `PR-AUC = 0.2053` and `Recall = 17.25%` at the global threshold, whereas `C` (`13.53%` prevalence) and `R` (`5.06%` prevalence) achieve `PR-AUC = 0.7602` and `0.8204`. High-ticket `> $1,000` transactions (`1,291` rows) remain a clear weak spot (`ROC-AUC = 0.7430`, `PR-AUC = 0.1594`).
