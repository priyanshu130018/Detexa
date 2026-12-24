# Detexa India UPI V2 audit

3,030,450 unique requests, 7,260 distinct incident IDs (some payers recur). 193,418 requests share a second with an earlier row. Windows exclude the entire current second.

All months passed ID alignment, required-field completeness, finite numerical values, payer-second uniqueness, references, INR bounds, chronology, incident opening and settlement reconciliation. 60 direct window checks passed across month boundaries and high-activity rows.

| Entity | Observed | Used more than once | Max payments |
|---|---|---|---|
| customer_id | 17999 | 17990 | 2520 |
| recipient_id | 69531 | 68841 | 4646 |
| device_id | 32955 | 32409 | 2450 |

| Month IST | Split | Requests | Fraud attempts | Incidents | Settled fraud INR |
|---|---|---|---|---|---|
| 1 | development | 240250 | 784 | 550 | 2326782.84 |
| 2 | development | 219800 | 767 | 560 | 2094211.9 |
| 3 | development | 246450 | 805 | 570 | 2178787.81 |
| 4 | development | 241500 | 816 | 580 | 2471790.27 |
| 5 | development | 252650 | 864 | 590 | 2191618.47 |
| 6 | development | 247500 | 856 | 600 | 2495702.96 |
| 7 | development | 258850 | 875 | 610 | 2564147.96 |
| 8 | development | 261950 | 898 | 620 | 2498775.85 |
| 9 | validation | 256500 | held out | held out | held out |
| 10 | validation | 268150 | held out | held out | held out |
| 11 | test | 262500 | held out | held out | held out |
| 12 | test | 274350 | held out | held out | held out |

## January–August exploratory analysis

Rows overlap. Unfamiliar means no prior pair attempt in 30 days. Opening means earliest fraud attempt per incident, even if failed. Lift compares the segment fraud rate to the development baseline. Scenario rows are private labels.

| Segment | N | Fraud | Fraud % | Lift | First | First coverage % | Merchant first | Gross fraud INR | Failed |
|---|---|---|---|---|---|---|---|---|---|
| All | 1968950 | 6665 | 0.3385 | 1.0 | 4680 | 100.0 | 2298 | 18,821,818.06 | 65310 |
| Scenario / impersonation | 851 | 851 | 100.0 | 295.42 | 626 | 13.38 | 96 | 3,169,161.53 | 53 |
| Scenario / takeover | 663 | 663 | 100.0 | 295.42 | 466 | 9.96 | 191 | 2,217,101.78 | 111 |
| Scenario / fake_store | 617 | 617 | 100.0 | 295.42 | 425 | 9.08 | 400 | 905,740.70 | 29 |
| Scenario / investment | 588 | 588 | 100.0 | 295.42 | 417 | 8.91 | 113 | 3,292,109.49 | 35 |
| Scenario / qr_swap | 540 | 540 | 100.0 | 295.42 | 367 | 7.84 | 214 | 819,852.80 | 33 |
| Scenario / merchant_hijack | 609 | 609 | 100.0 | 295.42 | 418 | 8.93 | 418 | 692,907.28 | 29 |
| Scenario / refund_scam | 421 | 421 | 100.0 | 295.42 | 290 | 6.2 | 172 | 852,799.06 | 14 |
| Scenario / fake_support | 548 | 548 | 100.0 | 295.42 | 388 | 8.29 | 91 | 2,284,670.33 | 37 |
| Scenario / loan_fee | 338 | 338 | 100.0 | 295.42 | 244 | 5.21 | 84 | 991,381.75 | 17 |
| Scenario / delivery_scam | 310 | 310 | 100.0 | 295.42 | 222 | 4.74 | 180 | 506,344.65 | 17 |
| Scenario / charity_scam | 169 | 169 | 100.0 | 295.42 | 122 | 2.61 | 62 | 250,669.51 | 10 |
| Scenario / job_scam | 468 | 468 | 100.0 | 295.42 | 326 | 6.97 | 93 | 1,649,235.04 | 23 |
| Scenario / sim_swap | 249 | 249 | 100.0 | 295.42 | 168 | 3.59 | 54 | 719,540.57 | 58 |
| Scenario / unknown | 294 | 294 | 100.0 | 295.42 | 201 | 4.29 | 130 | 470,303.57 | 11 |
| P2M | 1239458 | 3327 | 0.2684 | 0.79 | 2298 | 49.1 | 2298 | 4,487,166.64 | 40934 |
| P2P | 729492 | 3338 | 0.4576 | 1.35 | 2382 | 50.9 | 0 | 14,334,651.42 | 24376 |
| P2M unfamiliar | 907011 | 2439 | 0.2689 | 0.79 | 2184 | 46.67 | 2184 | 3,273,193.43 | 30055 |
| P2M repeat | 332447 | 888 | 0.2671 | 0.79 | 114 | 2.44 | 114 | 1,213,973.21 | 10879 |
| P2P unfamiliar | 539058 | 2533 | 0.4699 | 1.39 | 2281 | 48.74 | 0 | 11,239,878.16 | 18031 |
| P2P repeat | 190434 | 805 | 0.4227 | 1.25 | 101 | 2.16 | 0 | 3,094,773.26 | 6345 |
| Verified merchant | 896331 | 2528 | 0.282 | 0.83 | 1745 | 37.29 | 1745 | 3,319,585.11 | 29554 |
| Unverified merchant | 343127 | 799 | 0.2329 | 0.69 | 553 | 11.82 | 553 | 1,167,581.53 | 11380 |
| Recent binding | 11625 | 81 | 0.6968 | 2.06 | 56 | 1.2 | 21 | 259,827.87 | 395 |
| Recent SIM signal | 3475 | 157 | 4.518 | 13.35 | 113 | 2.41 | 36 | 391,945.79 | 131 |
| Cold payer | 19399 | 42 | 0.2165 | 0.64 | 42 | 0.9 | 20 | 89,977.94 | 636 |
| No recipient history | 144327 | 328 | 0.2273 | 0.67 | 288 | 6.15 | 29 | 1,288,859.87 | 4850 |
| Handle age <30 days | 24521 | 233 | 0.9502 | 2.81 | 161 | 3.44 | 86 | 827,524.32 | 809 |
| Recipient complaint | 41789 | 1111 | 2.6586 | 7.85 | 789 | 16.86 | 530 | 2,424,200.25 | 1469 |
| Cluster complaint | 123388 | 1782 | 1.4442 | 4.27 | 1260 | 26.92 | 674 | 4,537,180.09 | 4144 |
| At least 5 senders/day | 11018 | 58 | 0.5264 | 1.56 | 31 | 0.66 | 27 | 89,352.57 | 334 |
| Above 3x payer mean | 202968 | 1419 | 0.6991 | 2.07 | 1056 | 22.56 | 209 | 13,095,401.17 | 6870 |
| Above 3x recipient mean | 235432 | 1250 | 0.5309 | 1.57 | 930 | 19.87 | 393 | 10,421,227.20 | 7929 |
| INR 10000+ | 51183 | 447 | 0.8733 | 2.58 | 326 | 6.97 | 62 | 8,902,265.35 | 1746 |
| Failed | 65310 | 477 | 0.7304 | 2.16 | 328 | 7.01 | 153 | 0.00 | 65310 |
| category / medical | 57620 | 111 | 0.1926 | 0.57 | 80 | 1.71 | 80 | 590,518.32 | 1964 |
| category / personal | 729492 | 3338 | 0.4576 | 1.35 | 2382 | 50.9 | 0 | 14,334,651.42 | 24376 |
| category / food | 240674 | 615 | 0.2555 | 0.75 | 414 | 8.85 | 414 | 284,288.44 | 7758 |
| category / grocery | 320453 | 839 | 0.2618 | 0.77 | 586 | 12.52 | 586 | 432,187.40 | 10554 |
| category / retail | 206484 | 545 | 0.2639 | 0.78 | 376 | 8.03 | 376 | 655,819.02 | 6863 |
| category / utilities | 103913 | 285 | 0.2743 | 0.81 | 192 | 4.1 | 192 | 967,113.04 | 3594 |
| category / transport | 178379 | 556 | 0.3117 | 0.92 | 392 | 8.38 | 392 | 188,633.10 | 5893 |
| category / services | 100421 | 296 | 0.2948 | 0.87 | 202 | 4.32 | 202 | 305,152.27 | 3288 |
| category / tuition | 31514 | 80 | 0.2539 | 0.75 | 56 | 1.2 | 56 | 1,063,455.05 | 1020 |
| name_check / match | 1652587 | 5218 | 0.3157 | 0.93 | 3654 | 78.08 | 1790 | 14,939,622.38 | 54950 |
| name_check / mismatch | 60178 | 525 | 0.8724 | 2.58 | 368 | 7.86 | 182 | 1,438,689.17 | 2004 |
| name_check / unavailable | 256185 | 922 | 0.3599 | 1.06 | 658 | 14.06 | 326 | 2,443,506.51 | 8356 |
| initiation / intent | 367100 | 1066 | 0.2904 | 0.86 | 767 | 16.39 | 512 | 2,489,329.63 | 12032 |
| initiation / qr | 955387 | 2977 | 0.3116 | 0.92 | 2055 | 43.91 | 1589 | 5,570,713.68 | 31712 |
| initiation / direct | 616992 | 2284 | 0.3702 | 1.09 | 1620 | 34.62 | 197 | 9,160,495.86 | 20638 |
| initiation / collec | 29471 | 338 | 1.1469 | 3.39 | 238 | 5.09 | 0 | 1,601,278.89 | 928 |

## Numerical feature distributions

Amounts are in paise. Ratios default to 1 and means to 0 with no history.

| Feature | Zero % | Median | P95 | P99 | Max | First median |
|---|---|---|---|---|---|---|
| amount_paise | 0.0 | 45000.0 | 626000.0 | 1698000.0 | 10000000.0 | 100000.0 |
| hour | 0.805 | 15.0 | 22.0 | 23.0 | 23.0 | 15.0 |
| weekday | 13.951 | 3.0 | 6.0 | 6.0 | 6.0 | 3.0 |
| account_age_days | 0.0 | 1261.0 | 2401.0 | 2535.0 | 2642.0 | 1184.5 |
| handle_age_days | 0.019 | 541.0 | 1793.0 | 2190.0 | 2633.0 | 495.5 |
| payer_attempts_1h | 93.465 | 0.0 | 1.0 | 2.0 | 7.0 | 0.0 |
| payer_attempts_24h | 48.819 | 1.0 | 3.0 | 6.0 | 18.0 | 1.0 |
| payer_attempts_30d | 0.985 | 19.0 | 70.0 | 125.0 | 245.0 | 18.0 |
| payer_mean_paise_30d | 0.985 | 119549.922 | 379999.1 | 665010.168 | 10000000.0 | 118116.938 |
| payer_amount_ratio | 0.0 | 0.391 | 5.578 | 17.637 | 14600.0 | 0.857 |
| recipient_attempts_1h | 97.486 | 0.0 | 0.0 | 1.0 | 7.0 | 0.0 |
| recipient_attempts_24h | 76.338 | 0.0 | 2.0 | 3.0 | 26.0 | 0.0 |
| recipient_attempts_30d | 7.33 | 5.0 | 28.0 | 71.0 | 425.0 | 7.0 |
| recipient_mean_paise_30d | 7.33 | 56415.461 | 516284.881 | 1148000.0 | 10000000.0 | 84878.891 |
| recipient_amount_ratio | 0.0 | 0.681 | 6.286 | 19.72 | 22734.0 | 1.0 |
| pair_attempts_30d | 73.444 | 0.0 | 3.0 | 6.51 | 31.0 | 0.0 |
| payer_device_attempts_30d | 2.702 | 17.0 | 67.0 | 120.0 | 239.0 | 16.0 |
| distinct_senders_24h | 76.338 | 0.0 | 2.0 | 3.0 | 26.0 | 0.0 |
| recipient_acceleration | 0.0 | 1.0 | 1.0 | 2.0 | 6.0 | 1.0 |
| recipient_confirmed_30d | 97.878 | 0.0 | 0.0 | 1.0 | 14.0 | 0.0 |
| cluster_confirmed_30d | 93.733 | 0.0 | 1.0 | 2.0 | 17.0 | 0.0 |

| Features with absolute Pearson r ≥ 0.7 | Other feature | r |
|---|---|---|
| recipient_attempts_30d | recipient_attempts_24h | 0.745 |
| payer_device_attempts_30d | payer_attempts_30d | 0.964 |
| distinct_senders_24h | recipient_attempts_24h | 0.995 |
| distinct_senders_24h | recipient_attempts_30d | 0.752 |
| recipient_acceleration | recipient_attempts_1h | 0.974 |
