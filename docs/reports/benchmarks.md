# Detexa model benchmark

Model **3.0.0-ieee-cis** ran at 2026-12-23T17:57:25.155724+00:00 in in-memory mode.
The timing runs used the last 200 IEEE-CIS holdout payments per burst.

## Machine Specifications

Windows AMD64, 16 logical CPUs, Python 3.11.6.

## Before and after optimization

The same Windows machine ran commit `dc71c49` first, followed by the optimized
code. Each version processed the same 200 payments three times at each rate,
with one worker, a warm model and a fresh history per burst. The replay includes
exact TreeSHAP explanations. All 2,400 events completed without errors.

| Target TPS | Run | Successful TPS before / after | Scoring p95 before / after (ms) | End-to-end p95 before / after (ms) |
|---:|---:|---:|---:|---:|
| 100 | 1 | 23.99 / 47.35 | 44.30 / 30.57 | 5962.15 / 2113.88 |
| 1000 | 1 | 23.24 / 53.41 | 47.32 / 26.88 | 8014.34 / 3336.41 |
| 100 | 2 | 23.85 / 53.66 | 46.27 / 27.74 | 6097.34 / 1650.23 |
| 1000 | 2 | 23.22 / 62.24 | 59.01 / 22.75 | 8026.40 / 2858.32 |
| 100 | 3 | 23.49 / 48.30 | 48.28 / 32.02 | 6139.36 / 2033.85 |
| 1000 | 3 | 22.83 / 52.09 | 53.49 / 25.84 | 8088.29 / 3460.31 |

At 1,000 offered TPS the median successful throughput rose from 23.22 to
53.41 TPS. Median end-to-end p95 fell from 8.03 to 3.34 seconds. One worker
still accumulated a backlog at both rates. The single-run table below shows
a separate four-rate sweep, including a slower 100 TPS burst.

The optimized single-row encoder matched the reference matrix for every one
of the 429 features on all 88,581 normalized holdout rows. All probabilities
matched exactly. A separate comparison of the 200 streamed events found no
change to their probabilities or top five SHAP drivers.

## Four-worker replay

Each of four local threads processed its own queue in order. Entity keys
selected the queue. At 100 offered TPS the four workers kept up for the
short burst. Higher rates accumulated a backlog. This experiment leaves
deployment worker counts unchanged.

| Target TPS | Sent TPS | Successful TPS | Inference p50 / p95 / p99 (ms) | End-to-end p50 / p95 / p99 (ms) | Peak / final lag | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 100.48 | 99.69 | 16.015 / 20.2087 / 22.8 | 17.5607 / 30.0913 / 42.5904 | 5 / 0 | 0 |
| 500 | 501.74 | 179.78 | 17.4228 / 20.4044 / 20.9923 | 263.498 / 633.9768 / 690.1983 | 117 / 0 | 0 |
| 1000 | 1002.63 | 153.83 | 21.0269 / 27.0176 / 30.5969 | 479.7135 / 985.5032 / 1075.6191 | 168 / 0 | 0 |

## Single-worker replay

| Target TPS | Sent TPS | Successful TPS | Inference p50 / p95 / p99 (ms) | End-to-end p50 / p95 / p99 (ms) | Peak / final lag | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 10.05 | 10.02 | 18.2276 / 36.4218 / 52.9475 | 19.096 / 37.8123 / 55.7426 | 1 / 0 | 0 |
| 100 | 100.46 | 37.91 | 20.4839 / 54.8632 / 63.1255 | 2004.1308 / 3188.4144 / 3261.6661 | 134 / 0 | 0 |
| 500 | 501.73 | 48.94 | 17.1101 / 33.4651 / 53.536 | 2088.1893 / 3496.1594 / 3639.2333 | 189 / 0 | 0 |
| 1000 | 1000.58 | 49.65 | 16.3293 / 36.6357 / 44.5452 | 2029.9772 / 3633.2845 / 3798.7626 | 189 / 0 | 0 |

Inference includes scoring and feature explanations. End-to-end timing starts before serialization and includes queueing, local feature enrichment, scoring and decision evaluation. Throughput counts successful completions over the entire run including queue drain. These short bursts exclude database writes and Redis network calls.

## Fraud detection

The saved pipeline scored all 88,581 chronological IEEE-CIS test payments at the validation F1 threshold of 0.338085. This is a separate batch evaluation.

| Metric | Result |
|---|---:|
| roc_auc | 0.893939 |
| pr_auc | 0.515127 |
| precision | 0.506995 |
| recall | 0.493675 |
| f1 | 0.500247 |
| false_positive_rate | 0.017310 |
| tp | 1,522 |
| fp | 1,480 |
| fn | 1,561 |
| tn | 84,018 |
| total_cost_inr | 24,155,000 |

Modeled costs assume INR 15,000.00 per missed fraud and INR 500.00 per false alert.

## Automated reporting

CI uses synthetic payments and publishes timing reports with the saved
fraud metrics for reference. Only a labeled run recomputes those metrics.
The benchmark excludes broker traffic in in-memory mode.

## Reproduce

Run from the backend directory with the original IEEE-CIS CSV files for full evaluation. Use `--smoke` for synthetic timing only. The CLI writes JSON and Markdown to the output directory.

```sh
python ../scripts/benchmark.py --mode in-memory --workers 1 --n 200 --rates 10 100 500 1000
python ../scripts/benchmark.py --workers 4 --n 200 --rates 100 500 1000 --output-dir ../tmp/four
python ../scripts/benchmark.py --workers 1 --n 200 --rates 100 1000 100 1000 100 1000 --output-dir ../tmp/repeated
```
