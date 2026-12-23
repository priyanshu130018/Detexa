# Detexa model benchmark

Model **3.0.0-ieee-cis** ran at 2026-12-23T17:46:23.748651+00:00 in in-memory mode.
One worker replayed the last 200 IEEE-CIS test payments at each target rate.
The worker completed all 800 payments. It kept up at 10 TPS. At higher rates
it completed about 23 to 24 payments per second, so queued payments waited
several seconds. The 1,000 TPS burst peaked at 196 outstanding payments.
A separate run at that rate measured 23.53 successful TPS.

These measurements cover in-process operators. A sustained test with a broker,
Redis and database writes is needed to size a deployment.

## Machine Specifications

Windows AMD64, 16 logical CPUs, Python 3.11.6.

## Stream performance

| Target TPS | Sent TPS | Successful TPS | Inference p50 / p95 / p99 (ms) | End-to-end p50 / p95 / p99 (ms) | Peak / final lag | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 10.05 | 10.03 | 38.4068 / 44.1869 / 132.0104 | 39.2283 / 58.2003 / 158.2776 | 2 / 0 | 0 |
| 100 | 100.06 | 23.35 | 38.7597 / 53.0486 / 127.455 | 3254.0522 / 6271.5253 / 6515.1679 | 155 / 0 | 0 |
| 500 | 501.73 | 23.71 | 38.4095 / 46.1136 / 130.0583 | 3985.6849 / 7559.9834 / 7963.293 | 191 / 0 | 0 |
| 1000 | 996.18 | 23.52 | 38.6451 / 53.0854 / 130.6357 | 4152.1699 / 7813.4358 / 8227.8367 | 196 / 0 | 0 |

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

The backend CI job runs the saved model on synthetic events, appends the
timing report to the GitHub Actions summary and uploads Markdown and JSON.
The CI report labels previously saved fraud metrics separately because CI
does not contain the raw dataset. Scoring errors or incomplete replay fail
the command. Machine-dependent timings are reported without a pass threshold.

## Reproduce

Run from the backend directory with the original IEEE-CIS CSV files for full evaluation. Use `--smoke` for synthetic timing only. The CLI writes JSON and Markdown to the output directory.

```sh
python ../scripts/benchmark.py --mode in-memory --workers 1 --n 200 --rates 10 100 500 1000
```
