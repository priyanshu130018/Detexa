"""Benchmark the saved model and timed stream operators without writing transactions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

sys.path.insert(0, str(REPO_ROOT))
from app.ml.inference.service import get_inference_service
from scripts.retrain import prepare_dataset, evaluate_pipeline_on_test
from app.core.config import settings
from app.core.model_release import validate_bundle
from app.features.shared_features import resolve_entity_key
from stream_worker.operators.decision_operator import DecisionOperator
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from stream_worker.operators.fraud_scoring_operator import FraudScoringOperator


def get_machine_specs():
    return dict(os=platform.system(), architecture=platform.machine(), cpu=platform.processor(),
                logical_cores=os.cpu_count(), python=platform.python_version())


def evaluate_holdout(test, model_dir):
    """Keep labels separate from both timed event payloads and batch inference."""
    saved = validate_bundle(model_dir)
    y = test["isFraud"].to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both fraud and legitimate outcomes are required")
    pipeline = joblib.load(model_dir / "banking_fraud_pipeline.pkl")
    metrics = evaluate_pipeline_on_test(
        pipeline, test.drop(columns=["isFraud"]), y, saved["optimal_threshold"]
    )
    return dict(source="IEEE-CIS chronological holdout", rows=len(y),
                model_version=saved["model_version"], cost_missed_fraud_inr=settings.cost_missed_fraud_inr,
                cost_false_block_inr=settings.cost_false_block_inr, **metrics)


def replay_rows(test, n):
    if not 0 < n <= len(test):
        raise ValueError("Requested replay exceeds the available holdout")
    sample = test.tail(n).drop(columns=["isFraud"])
    rows = sample.astype(object).where(sample.notna(), None).to_dict("records")
    for row in rows:
        row["transaction_ref"] = f"BENCH-{row['TransactionID']}"
        row["amount"] = row["TransactionAmt"]
    return rows


def synthetic_rows(n):
    return [dict(transaction_ref=f"SMOKE-{i}", TransactionID=i+1, TransactionDT=13200000+i,
                 TransactionAmt=float(10 + i % 70), amount=float(10 + i % 70),
                 ProductCD="W", card1=11000+i % 8, card2=123.0)
            for i in range(n)]


def _score_single_event(
    payload: Dict[str, Any],
    enrichment_op: FeatureEnrichmentOperator,
    scoring_op: FraudScoringOperator,
    decision_op: DecisionOperator,
) -> float:
    enriched = enrichment_op.process_event(payload)
    start = time.perf_counter_ns()
    score, _ = scoring_op.score(enriched)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    decision_op.evaluate(enriched, score)
    return elapsed


def _run_rate_in_memory(
    rows: List[Dict[str, Any]],
    rate_tps: int,
    enrichment_op: FeatureEnrichmentOperator,
    scoring_op: FraudScoringOperator,
    decision_op: DecisionOperator,
    num_workers: int = 1,
) -> Dict[str, Any]:
    """
    Replay N rows at fixed `rate_tps` through an in-memory Kafka-compatible topic queue
    with serialized JSON framing and background consumer worker(s).
    """
    queues = [queue.Queue() for _ in range(num_workers)]
    latencies_ms, inference_ms = [], []
    errors = produced_count = consumed_count = max_lag = 0
    lock = threading.Lock()

    def consume(q, enrich):
        nonlocal consumed_count, errors
        while True:
            item = q.get()
            if item is None:
                return
            try:
                start, encoded = item
                duration = _score_single_event(json.loads(encoded), enrich, scoring_op, decision_op)
                with lock:
                    inference_ms.append(duration)
                    latencies_ms.append((time.perf_counter_ns() - start) / 1e6)
            except Exception:
                with lock:
                    errors += 1
            finally:
                with lock:
                    consumed_count += 1

    # A single FIFO per shard preserves order for each customer.
    threads = [
        threading.Thread(target=consume, args=(q, enrichment_op if i == 0 else
                         FeatureEnrichmentOperator(use_redis=False)), daemon=True)
        for i, q in enumerate(queues)
    ]
    for thread in threads:
        thread.start()
    start = time.perf_counter()
    try:
        for i, row in enumerate(rows):
            delay = start + i / rate_tps - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            sent = time.perf_counter_ns()
            shard = hash(resolve_entity_key(row)) % num_workers
            encoded = json.dumps(row, allow_nan=False)
            with lock:
                produced_count += 1
                max_lag = max(max_lag, produced_count - consumed_count)
            queues[shard].put((sent, encoded))
        produce_elapsed = time.perf_counter() - start
    finally:
        for q in queues:
            q.put(None)
        for thread in threads:
            thread.join()
    total_elapsed = time.perf_counter() - start
    final_lag = produced_count - consumed_count

    return _summarize_tier(
        rate_tps=rate_tps,
        n_rows=len(rows),
        latencies_ms=latencies_ms,
        inference_ms=inference_ms,
        produced_count=produced_count,
        consumed_count=consumed_count,
        max_lag=max_lag,
        final_lag=final_lag,
        error_count=errors,
        total_elapsed=total_elapsed,
        produce_elapsed=produce_elapsed,
        mode="in-memory",
    )


def _run_rate_live_kafka(
    rows: List[Dict[str, Any]],
    rate_tps: int,
    bootstrap_servers: str,
    topic: str,
    enrichment_op: FeatureEnrichmentOperator,
    scoring_op: FraudScoringOperator,
    decision_op: DecisionOperator,
) -> Dict[str, Any]:
    """
    Replay N rows at fixed `rate_tps` through a live Apache Kafka broker.
    """
    from kafka import KafkaConsumer, KafkaProducer

    run_id = uuid.uuid4().hex[:8]
    group_id = f"detexa-bench-{run_id}"
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers.split(","),
        value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
        acks=1,
        linger_ms=5,
    )
    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers.split(","),
        group_id=group_id,
        auto_offset_reset="latest",
        enable_auto_commit=True,
        consumer_timeout_ms=5000,
        value_deserializer=lambda b: json.loads(b.decode("utf-8")),
    )
    # Start at the current end before producing, even on a new consumer group.
    deadline = time.monotonic() + 20
    while not consumer.assignment():
        consumer.poll(timeout_ms=250)
        if time.monotonic() >= deadline:
            consumer.close()
            producer.close()
            raise TimeoutError("No Kafka partition assignment")
    consumer.seek_to_end(*consumer.assignment())
    for partition in consumer.assignment():
        consumer.position(partition)

    latencies_ms: List[float] = []
    inference_ms = []
    errors = 0
    produced_count = 0
    consumed_count = 0
    max_lag = 0
    lock = threading.Lock()
    done_producing = threading.Event()

    def consume_loop():
        nonlocal consumed_count, errors, max_lag
        idle_polls = 0
        while not (done_producing.is_set() and consumed_count >= produced_count):
            records = consumer.poll(timeout_ms=200)
            if not records:
                idle_polls += 1
                if done_producing.is_set() and idle_polls > 25:
                    break
                continue
            idle_polls = 0
            for _, msgs in records.items():
                for msg in msgs:
                    val = msg.value
                    if not isinstance(val, dict) or val.get("_bench_run_id") != run_id:
                        continue
                    try:
                        produced_ns = int(val.pop("_bench_produced_ns"))
                        val.pop("_bench_run_id", None)
                        duration = _score_single_event(val, enrichment_op, scoring_op, decision_op)
                        inference_ms.append(duration)
                        e2e_ms = (time.perf_counter_ns() - produced_ns) / 1e6
                        with lock:
                            latencies_ms.append(e2e_ms)
                            consumed_count += 1
                    except Exception:
                        with lock:
                            errors += 1
                            consumed_count += 1

            # Query Kafka partition end offsets for true broker consumer lag
            try:
                assigned = list(consumer.assignment())
                if assigned:
                    end_offsets = consumer.end_offsets(assigned)
                    lag_now = sum(
                        max(0, end_offsets[tp] - consumer.position(tp))
                        for tp in assigned
                    )
                    with lock:
                        if lag_now > max_lag:
                            max_lag = lag_now
            except Exception:
                pass

    consumer_thread = threading.Thread(target=consume_loop, daemon=True)
    consumer_thread.start()

    t_start = time.perf_counter()
    interval = 1.0 / float(rate_tps)
    for idx, row in enumerate(rows):
        target_t = t_start + idx * interval
        now = time.perf_counter()
        if target_t > now:
            time.sleep(target_t - now)
        envelope = dict(row)
        envelope["_bench_run_id"] = run_id
        envelope["_bench_produced_ns"] = time.perf_counter_ns()
        try:
            producer.send(topic, key=envelope.get("transaction_ref"), value=envelope)
            with lock:
                produced_count += 1
                lag = max(0, produced_count - consumed_count)
                if lag > max_lag:
                    max_lag = lag
        except Exception:
            with lock:
                errors += 1

    producer.flush(timeout=10.0)
    produce_elapsed = time.perf_counter() - t_start
    done_producing.set()
    consumer_thread.join(timeout=120.0)
    if consumer_thread.is_alive():
        raise TimeoutError("Kafka consumer did not drain within 120 seconds")
    total_elapsed = time.perf_counter() - t_start

    final_lag = max(0, produced_count - consumed_count)
    try:
        consumer.close()
        producer.close()
    except Exception:
        pass

    return _summarize_tier(
        rate_tps=rate_tps,
        n_rows=len(rows),
        latencies_ms=latencies_ms,
        inference_ms=inference_ms,
        produced_count=produced_count,
        consumed_count=consumed_count,
        max_lag=max_lag,
        final_lag=final_lag,
        error_count=errors,
        total_elapsed=total_elapsed,
        produce_elapsed=produce_elapsed,
        mode="kafka",
    )


def _summarize_tier(
    rate_tps: int,
    n_rows: int,
    latencies_ms: List[float],
    inference_ms: List[float],
    produced_count: int,
    consumed_count: int,
    max_lag: int,
    final_lag: int,
    error_count: int,
    total_elapsed: float,
    produce_elapsed: float,
    mode: str,
) -> Dict[str, Any]:
    def percentiles(values, prefix):
        return {f"{prefix}p{q}_ms": round(float(np.percentile(values, q)), 4) if values else None
                for q in (50, 95, 99)}

    successful = len(latencies_ms)
    return {
        **percentiles(latencies_ms, ""),
        **percentiles(inference_ms, "inference_"),
        "target_rate_tps": rate_tps,
        "rows_replayed": n_rows,
        "produced_count": produced_count,
        "consumed_count": consumed_count,
        "successful_count": successful,
        "mode": mode,
        "total_duration_sec": round(total_elapsed, 6),
        "achieved_send_tps": round(produced_count / produce_elapsed, 2),
        "throughput_tps": round(successful / total_elapsed, 2),
        "max_consumer_lag": max_lag,
        "final_consumer_lag": final_lag,
        "error_count": error_count,
    }


def render_benchmarks_markdown(report):
    specs = report["machine_specs"]
    worker_name = "worker" if report["workers"] == 1 else "workers"
    lines = [
        "# Detexa model benchmark", "",
        f"Model **{report['model_version']}** ran at {report['timestamp']} in {report['mode']} mode.",
        f"Each rate used {report['n_rows']} {report['sample']} events and {report['workers']} {worker_name}.",
        "", "## Machine Specifications", "",
        f"{specs['os']} {specs['architecture']}, {specs['logical_cores']} logical CPUs, Python {specs['python']}.",
        "", "## Stream performance", "",
        "| Target TPS | Sent TPS | Successful TPS | Inference p50 / p95 / p99 (ms) | End-to-end p50 / p95 / p99 (ms) | Peak / final lag | Errors |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tier in report["results"]:
        def fmt(prefix):
            return " / ".join(str(tier[f"{prefix}p{q}_ms"]) if tier[f"{prefix}p{q}_ms"] is not None
                              else "n/a" for q in (50, 95, 99))
        lines.append(
            f"| {tier['target_rate_tps']} | {tier['achieved_send_tps']} | {tier['throughput_tps']} "
            f"| {fmt('inference_')} | {fmt('')} | {tier['max_consumer_lag']} / "
            f"{tier['final_consumer_lag']} | {tier['error_count']} |"
        )
    if not report["complete"]:
        lines.extend(["", "**Incomplete replay. Check errors and undelivered events before interpreting results.**"])
    lines.extend([
        "", "Inference includes scoring and feature explanations. End-to-end timing starts before "
        "serialization and includes queueing, local feature enrichment, scoring and decision evaluation. "
        "Throughput counts successful completions over the entire run including queue drain. "
        "These short bursts exclude database writes and Redis network calls.",
        "", "## Fraud detection", "",
    ])
    m = report["fraud_metrics"]
    if m is None:
        lines.append("Timing only. No labeled holdout was evaluated in this run.")
        ref = report.get("saved_reference")
        if ref:
            lines.extend(["", "Previously saved IEEE-CIS results for the same version", "",
                          "| ROC-AUC | PR-AUC | Precision | Recall | F1 | False positives |",
                          "|---:|---:|---:|---:|---:|---:|",
                          f"| {ref['roc_auc']} | {ref['pr_auc']} | {ref['precision']} | "
                          f"{ref['recall']} | {ref['f1']} | {ref['fp']} |"])
    else:
        lines.extend([
            f"The saved pipeline scored all {m['rows']:,} chronological IEEE-CIS test payments "
            f"at the validation F1 threshold of {m['threshold']}. This is a separate batch evaluation.",
            "", "| Metric | Result |", "|---|---:|",
        ])
        for field in ("roc_auc", "pr_auc", "precision", "recall", "f1", "false_positive_rate",
                      "tp", "fp", "fn", "tn", "total_cost_inr"):
            lines.append(f"| {field} | {m[field]:,.6f} |" if field not in
                         ("tp", "fp", "fn", "tn", "total_cost_inr") else f"| {field} | {m[field]:,.0f} |")
        lines.extend(["", f"Modeled costs assume INR {m['cost_missed_fraud_inr']:,.2f} per missed fraud "
                      f"and INR {m['cost_false_block_inr']:,.2f} per false alert."])
    lines.extend(["", "## Reproduce", "",
                  "Run from the backend directory with the original IEEE-CIS CSV files for full evaluation. "
                  "Use `--smoke` for synthetic timing only. The CLI writes JSON and Markdown to the output directory.",
                  "", "```sh", report["command"], "```", ""])
    return "\n".join(lines)


def run_benchmark(n_rows=100, rates=None, mode="in-memory", workers=1, docs_path=None,
                  json_path=None, data_dir=None, rows_override=None, smoke=False,
                  bootstrap_servers="localhost:29092", test_frame=None):
    rates = [100, 500, 1000] if rates is None else rates
    if n_rows < 1 or workers < 1 or not rates or any(rate <= 0 for rate in rates):
        raise ValueError("Rows, workers and rates must be positive")
    if mode not in ("kafka", "in-memory") or (mode == "kafka" and workers != 1):
        raise ValueError("Use in-memory or single-worker kafka mode")
    svc = get_inference_service()
    metrics = reference = None
    directory = Path(settings.model_path)
    if not directory.exists():
        directory = BACKEND_DIR / "app/ml/saved"
    if smoke:
        saved = validate_bundle(directory)
        if saved["model_version"] != svc.MODEL_VERSION:
            raise ValueError("Reference and serving versions differ")
        reference = {k: saved[k] for k in ("roc_auc", "pr_auc", "precision", "recall", "f1", "fp")}
    if rows_override is not None or smoke:
        rows = synthetic_rows(n_rows) if rows_override is None else rows_override
        sample = "synthetic" if rows_override is None else "custom"
    else:
        if test_frame is None:
            df, splits = prepare_dataset(data_dir)
            test_frame = df.iloc[splits["test_idx"]]
            del df
        metrics = evaluate_holdout(test_frame, directory)
        if metrics["model_version"] != svc.MODEL_VERSION:
            raise ValueError("Evaluation and serving versions differ")
        rows = replay_rows(test_frame, n_rows)
        sample = "latest IEEE-CIS test"
    if not rows:
        raise ValueError("No events")
    rows = [{k: v for k, v in row.items() if k not in ("isFraud", "label", "is_fraud")} for row in rows]
    scoring = FraudScoringOperator(inference_service=svc)
    decision = DecisionOperator()
    warmup = FeatureEnrichmentOperator(use_redis=False)
    for row in rows[:10]:
        _score_single_event(dict(row), warmup, scoring, decision)
    results = []
    for rate in rates:
        enrichment = FeatureEnrichmentOperator(use_redis=False)
        if mode == "kafka":
            tier = _run_rate_live_kafka(rows, rate, bootstrap_servers, "detexa.transactions.benchmark",
                                        enrichment, scoring, decision)
        else:
            tier = _run_rate_in_memory(rows, rate, enrichment, scoring, decision, workers)
        results.append(tier)
    command = (f"python ../scripts/benchmark.py --mode {mode} --workers {workers} "
               f"--n {len(rows)} --rates " + " ".join(map(str, rates)) + (" --smoke" if smoke else ""))
    payload = dict(timestamp=datetime.now(timezone.utc).isoformat(), model_version=svc.MODEL_VERSION,
                   mode=mode, workers=workers, n_rows=len(rows), sample=sample, machine_specs=get_machine_specs(),
                   results=results, fraud_metrics=metrics, command=command,
                   complete=all(t["successful_count"] == len(rows) and not t["error_count"]
                                and not t["final_consumer_lag"] for t in results))
    if reference:
        payload["saved_reference"] = reference
    base = REPO_ROOT / "tmp/benchmark"
    for path, content in [(docs_path or base / "benchmarks.md", render_benchmarks_markdown(payload)),
                          (json_path or base / "benchmarks.json", json.dumps(payload, indent=2, allow_nan=False))]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--rates", type=int, nargs="+", default=[100, 500, 1000])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mode", choices=["in-memory", "kafka"], default="in-memory")
    parser.add_argument("--bootstrap-servers", default="localhost:29092")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "tmp/benchmark")
    args = parser.parse_args()
    result = run_benchmark(n_rows=args.n, rates=args.rates, mode=args.mode, workers=args.workers,
                           data_dir=args.data_dir, smoke=args.smoke, bootstrap_servers=args.bootstrap_servers,
                           docs_path=args.output_dir / "benchmarks.md", json_path=args.output_dir / "benchmarks.json")
    print(render_benchmarks_markdown(result))
    if not result["complete"]:
        raise SystemExit("Replay incomplete or scoring errors detected")


if __name__ == "__main__":
    main()
