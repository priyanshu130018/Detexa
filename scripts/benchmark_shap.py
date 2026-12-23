"""Sustained single-consumer replay. No database, broker or Redis I/O."""
import argparse
from concurrent.futures import wait
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark import (
    DecisionOperator, FeatureEnrichmentOperator, FraudScoringOperator,
    get_inference_service, prepare_dataset, replay_rows,
)
from app.ml.inference.shap_jobs import shap_executor


def run(rows, rate, seconds, deferred):
    """Measure from both scheduled arrival and actual start, including overload."""
    count = rate * seconds
    enrichment = FeatureEnrichmentOperator(use_redis=False)
    scorer = FraudScoringOperator(inference_service=get_inference_service())
    decisions = DecisionOperator()
    outputs, timings, response = [], [], []
    explanations = [None] * count
    ready = [None] * count
    futures = []
    inline = 0

    def deliver(index, scheduled, drivers):
        explanations[index] = drivers
        ready[index] = (perf_counter() - scheduled) * 1000

    start = perf_counter()
    for i in range(count):
        scheduled = start + i / rate
        delay = scheduled - perf_counter()
        if delay > 0:
            sleep(delay)
        begin = perf_counter()
        row = dict(rows[i % len(rows)])
        row["transaction_ref"] = f"SHAP-{i}"
        # Give each repeated window its own event day and idempotency keys.
        row["TransactionDT"] += (i // len(rows)) * 86400
        event = enrichment.process_event(row)
        tasks = []
        score, drivers = scorer.score(event, defer_shap=tasks.append if deferred else None)
        decision = decisions.evaluate(event, score)
        if deferred:
            callback = partial(deliver, i, scheduled)
            future = shap_executor.submit(tasks[0], callback)
            if future is None:
                inline += 1
                shap_executor.run(tasks[0], callback)
            else:
                futures.append(future)
        else:
            deliver(i, scheduled, drivers)
        end = perf_counter()
        timings.append(1000 * (end - begin))
        response.append(1000 * (end - scheduled))
        outputs.append((score, decision))
    elapsed = end - start
    if futures:
        _, pending = wait(futures, timeout=120)
        if pending or not all(f.result() for f in futures):
            raise RuntimeError("Explanation queue failed to drain cleanly")
    if any(not drivers for drivers in explanations):
        raise RuntimeError("Missing explanations")

    def percentiles(samples):
        return {f"p{p}": round(float(np.percentile(samples, p)), 3) for p in (50, 95, 99)}

    metrics = dict(events=count, completed_explanations=len(explanations), inline_fallbacks=inline,
                   decision_tps=round(count / elapsed, 2), decision_work_ms=percentiles(timings),
                   decision_from_arrival_ms=percentiles(response), explanation_from_arrival_ms=percentiles(ready),
                   drain_ms=round(max(0, perf_counter() - start - elapsed) * 1000, 2))
    return outputs, explanations, metrics


def compare(rows, rate, seconds):
    if rate <= 0 or seconds <= 0 or not rows:
        raise ValueError("Expected events and positive rate and duration")
    run(rows, 10, 1, False)
    run(rows, 10, 1, True)
    before, sync_drivers, sync = run(rows, rate, seconds, False)
    after, async_drivers, deferred = run(rows, rate, seconds, True)
    if before != after or sync_drivers != async_drivers:
        raise RuntimeError("Scores, decisions, reasons or explanations changed")
    return dict(model_version=get_inference_service().MODEL_VERSION, offered_tps=rate,
                offered_seconds=seconds, distinct_source_rows=len(rows), parity=True,
                synchronous=sync, asynchronous=deferred)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=int, default=60)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    frame, splits = prepare_dataset(args.data_dir)
    events = replay_rows(frame.iloc[splits["test_idx"]], min(args.rate * args.seconds, len(splits["test_idx"])))
    del frame
    print(json.dumps(compare(events, args.rate, args.seconds), indent=2))
