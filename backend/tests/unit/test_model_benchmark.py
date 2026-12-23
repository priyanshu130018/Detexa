"""Tests for operator timing, holdout evaluation and report integrity."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import benchmark as benchmark_script


@pytest.mark.unit
def test_benchmark_script_in_memory_and_docs_generation(tmp_path):
    synthetic_rows = [
        {
            "TransactionID": 500000 + i,
            "TransactionDT": 13200000.0 + i * 10.0,
            "TransactionAmt": 50.0 + (i % 10) * 15.0,
            "ProductCD": "W",
            "card1": 10000 + (i % 5),
            "card2": 321.0,
            "card4": "visa",
            "card6": "debit",
            "transaction_ref": f"BENCH-SYN-{i}",
            "amount": 50.0 + (i % 10) * 15.0,
        }
        for i in range(15)
    ]

    docs_out = tmp_path / "benchmarks.md"
    json_out = tmp_path / "kafka_bench.json"

    report = benchmark_script.run_benchmark(
        n_rows=15,
        rates=[100, 500, 1000],
        mode="in-memory",
        workers=1,
        docs_path=docs_out,
        json_path=json_out,
        rows_override=synthetic_rows,
    )

    assert report["mode"] == "in-memory"
    assert len(report["results"]) == 3
    for tier in report["results"]:
        assert tier["rows_replayed"] == 15
        assert tier["consumed_count"] == 15
        assert tier["error_count"] == 0
        assert tier["p50_ms"] > 0.0
        assert tier["p95_ms"] >= tier["p50_ms"]
        assert tier["p99_ms"] >= tier["p95_ms"]
        assert tier["throughput_tps"] > 0.0
        assert tier["max_consumer_lag"] >= 0

    assert docs_out.exists()
    md = docs_out.read_text(encoding="utf-8")
    assert "Machine Specifications" in md
    assert "| 100 |" in md
    assert "| 500 |" in md
    assert "| 1000 |" in md

    assert report["complete"]
    assert report["fraud_metrics"] is None
    assert json.loads(json_out.read_text(encoding="utf8")) == report
    for tier in report["results"]:
        assert tier["inference_p50_ms"] <= tier["inference_p95_ms"] <= tier["inference_p99_ms"]
        assert tier["inference_p95_ms"] <= tier["p95_ms"]
        assert tier["final_consumer_lag"] == 0


def test_failures_do_not_inflate_throughput():
    result = benchmark_script._summarize_tier(
        rate_tps=10, n_rows=4, latencies_ms=[2, 6], inference_ms=[1, 3],
        produced_count=4, consumed_count=3, max_lag=3, final_lag=1, error_count=1,
        total_elapsed=2, produce_elapsed=1, mode="in-memory",
    )
    assert result["throughput_tps"] == 1
    assert result["p50_ms"] == 4
    assert result["inference_p50_ms"] == 2


def test_holdout_metrics_never_include_label_in_features(tmp_path, monkeypatch):
    class Model:
        def predict_proba(self, frame):
            assert "isFraud" not in frame
            scores = np.array([.1, .5, .3, .9])
            return np.column_stack([1 - scores, scores])

    monkeypatch.setattr(benchmark_script.joblib, "load", lambda _: Model())
    monkeypatch.setattr(benchmark_script, "validate_bundle",
                        lambda _: {"model_version": "test", "optimal_threshold": .5})
    df = pd.DataFrame(dict(isFraud=[0, 0, 1, 1], TransactionID=range(4), TransactionAmt=[1., 2., 3., 4.]))
    metrics = benchmark_script.evaluate_holdout(df, tmp_path)
    assert metrics["tp"] == metrics["tn"] == metrics["fp"] == metrics["fn"] == 1
    assert metrics["precision"] == metrics["recall"] == metrics["f1"] == .5
    assert metrics["roc_auc"] == .75
    assert metrics["pr_auc"] == pytest.approx(5 / 6)
    assert metrics["total_cost_inr"] == metrics["cost_missed_fraud_inr"] + metrics["cost_false_block_inr"]
    rows = benchmark_script.replay_rows(df, 2)
    assert [row["TransactionID"] for row in rows] == [2, 3]
    assert all("isFraud" not in row for row in rows)
    with pytest.raises(ValueError):
        benchmark_script.replay_rows(df, 5)


@pytest.mark.parametrize("kwargs", [{"rates": []}, {"rates": [-1]}, {"workers": 0}, {"n_rows": 0}])
def test_invalid_load_configuration(kwargs):
    with pytest.raises(ValueError):
        benchmark_script.run_benchmark(**kwargs)


def test_worker_errors_mark_report_incomplete(tmp_path, monkeypatch):
    def fail_after_warmup(row, *args):
        if row["TransactionID"] == 11:
            raise ValueError("simulated scoring failure")
        return .001

    monkeypatch.setattr(benchmark_script, "_score_single_event", fail_after_warmup)
    result = benchmark_script.run_benchmark(
        n_rows=11, rates=[1000], workers=2, smoke=True,
        docs_path=tmp_path / "report.md", json_path=tmp_path / "report.json",
    )
    assert not result["complete"]
    assert result["results"][0]["successful_count"] == 10
    assert result["results"][0]["error_count"] == 1
