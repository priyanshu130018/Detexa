"""No approximate attributions or score changes from batching and reuse."""
from unittest.mock import Mock

import numpy as np

from app.ml.inference.service import get_inference_service
from app.ml.inference.shap_jobs import ShapTask
from app.ml.inference.shap_reuse import ExplanationCache


def test_adjacent_values_threshold_and_missing_routes():
    service = get_inference_service()
    cache = ExplanationCache(service._booster)
    names = tuple(service._expected_feature_names)
    # Pick a boundary with room for distinct floats on both sides.
    index, cuts = next((i, t) for i, t in cache.cuts if len(t) >= 10)
    lower, upper = cuts[2:4]
    values = [np.nan, lower, np.nextafter(lower, upper), np.nextafter(upper, lower), upper]
    matrix = np.full((len(values), len(names)), np.nan, np.float32)
    matrix[:, index] = values
    task = ShapTask(service._booster, names, matrix)
    expected = task.compute_batch()
    first = cache.explain(task)
    assert first == expected
    assert (cache.hits, cache.misses) == (2, 3)
    first[0][0]["feature"] = "mutated"
    assert cache.explain(task) == expected
    assert cache.misses == 3


def test_scoring_snapshots_match_under_eviction():
    service = get_inference_service()
    cache = ExplanationCache(service._booster, capacity=2)
    rows = [(dict(transaction_amount=n, transaction_type="UPI", timestamp=1700000000),
             dict(prior_txn_count=i, prior_avg_amount=121.5), None)
            for i, n in enumerate((5, 5000, 2301, 1, 250, 80000))]
    scored = service.predict_deferred_batch(rows)
    tasks = [task for _, task in scored]
    task = ShapTask(service._booster, tasks[0].names, np.vstack([t.matrix for t in tasks]))
    assert cache.explain(task) == [t() for t in tasks]
    assert len(cache.entries) == 2
    assert cache.explain(task) == task.compute_batch()


def test_unsupported_model_and_model_switch_bypass_reuse():
    unsupported = Mock()
    unsupported.save_raw.return_value = b'{"learner":{"gradient_booster":{"name":"dart"}}}'
    cache = ExplanationCache(unsupported)
    task = Mock(booster=unsupported)
    assert cache.explain(task) is task.compute_batch.return_value
    task.compute_batch.assert_called_once()
    other = ExplanationCache(get_inference_service()._booster)
    assert other.explain(task) is task.compute_batch.return_value
    assert not other.entries


def test_encoding_plan_does_not_retain_fit_values():
    service = get_inference_service()
    pre = service._preprocessor
    columns = tuple(pre.feature_names_)
    plan = pre._encoding_plan(columns, tuple(pre.categorical_maps_))
    assert pre._encoding_plan(columns, tuple(pre.categorical_maps_)) is plan
    assert pre._encoding_plan(columns[::-1], tuple(pre.categorical_maps_)) is not plan
    assert pre._encoding_plan(("x", "x_te", "x_freq"), ()) == (
        {"x": 0}, [(1, "x", "target"), (2, "x", "freq")])
