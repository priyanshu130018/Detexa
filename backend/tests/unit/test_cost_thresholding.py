"""
Unit tests for cost-based threshold optimization and three-tier classification.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from app.core.config import settings
from app.decision import get_decision_engine
from app.ml.thresholding import (
    classify_three_tier,
    compute_cost_optimal_threshold,
    compute_three_tier_thresholds,
)


@pytest.mark.unit
def test_cost_config_values_exist_and_positive():
    assert hasattr(settings, "cost_missed_fraud_inr")
    assert hasattr(settings, "cost_false_block_inr")
    assert settings.cost_missed_fraud_inr > 0
    assert settings.cost_false_block_inr > 0


@pytest.mark.unit
def test_compute_cost_optimal_threshold_minimizes_total_cost():
    # Well-separated scores: legit around 0.05-0.25, fraud around 0.20-0.95
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 900 + [1] * 100, dtype=np.int8)
    probs = np.concatenate([
        rng.uniform(0.01, 0.25, size=900),
        rng.uniform(0.18, 0.98, size=100),
    ])

    c_fn = 15000.0
    c_fp = 500.0
    opt_thr, stats, _ = compute_cost_optimal_threshold(
        y_true, probs, cost_missed_fraud_inr=c_fn, cost_false_block_inr=c_fp
    )

    assert 0.0 < opt_thr < 1.0
    expected_cost = stats["fn"] * c_fn + stats["fp"] * c_fp
    assert stats["total_cost_inr"] == pytest.approx(expected_cost, rel=1e-5)

    # Confirm opt_thr achieves <= cost than arbitrary 0.50 and 0.90 thresholds
    for alt_thr in (0.50, 0.90):
        preds = probs >= alt_thr
        alt_fn = int(np.sum((~preds) & (y_true == 1)))
        alt_fp = int(np.sum(preds & (y_true == 0)))
        alt_cost = alt_fn * c_fn + alt_fp * c_fp
        assert stats["total_cost_inr"] <= alt_cost


@pytest.mark.unit
def test_three_tier_thresholds_and_classification():
    rng = np.random.default_rng(7)
    y_true = np.array([0] * 500 + [1] * 50, dtype=np.int8)
    probs = np.concatenate([
        rng.uniform(0.01, 0.30, size=500),
        rng.uniform(0.15, 0.95, size=50),
    ])

    summary = compute_three_tier_thresholds(
        y_true,
        probs,
        cost_missed_fraud_inr=15000.0,
        cost_false_block_inr=500.0,
        val_f1_threshold=0.40,
    )

    assert 0.0 < summary.step_up_otp_threshold < summary.block_threshold <= 1.0
    assert set(summary.tiers.keys()) == {"approve", "step_up_otp", "block"}
    assert summary.tiers["approve"]["label"] == "approve"
    assert summary.tiers["step_up_otp"]["label"] == "step-up OTP"
    assert summary.tiers["block"]["label"] == "block"

    assert classify_three_tier(0.01, summary.step_up_otp_threshold, summary.block_threshold) == "approve"
    mid = (summary.step_up_otp_threshold + summary.block_threshold) / 2.0
    assert classify_three_tier(mid, summary.step_up_otp_threshold, summary.block_threshold) == "step-up OTP"
    assert classify_three_tier(0.99, summary.step_up_otp_threshold, summary.block_threshold) == "block"

    # Decision engine helper delegates cleanly
    engine = get_decision_engine()
    assert engine.evaluate_cost_tier(0.001) == "approve"
    assert engine.evaluate_cost_tier(0.999) == "block"


@pytest.mark.unit
def test_evaluation_results_contains_cost_based_thresholds():
    eval_path = Path(__file__).resolve().parents[2] / "app" / "ml" / "saved" / "evaluation_results.json"
    if not eval_path.exists():
        pytest.skip("evaluation_results.json not present")
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    if "cost_based_thresholds" in data:
        cbt = data["cost_based_thresholds"]
        assert "cost_missed_fraud_inr" in cbt
        assert "cost_false_block_inr" in cbt
        assert "step_up_otp_threshold" in cbt
        assert "block_threshold" in cbt
        assert cbt["step_up_otp_threshold"] < cbt["block_threshold"]


@pytest.mark.unit
def test_exact_cutoff_survives_json_and_adjacent_scores():
    high = float(np.nextafter(0.2, 1.0))
    summary = compute_three_tier_thresholds([0, 1], [0.2, high], 10, 1, 0.8)
    saved = json.loads(json.dumps(summary.to_dict()))
    assert saved["cost_optimal_threshold"] == high
    assert saved["min_validation_cost_inr"] == 0
    assert classify_three_tier(high, high, 0.8) == "step-up OTP"
    assert classify_three_tier(0.8, high, 0.8) == "block"


@pytest.mark.unit
def test_ties_and_cost_sensitivity():
    labels, scores = [0, 1], [1, 1]
    cutoff, stats, _ = compute_cost_optimal_threshold(labels, scores, 0.15, 0.15)
    assert cutoff > 1 and stats["fp"] == 0 and stats["missed_fraud_cost_inr"] == 0.15
    cutoff, stats, _ = compute_cost_optimal_threshold(labels, scores, 0.16, 0.15)
    assert cutoff == 1 and stats["tp"] == 1 and stats["false_positive_cost_inr"] == 0.15
    assert compute_cost_optimal_threshold(labels, scores, 0, 0)[1]["total_cost_inr"] == 0


@pytest.mark.unit
@pytest.mark.parametrize("labels,scores,cost", [
    ([], [], 1), ([0], [], 1), ([0.5], [0], 1), ([256], [0], 1),
    ([1], [np.nan], 1), ([1], [1.1], 1), ([1], [0], -1),
    ([0], [0], np.inf), ([1], [0], 0.001),
])
def test_invalid_inputs(labels, scores, cost):
    with pytest.raises(ValueError):
        compute_three_tier_thresholds(labels, scores, cost, 1)


@pytest.mark.unit
def test_holdout_uses_frozen_validation_cutoff():
    from app.ml.thresholding import evaluate_fixed_thresholds

    policy = compute_three_tier_thresholds([0, 1], [0.1, 0.2], 15000, 500, 0.7)
    report = evaluate_fixed_thresholds([1, 0, 1], [0.1, 0.2, 0.5], policy.to_dict(), 0.7)
    assert report["cost"]["total_cost_inr"] == 15500
    assert report["f1"]["total_cost_inr"] == 30000
