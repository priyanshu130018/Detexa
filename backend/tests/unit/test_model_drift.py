"""Drift monitoring and authenticated API tests."""
from datetime import datetime, timezone
import uuid

import numpy as np
import pytest

from app.db.models import DecisionType, FraudPrediction, RiskLevel, Transaction
from app.ml.drift import (
    build_drift_baseline,
    classify_psi,
    compute_distribution_spec,
    compute_live_drift_report,
    compute_psi_against_spec,
    save_drift_baseline,
)
@pytest.mark.unit
def test_psi_stable_vs_drifted_and_missing_handling():
    rng = np.random.default_rng(123)
    train_vals = rng.normal(loc=100.0, scale=15.0, size=5000)
    spec = compute_distribution_spec(train_vals, n_bins=10)

    # Identical distribution -> PSI ~ 0
    same_res = compute_psi_against_spec(train_vals, spec)
    assert same_res["psi"] == pytest.approx(0.0, abs=1e-5)
    assert same_res["status"] == "stable"

    # Strongly shifted distribution -> significant drift
    shifted_vals = rng.normal(loc=160.0, scale=20.0, size=2000)
    shift_res = compute_psi_against_spec(shifted_vals, spec)
    assert shift_res["psi"] >= 0.25
    assert shift_res["status"] == "significant_drift"

    # Sparse NaN handling
    sparse_train = np.where(rng.random(1000) < 0.3, np.nan, rng.uniform(0, 10, 1000))
    sparse_spec = compute_distribution_spec(sparse_train, n_bins=10)
    all_nan_actual = np.full(100, np.nan)
    nan_res = compute_psi_against_spec(all_nan_actual, sparse_spec)
    assert nan_res["psi"] is not None and nan_res["psi"] >= 0.25
    assert nan_res["actual_missing_rate"] == pytest.approx(1.0)
    assert classify_psi(0.05) == "stable"
    assert classify_psi(0.15) == "moderate_drift"
    assert classify_psi(0.30) == "significant_drift"


@pytest.mark.unit
def test_compute_live_drift_report_from_db(db_session, test_user, tmp_path):
    # Create synthetic baseline for 10 features + score
    rng = np.random.default_rng(9)
    feat_names = [f"V{i}" for i in range(1, 11)] + ["TransactionAmt", "transaction_hour"]
    X_train = rng.normal(0.0, 1.0, size=(500, len(feat_names)))
    train_scores = rng.beta(1.0, 10.0, size=500)

    baseline = build_drift_baseline(
        X_train=X_train,
        feature_names=feat_names,
        train_scores=train_scores,
        booster=None,
        model_version="3.0.0-test",
        top_k=10,
        include_payment_features=True,
    )
    baseline_path = save_drift_baseline(baseline, tmp_path)

    # Empty DB -> no_data
    empty_report = compute_live_drift_report(db_session, limit=10000, baseline_path=baseline_path)
    assert empty_report["scored_transactions_count"] == 0
    assert empty_report["overall_status"] == "no_data"
    assert len(empty_report["feature_drift"]) == 12

    # Insert 40 scored transactions
    for i in range(40):
        txn = Transaction(
            id=uuid.uuid4(),
            user_id=test_user.id,
            transaction_ref=f"TXN-DRIFT-{i}",
            amount=500.0 + i * 25.0,
            transaction_amount=500.0 + i * 25.0,
            currency="INR",
            fraud_score=0.05 + (i % 5) * 0.02,
            risk_level=RiskLevel.LOW,
            is_fraud=False,
            timestamp=datetime.now(timezone.utc),
        )
        db_session.add(txn)
        db_session.flush()
        pred = FraudPrediction(
            id=uuid.uuid4(),
            transaction_id=txn.id,
            endpoint="/api/v1/predict/transaction",
            fraud_score=txn.fraud_score,
            risk_level=RiskLevel.LOW,
            is_fraud=False,
            decision=DecisionType.ALLOW,
            latency_ms=1.5,
            model_version="3.0.0-test",
            created_at=datetime.now(timezone.utc),
        )
        db_session.add(pred)
    db_session.commit()

    report = compute_live_drift_report(db_session, limit=10000, baseline_path=baseline_path)
    assert report["scored_transactions_count"] == 40
    assert report["score_drift"]["psi"] is not None
    assert len(report["feature_drift"]) == 12
    assert report["overall_status"] in ("stable", "moderate_drift", "significant_drift")
    by_name = {row["feature"]: row for row in report["feature_drift"]}
    assert by_name["V1"]["status"] == "no_data"
    assert by_name["TransactionAmt"]["status"] == "significant_drift"
    assert report["score_drift"]["status"] == "significant_drift"
    assert compute_live_drift_report(db_session, 5, baseline_path)["scored_transactions_count"] == 5
    pred.model_version = "other"
    db_session.commit()
    assert compute_live_drift_report(db_session, 50, baseline_path)["scored_transactions_count"] == 39


@pytest.mark.unit
@pytest.mark.parametrize("base,shift", [
    ([0] * 100, [1] * 100),
    ([1] * 100, [0] * 100),
    ([0] * 99 + [1], [1] * 100),
    ([0.000000001, 0.000000002] * 50, [0.9] * 100),
])
def test_discrete_and_small_values(base, shift):
    spec = compute_distribution_spec(base)
    assert compute_psi_against_spec(base, spec)["psi"] == 0
    assert compute_psi_against_spec(shift, spec)["status"] == "significant_drift"


def test_system_drift_endpoint(client, auth_headers, test_user, db_session):
    url = "/api/v1/system/drift"
    assert client.get(url).status_code in (401, 403)
    response = client.get(url, headers=auth_headers, params={"window_size": 50000})
    assert response.status_code == 200
    assert response.json()["window_size"] == 10000
    assert response.json()["overall_status"] == "no_data"
    test_user.is_admin = False
    db_session.commit()
    assert client.get(url, headers=auth_headers).status_code == 403


def test_bad_baseline_is_unavailable(db_session, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"features": []}')
    assert compute_live_drift_report(db_session, baseline_path=path)["overall_status"] == "no_baseline"
