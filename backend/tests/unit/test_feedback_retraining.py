"""Feedback ingestion, evaluation gates and immutable release switching."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import pandas as pd
import pytest

from app.db.models import AlertFeedback, AlertStatus, FraudAlert, RiskLevel, Transaction

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts import retrain as retrain_script


@pytest.mark.unit
def test_retrain_merge_and_promotion_logic(db_session, test_user):
    # 1. Verify feedback loading from PostgreSQL/SQLite
    txn = Transaction(
        id=uuid.uuid4(),
        user_id=test_user.id,
        transaction_ref="TXN-FB-MERGE-1",
        amount=8350.0,
        transaction_amount=8350.0,
        currency="INR",
        fraud_score=0.62,
        risk_level=RiskLevel.MEDIUM,
        is_fraud=False,
        timestamp=datetime.now(timezone.utc),
    )
    db_session.add(txn)
    db_session.flush()

    alert = FraudAlert(
        id=uuid.uuid4(),
        user_id=test_user.id,
        transaction_id=txn.id,
        alert_type="credit_fraud",
        risk_level=RiskLevel.MEDIUM,
        score=0.62,
        description="Test alert",
        status=AlertStatus.OPEN,
        created_at=datetime.now(timezone.utc),
    )
    db_session.add(alert)
    db_session.flush()

    fb = AlertFeedback(
        id=uuid.uuid4(),
        alert_id=alert.id,
        transaction_id=txn.id,
        analyst_id=test_user.id,
        label="confirmed_fraud",
        created_at=datetime.now(timezone.utc),
    )
    db_session.add(fb)
    db_session.commit()

    records = retrain_script.load_analyst_feedback_records(db=db_session)
    assert len(records) == 1
    assert records[0]["isFraud"] == 1
    assert records[0]["transaction_ref"] == "TXN-FB-MERGE-1"

    # 2. Verify merge_feedback_into_dataset keeps test_idx untouched
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3, 4, 5, 6],
        "TransactionDT": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        "TransactionAmt": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "card1": [1001, 1002, 1003, 1004, 1005, 1006],
        "isFraud": np.array([0, 0, 0, 0, 0, 1], dtype=np.int8),
    })
    splits = {
        "train_idx": np.array([0, 1, 2]),
        "val_idx": np.array([3]),
        "val_early_idx": np.array([3]),
        "val_late_idx": np.array([3]),
        "test_idx": np.array([4, 5]),
    }
    feedback = [
        {"transaction_ref": "2", "isFraud": 1, "TransactionAmt": 20.0},      # overrides train row idx 1
        {"transaction_ref": "6", "isFraud": 0, "TransactionAmt": 60.0},      # test row -> skipped
        {"transaction_ref": "NEW-99", "isFraud": 1, "TransactionAmt": 100.0},  # appended to train
    ]
    merged_df, updated_splits, summary = retrain_script.merge_feedback_into_dataset(df, splits, feedback)
    assert summary["overridden_existing_rows"] == 1
    assert summary["skipped_test_overlap"] == 1
    assert summary["appended_to_train_rows"] == 1
    assert merged_df.loc[1, "isFraud"] == 1
    assert merged_df.loc[5, "isFraud"] == 1  # untouched in test split
    assert np.array_equal(updated_splits["test_idx"], np.array([4, 5]))
    assert len(updated_splits["train_idx"]) == 4


    # Corrections replace earlier verdicts. Validation payments cannot be relabeled.
    corrected = feedback + [
        {"transaction_ref": "IEEE-2", "isFraud": 0},
        {"transaction_ref": "4", "isFraud": 1},
        {"transaction_ref": "NEW-99", "isFraud": 0, "TransactionAmt": 100},
    ]
    merged, updated, summary = retrain_script.merge_feedback_into_dataset(df, splits, corrected)
    assert summary["false_positive"] == 2 and summary["confirmed_fraud"] == 0
    assert summary["skipped_validation_overlap"] == 1
    assert len(merged) == 7 and merged.isFraud.iloc[6] == 0
    assert list(updated["reviewed_idx"]) == [1, 6]
    pd.testing.assert_frame_equal(merged.iloc[3:6], df.iloc[3:6], check_dtype=False)


METRICS = dict(roc_auc=.89, pr_auc=.51, recall=.5, false_positive_rate=.02, total_cost_inr=100)


@pytest.mark.parametrize("update", [
    {"pr_auc": .50}, {"recall": .49}, {"roc_auc": np.nan}, {"total_cost_inr": 101},
    {"false_positive_rate": .021}, {"roc_auc": .89},
])
def test_gate_rejects_regression_or_tie(update):
    candidate = {**METRICS, "roc_auc": .90, **update}
    assert not retrain_script.should_promote_candidate(METRICS, candidate)[0]
    assert not retrain_script.should_promote_candidate(METRICS, {})[0]


def make_bundle(path, version):
    path.mkdir(exist_ok=True)
    for filename in retrain_script.ARTIFACTS:
        (path / filename).write_text(json.dumps(dict(
            version=version, model_version=version, feature_names=["amt"],
            expected_feature_names=["amt"], optimal_threshold=.5,
        )))
    return path


def test_publish_rollback_and_failed_publication(tmp_path, monkeypatch):
    root = make_bundle(tmp_path / "saved", "current")
    candidate = make_bundle(tmp_path / "candidate", "next")
    assert retrain_script.should_promote_candidate(METRICS, dict(METRICS, pr_auc=.52))[0]
    retrain_script.switch_release(root, root, candidate)
    active = retrain_script.active_directory(root)
    assert retrain_script.validate_bundle(active)["model_version"] == "next"
    assert retrain_script.validate_bundle(root)["model_version"] == "current"
    with pytest.raises(RuntimeError):
        retrain_script.switch_release(root, root, candidate)
    retrain_script.switch_release(root, active)
    assert retrain_script.active_directory(root) == root

    def fail(*args):
        raise OSError("simulated pointer failure")

    monkeypatch.setattr(retrain_script.os, "replace", fail)
    with pytest.raises(OSError):
        retrain_script.switch_release(root, root, candidate)
    assert retrain_script.active_directory(root) == root
    (candidate / "drift_baseline.json").write_text("{}")
    with pytest.raises(ValueError):
        retrain_script.switch_release(root, root, candidate)
    assert retrain_script.active_directory(root) == root


def test_replay_never_publishes(tmp_path):
    root = make_bundle(tmp_path / "saved", "current")
    with pytest.raises(ValueError, match="Replayed"):
        retrain_script.run_retrain(saved_dir=root, dry_run=False, replay=True)
    assert retrain_script.active_directory(root) == root


@pytest.mark.parametrize("dry_run,real_negatives,expected", [
    (True, 1, False), (False, 0, False), (False, 1, True),
])
def test_end_to_end_gate(tmp_path, monkeypatch, dry_run, real_negatives, expected):
    root = make_bundle(tmp_path / "saved", "current")
    monkeypatch.setattr(retrain_script, "load_analyst_feedback_records", lambda **kwargs: [{}])
    monkeypatch.setattr(retrain_script, "prepare_dataset", lambda _: (None, {"test_idx": [0, 1]}))

    def fake_training(df, splits, records, destination, version):
        make_bundle(destination, version)
        return {"confirmed_fraud": 2, "false_positive": real_negatives}

    monkeypatch.setattr(retrain_script, "train_candidate", fake_training)
    monkeypatch.setattr(retrain_script, "compare_bundles",
                        lambda *args: (METRICS, dict(METRICS, pr_auc=.54)))
    report = retrain_script.run_retrain(saved_dir=root, dry_run=dry_run)
    assert report["promoted"] is expected
    assert (retrain_script.active_directory(root) != root) is expected


def test_no_feedback_or_database_failure_cannot_publish(tmp_path, monkeypatch):
    root = make_bundle(tmp_path / "saved", "current")
    monkeypatch.setattr(retrain_script, "load_analyst_feedback_records", lambda **kwargs: [])
    with pytest.raises(ValueError, match="No linked"):
        retrain_script.run_retrain(saved_dir=root, dry_run=False)

    def offline(**kwargs):
        raise RuntimeError("DB unavailable")

    monkeypatch.setattr(retrain_script, "load_analyst_feedback_records", offline)
    with pytest.raises(RuntimeError, match="DB unavailable"):
        retrain_script.run_retrain(saved_dir=root, dry_run=False)
    assert retrain_script.active_directory(root) == root
