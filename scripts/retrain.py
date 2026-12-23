"""Train an IEEE-CIS challenger from reviewed alerts. Evaluation is the default."""
from __future__ import annotations

import argparse
from copy import deepcopy

import xgboost as xgb
import filecmp
from datetime import timezone
import json
from pathlib import Path
import shutil
import tempfile
import os
from uuid import uuid4
import sys
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.core.model_release import ARTIFACTS, active_directory, release_directory, validate_bundle
from app.ml.thresholding import compute_cost_optimal_threshold
from app.db.models import AlertFeedback, FraudAlert, Transaction
from app.features.shared_features import convert_inr_to_usd, extract_ieee_cis_raw_fields, build_runtime_causal_features
from app.ml.pipelines.data_preprocessor import (
    IeeeCisDatasetLoader,
    compute_causal_card_velocity,
    split_by_transaction_dt,
)
from app.ml.pipelines.training_pipeline import IeeeCisTrainingPipeline, _select_best_f1_threshold


def load_analyst_feedback_records(
    db: Optional[Session] = None,
    database_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Fetch analyst feedback records (`confirmed_fraud` | `false_positive`) from PostgreSQL.
    """
    owns_session = db is None
    if owns_session:
        db_uri = database_url or settings.database_url
        kwargs: Dict[str, Any] = {}
        if db_uri.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        engine = create_engine(db_uri, **kwargs)
        session_cls = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        session = session_cls()
    else:
        session = db

    records: List[Dict[str, Any]] = []
    try:
        rows = (
            session.query(AlertFeedback, FraudAlert, Transaction)
            .join(FraudAlert, AlertFeedback.alert_id == FraudAlert.id)
            .join(Transaction, AlertFeedback.transaction_id == Transaction.id)
            .order_by(AlertFeedback.created_at.asc(), AlertFeedback.id.asc())
            .all()
        )
        for fb, alert, txn in rows:
            if fb.label not in ("confirmed_fraud", "false_positive"):
                continue
            binary_label = 1 if fb.label == "confirmed_fraud" else 0
            rec: Dict[str, Any] = {
                "feedback_id": str(fb.id),
                "alert_id": str(fb.alert_id),
                "analyst_id": str(fb.analyst_id) if fb.analyst_id else None,
                "feedback_label": fb.label,
                "isFraud": binary_label,
                "created_at": fb.created_at.isoformat() if fb.created_at else None,
            }
            if txn is not None:
                timestamp = txn.timestamp
                if timestamp and timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=timezone.utc)
                amt_inr = float(txn.transaction_amount if txn.transaction_amount is not None else (txn.amount or 0.0))
                currency = str(txn.currency or "INR").upper()
                tx_amt = convert_inr_to_usd(amt_inr) if currency == "INR" else amt_inr
                rec.update({
                    "transaction_ref": txn.transaction_ref,
                    "customer_id": txn.customer_id or (str(txn.user_id) if txn.user_id else None),
                    "TransactionAmt": tx_amt,
                    "transaction_amount": amt_inr,
                    "currency": currency,
                    "transaction_type": txn.transaction_type,
                    "channel": txn.channel,
                    "merchant_category": txn.merchant_category or txn.category,
                    "state": txn.state,
                    "transaction_hour": txn.transaction_hour,
                    "timestamp": timestamp.timestamp() if timestamp else None,
                })
            records.append(rec)
    finally:
        if owns_session:
            session.close()
            engine.dispose()

    return records


def replay_update(df, splits, champion):
    """Evaluate a bounded warm start with historical train alerts as simulated reviews."""
    report = validate_bundle(champion)
    current = joblib.load(champion / ARTIFACTS[0])
    model = deepcopy(current)
    classifier = model.named_steps["classifier"]
    threshold = report["optimal_threshold"]
    train = df.iloc[splits["train_idx"]]
    scores = np.concatenate([
        current.predict_proba(train.iloc[batch])[:, 1]
        for batch in np.array_split(np.arange(len(train)), 10)
    ])
    reviewed = scores >= threshold
    labels = train.isFraud.to_numpy()
    if not reviewed.any():
        raise ValueError("No training alerts for replay")
    # Include a random background sample so the update also sees ordinary payments.
    selected = np.flatnonzero(reviewed | (np.random.default_rng(42).random(len(train)) < .08))
    pre = current.named_steps["preprocessor"]
    matrix = xgb.DMatrix(
        pre.transform(train.iloc[selected]), label=labels[selected],
        weight=1.0 + reviewed[selected], feature_names=list(pre.get_feature_names_out()), nthread=2,
    )
    params = dict(max_depth=4, eta=.03, objective="binary:logistic", tree_method="hist",
                  nthread=2, scale_pos_weight=3, seed=42)
    classifier._Booster = xgb.train(params, matrix, num_boost_round=10, xgb_model=classifier.get_booster())
    classifier._Booster.set_attr(best_iteration=None, best_score=None)
    val = df.iloc[splits["val_late_idx"]]
    cutoff, _ = _select_best_f1_threshold(val.isFraud, model.predict_proba(val)[:, 1])
    test = df.iloc[splits["test_idx"]]
    x, y = test.drop(columns=["isFraud"]), test.isFraud.to_numpy()
    a = evaluate_pipeline_on_test(current, x, y, threshold)
    b = evaluate_pipeline_on_test(model, x, y, cutoff)
    return dict(replay=True, dry_run=True, promoted=False, would_promote=False,
                reason="Replay cannot authorize promotion", ranking_check=should_promote_candidate(a, b),
                train_rows=len(selected), confirmed_fraud=int(labels[reviewed].sum()),
                false_positive=int((labels[reviewed] == 0).sum()), test_rows=len(test),
                current_model_test_metrics=a, candidate_model_test_metrics=b)


def prepare_dataset(data_dir):
    df = IeeeCisDatasetLoader.load_dataset(data_dir=data_dir)
    splits = split_by_transaction_dt(df)
    velocity = compute_causal_card_velocity(df)
    return pd.concat([df.drop(columns=velocity.columns, errors="ignore"), velocity], axis=1), splits


def merge_feedback_into_dataset(df, splits, feedback_records):
    """Apply the last verdict per reference. Freeze all validation and test rows."""
    merged = df.copy()
    train = set(splits["train_idx"])
    test = set(splits["test_idx"])
    lookup = {str(int(v)): i for i, v in enumerate(df.TransactionID)}
    latest = {}
    for rec in feedback_records:
        ref = str(rec.get("transaction_ref") or "").strip().removeprefix("IEEE-")
        if ref and rec.get("isFraud") in (0, 1):
            latest[ref] = rec
    next_id = int(df.TransactionID.max()) + 1
    extra, reviewed = [], []
    summary = dict(total_feedback_records=len(feedback_records), skipped_test_overlap=0,
                   skipped_validation_overlap=0, overridden_existing_rows=0,
                   confirmed_fraud=0, false_positive=0, appended_to_train_rows=0)
    for ref, rec in latest.items():
        i = lookup.get(ref)
        label = int(rec["isFraud"])
        if i is not None:
            if i not in train:
                key = "skipped_test_overlap" if i in test else "skipped_validation_overlap"
                summary[key] += 1
                continue
            merged.iat[i, merged.columns.get_loc("isFraud")] = label
            summary["overridden_existing_rows"] += 1
        else:
            amount = float(rec.get("TransactionAmt") or 0)
            if not np.isfinite(amount) or amount <= 0 or rec.get("currency", "USD") not in ("USD", "INR"):
                continue
            i = len(df) + len(extra)
            row = extract_ieee_cis_raw_fields(rec)
            row.update(TransactionID=next_id + len(extra),
                       TransactionAmt=amount, isFraud=label)
            row.update(build_runtime_causal_features(rec))
            extra.append(row)
        reviewed.append(i)
        summary["confirmed_fraud" if label else "false_positive"] += 1
    updated = dict(splits)
    if extra:
        merged = pd.concat([merged, pd.DataFrame(extra).reindex(columns=df.columns)], ignore_index=True)
        updated["train_idx"] = np.r_[splits["train_idx"], np.arange(len(df), len(merged))]
        summary["appended_to_train_rows"] = len(extra)
    updated["reviewed_idx"] = np.asarray(reviewed, dtype=int)
    return merged, updated, summary


def train_candidate(df, splits, records, output, version):
    merged, updated, summary = merge_feedback_into_dataset(df, splits, records)
    if not len(updated["reviewed_idx"]):
        raise ValueError("No eligible reviewed transactions")
    # Give each reviewed example one extra vote without duplicating rows in OOF encoding.
    weights = 1.0 + np.isin(updated["train_idx"], updated["reviewed_idx"]).astype(np.float32)
    trainer = IeeeCisTrainingPipeline(output_dir=str(output), model_version=version)
    trainer.train_and_evaluate(merged, updated, sample_weight=weights)
    trainer.save_artifacts()
    return summary


def evaluate_pipeline_on_test(pipeline, df_test, y_test, threshold):
    """Rescore the same holdout using each model's validation-selected threshold."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid decision threshold")
    probs = pipeline.predict_proba(df_test)[:, 1].astype(np.float64)
    preds = probs >= threshold
    _, metrics, _ = compute_cost_optimal_threshold(y_test, probs, thresholds=[threshold])
    metrics.update(
        roc_auc=float(roc_auc_score(y_test, probs)),
        pr_auc=float(average_precision_score(y_test, probs)),
        f1=float(f1_score(y_test, preds, zero_division=0)),
        precision=float(precision_score(y_test, preds, zero_division=0)),
        recall=float(recall_score(y_test, preds, zero_division=0)),
        false_positive_rate=metrics["fp"] / (metrics["fp"] + metrics["tn"]),
    )
    return metrics


def should_promote_candidate(current, candidate):
    for key in ("roc_auc", "pr_auc", "recall", "false_positive_rate", "total_cost_inr"):
        for metrics in (current, candidate):
            v = metrics.get(key)
            if v is None or not np.isfinite(v) or v < 0 or (key != "total_cost_inr" and v > 1):
                return False, f"Invalid or absent {key}"
        if key in ("false_positive_rate", "total_cost_inr"):
            if candidate[key] > current[key]:
                return False, f"Higher {key}"
        elif candidate[key] < current[key]:
            return False, f"Lower {key}"
    if not any(candidate[k] > current[k] for k in ("roc_auc", "pr_auc")):
        return False, "No ranking improvement"
    return True, "Ranking improved without recall, false positive or cost regression"


def compare_bundles(current, candidate, df, splits):
    test = df.iloc[splits["test_idx"]]
    y = test.isFraud.to_numpy()
    features = test.drop(columns=["isFraud"])
    results = []
    for directory in (current, candidate):
        report = validate_bundle(directory)
        pipeline = joblib.load(directory / ARTIFACTS[0])
        names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
        metadata = json.loads((directory / "feature_metadata.json").read_text(encoding="utf-8"))
        if names != metadata["feature_names"]:
            raise ValueError("Serialized feature order disagrees with metadata")
        joblib.load(directory / ARTIFACTS[1])
        results.append(evaluate_pipeline_on_test(pipeline, features, y, report["optimal_threshold"]))
    return results


def switch_release(root, expected, candidate=None):
    """Publish via one atomic pointer replacement. No candidate means rollback."""
    releases = root / ".releases"
    releases.mkdir(exist_ok=True)
    lock = releases / "publish.lock"
    pointer = releases / "active.json"
    with lock.open("x"):
        pass
    try:
        if active_directory(root) != expected:
            raise RuntimeError("Champion changed during evaluation")
        previous = "original" if expected == root else expected.name
        validate_bundle(expected)
        if candidate is None:
            if not pointer.exists():
                raise ValueError("No previous model release")
            name = json.loads(pointer.read_text(encoding="utf-8"))["previous"]
        else:
            validate_bundle(candidate)
            name = uuid4().hex
            destination = release_directory(root, name)
            destination.mkdir()
            for filename in ARTIFACTS:
                shutil.copy2(candidate / filename, destination / filename)
                if not filecmp.cmp(candidate / filename, destination / filename, shallow=False):
                    raise OSError(f"Release copy failed verification: {filename}")
            if (root / "behavior_pipeline.pkl").is_file():
                shutil.copy2(root / "behavior_pipeline.pkl", destination)
        validate_bundle(release_directory(root, name))
        with tempfile.NamedTemporaryFile(mode="w", dir=releases, delete=False, encoding="utf-8") as f:
            json.dump({"active": name, "previous": previous}, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, pointer)
        return name
    finally:
        lock.unlink()


def run_retrain(data_dir=None, saved_dir=None, database_url=None, dry_run=True, replay=False):
    root = Path(saved_dir or BACKEND_DIR / "app/ml/saved").resolve()
    champion = active_directory(root)
    validate_bundle(champion)
    if replay and not dry_run:
        raise ValueError("Replayed feedback cannot authorize promotion")
    records = [] if replay else load_analyst_feedback_records(database_url=database_url)
    if not replay and not records:
        raise ValueError("No linked analyst feedback available")
    df, splits = prepare_dataset(data_dir)
    if replay:
        return replay_update(df, splits, champion)
    version = "feedback-" + uuid4().hex[:16]
    with tempfile.TemporaryDirectory(prefix="detexa-") as temp:
        candidate = Path(temp)
        merge = train_candidate(df, splits, records, candidate, version)
        current, challenger = compare_bundles(champion, candidate, df, splits)
        eligible, reason = should_promote_candidate(current, challenger)
        if not (merge["confirmed_fraud"] and merge["false_positive"]):
            eligible, reason = False, "Promotion requires real feedback of both classes"
        release = None
        if eligible and not dry_run:
            release = switch_release(root, champion, candidate)
        return dict(candidate_version=version, replay=replay, dry_run=dry_run,
                    merge_summary=merge, test_rows=len(splits["test_idx"]),
                    current_model_test_metrics=current, candidate_model_test_metrics=challenger,
                    would_promote=eligible, reason=reason, promoted=release is not None, release=release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--saved-dir", type=Path, default=BACKEND_DIR / "app/ml/saved")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="Simulate reviews on training rows only")
    mode.add_argument("--dry-run", action="store_true", help="Evaluate only (default)")
    mode.add_argument("--promote", action="store_true", help="Publish only if all gates pass")
    mode.add_argument("--rollback", action="store_true", help="Restore the previous release on restart")
    args = parser.parse_args()
    root = args.saved_dir.resolve()
    if args.rollback:
        result = {"restored": switch_release(root, active_directory(root))}
    else:
        result = run_retrain(args.data_dir, root, dry_run=not args.promote, replay=args.replay)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
