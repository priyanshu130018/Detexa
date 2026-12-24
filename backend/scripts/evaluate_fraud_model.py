"""
scripts/evaluate_fraud_model.py
─────────────────────────────────────────────────────────────────────────────
Standalone held-out Test evaluator for the Detexa IEEE-CIS pipeline
(XGBoost-only vs 0.8/0.2 XGBoost + Isolation Forest blend) and inference latency.
"""

import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.pipelines.data_preprocessor import (
    IeeeCisDatasetLoader,
    compute_causal_card_velocity,
    split_by_transaction_dt,
)


def _eval_block(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "threshold": float(threshold),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def evaluate_model():
    print("=" * 72)
    print("DETEXA IEEE-CIS FRAUD MODEL HELD-OUT EVALUATION AUDIT")
    print("=" * 72)

    df = IeeeCisDatasetLoader.load_dataset()
    splits = split_by_transaction_dt(df)
    vel_df = compute_causal_card_velocity(df)
    overlap = [c for c in vel_df.columns if c in df.columns]
    if overlap:
        df = df.drop(columns=overlap)
    df = pd.concat([df, vel_df], axis=1)

    test_df = df.iloc[splits["test_idx"]].copy()
    y_test = test_df["isFraud"].to_numpy(dtype=np.int8)

    saved_dir = BACKEND_DIR / "app" / "ml" / "saved"
    pipeline = joblib.load(saved_dir / "banking_fraud_pipeline.pkl")
    if_scorer = joblib.load(saved_dir / "ieee_cis_isolation_forest.joblib")

    threshold = 0.50
    eval_json = saved_dir / "evaluation_results.json"
    if eval_json.exists():
        with open(eval_json, "r", encoding="utf-8") as f:
            prev = json.load(f)
        xgb_thr = prev.get("xgboost_only", {}).get("threshold", threshold)
        blend_thr = prev.get("xgb_if_blend_80_20", {}).get("threshold", threshold)
    else:
        xgb_thr = threshold
        blend_thr = threshold

    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    t0 = time.perf_counter()
    X_test = preprocessor.transform(test_df)
    xgb_probs = clf.predict_proba(X_test)[:, 1].astype(np.float64)
    if_probs = if_scorer.predict_scores(X_test)
    blend_probs = 0.8 * xgb_probs + 0.2 * if_probs
    elapsed = time.perf_counter() - t0

    print(f"Held-out Test rows: {len(test_df):,} | Fraud: {int(y_test.sum()):,} ({y_test.mean():.4%})")
    print(f"Batch scoring completed in {elapsed:.2f}s ({len(test_df)/elapsed:,.0f} rows/sec)")
    print("XGBoost-only:", _eval_block(y_test, xgb_probs, xgb_thr))
    print("XGB + IF (0.8/0.2):", _eval_block(y_test, blend_probs, blend_thr))
    print("IF standalone ROC/PR:", round(float(roc_auc_score(y_test, if_probs)), 4), round(float(average_precision_score(y_test, if_probs)), 4))


if __name__ == "__main__":
    evaluate_model()
