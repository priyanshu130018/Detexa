"""
scripts/audit_shap_accuracy.py
─────────────────────────────────────────────────────────────────────────────
TreeSHAP additivity & single-row latency audit on 1,000 held-out IEEE-CIS rows.
"""

import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.pipelines.data_preprocessor import (
    IeeeCisDatasetLoader,
    compute_causal_card_velocity,
    split_by_transaction_dt,
)


def audit_shap():
    print("=" * 65)
    print("    TREE-SHAP ACCURACY & ADDITIVITY AUDIT (1,000 IEEE-CIS ROWS)")
    print("=" * 65)

    saved_dir = BACKEND_DIR / "app" / "ml" / "saved"
    pipeline = joblib.load(saved_dir / "banking_fraud_pipeline.pkl")
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    booster = clf.get_booster()
    feature_names = list(preprocessor.get_feature_names_out())

    df = IeeeCisDatasetLoader.load_dataset()
    splits = split_by_transaction_dt(df)
    vel_df = compute_causal_card_velocity(df)
    overlap = [c for c in vel_df.columns if c in df.columns]
    if overlap:
        df = df.drop(columns=overlap)
    df = pd.concat([df, vel_df], axis=1)

    sample_df = df.iloc[splits["test_idx"][:1000]].copy()
    X_trans = preprocessor.transform(sample_df)
    dmat = xgb.DMatrix(X_trans, feature_names=feature_names)

    t0 = time.perf_counter()
    native_contribs = booster.predict(dmat, pred_contribs=True)
    batch_sec = time.perf_counter() - t0
    margin_preds = booster.predict(dmat, output_margin=True)

    shap_values_matrix = native_contribs[:, :-1]
    bias_term = native_contribs[0, -1]
    reconstructed_margin = np.sum(shap_values_matrix, axis=1) + bias_term
    residuals = np.abs(margin_preds - reconstructed_margin)
    max_residual = float(np.max(residuals))
    mean_residual = float(np.mean(residuals))

    assert max_residual < 1e-4, f"SHAP additivity violation: max_residual={max_residual}"
    print(f"Batch 1,000 TreeSHAP in {batch_sec:.3f}s | max_residual={max_residual:.2e} (PASS)")

    _ = booster.predict(xgb.DMatrix(X_trans[:1], feature_names=feature_names), pred_contribs=True)
    latencies = []
    for i in range(len(sample_df)):
        row_dmat = xgb.DMatrix(X_trans[i : i + 1], feature_names=feature_names)
        ts = time.perf_counter()
        _ = booster.predict(row_dmat, pred_contribs=True)
        latencies.append((time.perf_counter() - ts) * 1000.0)

    mean_abs_shap = np.mean(np.abs(shap_values_matrix), axis=0)
    top_idx = np.argsort(mean_abs_shap)[::-1][:10]
    top_drivers = [
        {"rank": r, "feature": feature_names[idx], "mean_abs_shap": round(float(mean_abs_shap[idx]), 5)}
        for r, idx in enumerate(top_idx, 1)
    ]

    report = {
        "status": "PASS",
        "dataset": "IEEE-CIS held-out test sample",
        "sample_size": len(sample_df),
        "additivity_validation": {
            "max_residual": max_residual,
            "mean_residual": mean_residual,
            "verified": max_residual < 1e-4,
        },
        "latency_benchmark": {
            "p50_ms": round(float(np.percentile(latencies, 50)), 4),
            "p95_ms": round(float(np.percentile(latencies, 95)), 4),
            "p99_ms": round(float(np.percentile(latencies, 99)), 4),
            "mean_ms": round(float(np.mean(latencies)), 4),
        },
        "top_drivers": top_drivers,
    }
    out_file = saved_dir / "shap_audit_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved TreeSHAP audit report -> {out_file}")


if __name__ == "__main__":
    audit_shap()
