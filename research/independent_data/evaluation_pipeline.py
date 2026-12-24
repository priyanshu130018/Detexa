"""Leakage-safe chronological evaluation pipeline for independent fraud datasets.

Enforces Detexa's strict acceptance criteria:
- ROC-AUC >= 0.85
- PR-AUC >= 0.40
- Precision >= 0.60
- Recall >= 0.85
- FNR <= 0.15
- F1 >= 0.65

All six criteria must pass simultaneously on the untouched holdout test split,
using preprocessing, Platt calibration, and decision thresholds fitted ONLY on
training/validation splits.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ACCEPTANCE_CRITERIA = {
    "roc_auc_min": 0.85,
    "pr_auc_min": 0.40,
    "precision_min": 0.60,
    "recall_min": 0.85,
    "fnr_max": 0.15,
    "f1_min": 0.65,
}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-6) -> Tuple[float, float]:
    clipped = np.clip(raw_probs.astype(np.float64), eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logits, y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt_calibrator(raw_probs: np.ndarray, coef: float, intercept: float, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(raw_probs.astype(np.float64), eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped))
    z = np.clip(coef * logits + intercept, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def select_validation_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> Dict[str, Any]:
    """Select decision threshold strictly on Validation; inspect Recall@P60 and Prec@R75/85."""
    prec, rec, thr = precision_recall_curve(y_val, val_probs)
    p_t, r_t = prec[:-1], rec[:-1]
    f1_t = np.where((p_t + r_t) > 0, 2.0 * p_t * r_t / (p_t + r_t), 0.0)

    # Prefer a threshold meeting Precision>=0.60 & Recall>=0.85 & F1>=0.65 if one exists
    gate_mask = (p_t >= 0.60) & (r_t >= 0.85) & (f1_t >= 0.65)
    if np.any(gate_mask):
        cand_idx = np.flatnonzero(gate_mask)
        best_idx = int(cand_idx[np.argmax(f1_t[cand_idx])])
        policy = "max_f1_satisfying_full_acceptance_gate"
    else:
        best_idx = int(np.argmax(f1_t))
        policy = "max_f1_fallback_no_threshold_meets_gate"

    def _prec_at_rec(target_r: float) -> Optional[float]:
        m = r_t >= target_r
        return float(np.max(p_t[m])) if np.any(m) else None

    m_p60 = p_t >= 0.60
    rec_at_p60 = float(np.max(r_t[m_p60])) if np.any(m_p60) else None

    return {
        "selected_threshold": float(thr[best_idx]),
        "selection_policy": policy,
        "val_meets_gate": bool(np.any(gate_mask)),
        "val_best_f1": float(f1_t[best_idx]),
        "val_precision_at_selected": float(p_t[best_idx]),
        "val_recall_at_selected": float(r_t[best_idx]),
        "val_prec_at_rec_75": _prec_at_rec(0.75),
        "val_prec_at_rec_85": _prec_at_rec(0.85),
        "val_rec_at_prec_60": rec_at_p60,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute all Detexa metrics, curves, calibration, and strict 6-check acceptance gate."""
    has_both = len(np.unique(y_true)) == 2
    preds = (probs >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    false_alerts_per_fraud = float(fp / tp) if tp > 0 else None

    roc_auc = float(roc_auc_score(y_true, probs)) if has_both else None
    pr_auc = float(average_precision_score(y_true, probs)) if has_both else None
    brier = float(brier_score_loss(y_true, probs))
    ll = float(log_loss(y_true, np.clip(probs, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
    ece = compute_ece(y_true, probs)

    prec_at_rec_75 = prec_at_rec_85 = rec_at_prec_60 = None
    pr_curve_summary = roc_curve_summary = None
    if has_both:
        p, r, _ = precision_recall_curve(y_true, probs)
        p_t, r_t = p[:-1], r[:-1]
        if np.any(r_t >= 0.75):
            prec_at_rec_75 = float(np.max(p_t[r_t >= 0.75]))
        if np.any(r_t >= 0.85):
            prec_at_rec_85 = float(np.max(p_t[r_t >= 0.85]))
        if np.any(p_t >= 0.60):
            rec_at_prec_60 = float(np.max(r_t[p_t >= 0.60]))
        fpr_arr, tpr_arr, _ = roc_curve(y_true, probs)
        pr_curve_summary = {"n_points": int(len(p))}
        roc_curve_summary = {"n_points": int(len(fpr_arr))}

    checks = {
        "ROC-AUC >= 0.85": bool(roc_auc is not None and roc_auc >= ACCEPTANCE_CRITERIA["roc_auc_min"]),
        "PR-AUC >= 0.40": bool(pr_auc is not None and pr_auc >= ACCEPTANCE_CRITERIA["pr_auc_min"]),
        "Precision >= 0.60": bool(precision >= ACCEPTANCE_CRITERIA["precision_min"]),
        "Recall >= 0.85": bool(recall >= ACCEPTANCE_CRITERIA["recall_min"]),
        "FNR <= 0.15": bool(fnr <= ACCEPTANCE_CRITERIA["fnr_max"]),
        "F1 >= 0.65": bool(f1 >= ACCEPTANCE_CRITERIA["f1_min"]),
    }

    return {
        "rows": int(len(y_true)),
        "fraud_count": int(y_true.sum()),
        "fraud_prevalence": float(y_true.mean()) if len(y_true) > 0 else 0.0,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fnr": fnr,
        "fpr": fpr,
        "false_alerts_per_detected_fraud": false_alerts_per_fraud,
        "brier_score": brier,
        "log_loss": ll,
        "ece": ece,
        "prec_at_rec_75": prec_at_rec_75,
        "prec_at_rec_85": prec_at_rec_85,
        "rec_at_prec_60": rec_at_prec_60,
        "threshold": float(threshold),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "pr_curve_summary": pr_curve_summary,
        "roc_curve_summary": roc_curve_summary,
        "acceptance_gate": {
            "overall_passed": all(checks.values()),
            "checks": checks,
        },
    }


def evaluate_segments(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    tx_types: Optional[pd.Series] = None,
    amounts: Optional[pd.Series] = None,
    prior_counts: Optional[pd.Series] = None,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate metrics across transaction type, amount band, and entity history segments."""
    segments: Dict[str, Dict[str, Any]] = {}
    if tx_types is not None:
        for val in sorted(tx_types.astype(str).unique()):
            m = (tx_types.astype(str) == val).to_numpy()
            if m.sum() > 0:
                segments[f"type_{val}"] = evaluate_predictions(y_true[m], probs[m], threshold)

    if amounts is not None:
        amt_arr = amounts.to_numpy(dtype=np.float64)
        for name, m in [
            ("amt_le_50", amt_arr <= 50.0),
            ("amt_50_to_250", (amt_arr > 50.0) & (amt_arr <= 250.0)),
            ("amt_gt_250", amt_arr > 250.0),
        ]:
            if m.sum() > 0:
                segments[name] = evaluate_predictions(y_true[m], probs[m], threshold)

    if prior_counts is not None:
        cnt_arr = prior_counts.to_numpy(dtype=np.float64)
        for name, m in [
            ("entity_unseen", cnt_arr == 0.0),
            ("entity_seen", cnt_arr > 0.0),
        ]:
            if m.sum() > 0:
                segments[name] = evaluate_predictions(y_true[m], probs[m], threshold)

    return segments


def run_leakage_safe_xgb_benchmark(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    test_meta: Optional[pd.DataFrame] = None,
    xgb_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train XGBoost strictly on Train, calibrate/threshold on Val, evaluate once on Test."""
    # Drop all-NaN columns fitted strictly on Train
    usable_cols = [c for c in X_train.columns if not X_train[c].isna().all()]
    if not usable_cols:
        raise ValueError("No non-empty features available in X_train.")

    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "n_estimators": 300,
        "early_stopping_rounds": 30,
        "max_depth": 6,
        "min_child_weight": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "random_state": 42,
    }
    if xgb_params:
        params.update(xgb_params)

    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train[usable_cols].to_numpy(dtype=np.float32),
        y_train,
        eval_set=[(X_val[usable_cols].to_numpy(dtype=np.float32), y_val)],
        verbose=False,
    )

    val_raw = model.predict_proba(X_val[usable_cols].to_numpy(dtype=np.float32))[:, 1]
    coef, intercept = fit_platt_calibrator(val_raw, y_val)
    val_cal = apply_platt_calibrator(val_raw, coef, intercept)
    thr_info = select_validation_threshold(y_val, val_cal)
    selected_thr = thr_info["selected_threshold"]

    test_raw = model.predict_proba(X_test[usable_cols].to_numpy(dtype=np.float32))[:, 1]
    test_cal = apply_platt_calibrator(test_raw, coef, intercept)

    val_metrics = evaluate_predictions(y_val, val_cal, selected_thr)
    test_metrics = evaluate_predictions(y_test, test_cal, selected_thr)

    seg_metrics = {}
    if test_meta is not None:
        seg_metrics = evaluate_segments(
            y_test,
            test_cal,
            selected_thr,
            tx_types=test_meta["ProductCD"] if "ProductCD" in test_meta.columns else None,
            amounts=test_meta["TransactionAmt"] if "TransactionAmt" in test_meta.columns else None,
            prior_counts=X_test["cust_txn_count_prior"] if "cust_txn_count_prior" in X_test.columns else None,
        )

    return {
        "usable_feature_count": len(usable_cols),
        "usable_features": usable_cols,
        "platt_params": {"coef": coef, "intercept": intercept},
        "threshold_selection": thr_info,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_segments": seg_metrics,
    }
