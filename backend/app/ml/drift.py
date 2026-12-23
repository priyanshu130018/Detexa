"""
app/ml/drift.py
─────────────────────────────────────────────────────────────────────────────
Population Stability Index (PSI) drift monitoring for Detexa.

Computes PSI between the IEEE-CIS training baseline (`drift_baseline.json`) and
the latest up to 10,000 scored transactions in PostgreSQL for:
  1. Model score distribution (`fraud_score`)
  2. Observable payment amount and timing features

The baseline also includes the top ten features by total gain for offline
comparisons. Features absent from stored transactions are marked no_data.

PSI thresholds:
  - PSI < 0.10        -> stable
  - 0.10 <= PSI < 0.25 -> moderate_drift
  - PSI >= 0.25       -> significant_drift
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.logging import logger
from app.core.model_metrics import _locate_saved_artifact
from app.db.models import FraudPrediction, Transaction
from app.features.shared_features import (
    compute_monetary_temporal_features,
    convert_inr_to_usd,
    extract_hour_of_day,
)

PSI_STABLE_MAX = 0.10
PSI_MODERATE_MAX = 0.25
DEFAULT_DRIFT_WINDOW = 10000


def classify_psi(psi: Optional[float]) -> str:
    if psi is None:
        return "no_data"
    if psi >= PSI_MODERATE_MAX:
        return "significant_drift"
    if psi >= PSI_STABLE_MAX:
        return "moderate_drift"
    return "stable"


def compute_distribution_spec(values: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    """
    Build a compact JSON-serializable baseline histogram specification from a
    1D training array (including explicit missing-value proportion).
    """
    arr = np.asarray(values, dtype=np.float64)
    total = int(len(arr))
    if total == 0:
        return {
            "count": 0,
            "cutoffs": [],
            "expected_proportions": [1.0, 0.0],
            "mean": None,
            "std": None,
            "missing_rate": 0.0,
        }

    nan_mask = ~np.isfinite(arr)
    missing_count = int(np.sum(nan_mask))
    missing_rate = float(missing_count / total)
    finite = arr[~nan_mask]

    if len(finite) == 0:
        return {
            "count": total,
            "cutoffs": [],
            "expected_proportions": [0.0, 1.0],
            "mean": None,
            "std": None,
            "missing_rate": 1.0,
        }

    # Include the maximum as a boundary for sparse binary columns. A
    # constant needs its own bin to detect shifts in either direction.
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, n_bins + 1)))
    if len(edges) == 1:
        cutoffs = [float(edges[0]), float(np.nextafter(edges[0], np.inf))]
    elif len(edges) == 2:
        cutoffs = [float(edges[1])]
    else:
        cutoffs = edges[1:-1].tolist()
    numeric_counts, _ = np.histogram(finite, bins=[-np.inf, *cutoffs, np.inf])

    all_counts = np.append(numeric_counts, float(missing_count))
    expected_props = (all_counts / float(total)).tolist()

    return {
        "count": total,
        "cutoffs": cutoffs,
        "expected_proportions": [round(float(p), 8) for p in expected_props],
        "mean": round(float(np.mean(finite)), 6),
        "std": round(float(np.std(finite)), 6),
        "missing_rate": round(missing_rate, 6),
    }


def compute_psi_against_spec(
    actual_values: np.ndarray,
    spec: Dict[str, Any],
    eps: float = 1e-6,
) -> Dict[str, Any]:
    """
    Compute PSI between `actual_values` and a saved `compute_distribution_spec` dict.
    """
    arr = np.asarray(actual_values, dtype=np.float64)
    total = int(len(arr))
    if total == 0:
        return {
            "psi": None,
            "status": "no_data",
            "actual_mean": None,
            "actual_missing_rate": None,
            "bin_comparison": [],
        }

    expected_raw = np.asarray(spec.get("expected_proportions", [1.0, 0.0]), dtype=np.float64)
    cutoffs = spec.get("cutoffs", [])

    nan_mask = ~np.isfinite(arr)
    missing_count = int(np.sum(nan_mask))
    missing_rate = float(missing_count / total)
    finite = arr[~nan_mask]

    if len(expected_raw) == 2 and len(cutoffs) == 0:
        numeric_counts = np.array([len(finite)], dtype=np.float64)
    else:
        full_edges = np.concatenate(([-np.inf], np.asarray(cutoffs, dtype=np.float64), [np.inf]))
        if len(finite) > 0:
            numeric_counts, _ = np.histogram(finite, bins=full_edges)
            numeric_counts = numeric_counts.astype(np.float64)
        else:
            numeric_counts = np.zeros(len(full_edges) - 1, dtype=np.float64)

    actual_counts = np.append(numeric_counts, float(missing_count))
    actual_raw = actual_counts / float(total)

    if len(actual_raw) != len(expected_raw):
        raise ValueError("Histogram proportions do not match bin count")

    exp_smooth = np.where(expected_raw > 0, expected_raw, eps)
    act_smooth = np.where(actual_raw > 0, actual_raw, eps)
    exp_smooth = exp_smooth / np.sum(exp_smooth)
    act_smooth = act_smooth / np.sum(act_smooth)

    psi_terms = (act_smooth - exp_smooth) * np.log(act_smooth / exp_smooth)
    psi_val = float(np.sum(psi_terms))
    psi_rounded = round(max(0.0, psi_val), 6)

    n_numeric_bins = len(expected_raw) - 1
    bin_comparison: List[Dict[str, Any]] = []
    for idx in range(n_numeric_bins):
        low = "-inf" if idx == 0 else str(round(float(cutoffs[idx - 1]), 4))
        high = "+inf" if idx == n_numeric_bins - 1 else str(round(float(cutoffs[idx]), 4))
        bin_comparison.append({
            "bin": f"[{low}, {high})",
            "expected_pct": round(float(expected_raw[idx]) * 100.0, 2),
            "actual_pct": round(float(actual_raw[idx]) * 100.0, 2),
            "psi_contribution": round(float(psi_terms[idx]), 6),
        })
    if len(expected_raw) > n_numeric_bins:
        bin_comparison.append({
            "bin": "missing",
            "expected_pct": round(float(expected_raw[-1]) * 100.0, 2),
            "actual_pct": round(float(actual_raw[-1]) * 100.0, 2),
            "psi_contribution": round(float(psi_terms[-1]), 6),
        })

    return {
        "psi": psi_rounded,
        "status": classify_psi(psi_rounded),
        "actual_mean": round(float(np.mean(finite)), 6) if len(finite) > 0 else None,
        "actual_missing_rate": round(missing_rate, 6),
        "bin_comparison": bin_comparison,
    }


def select_top_features(
    feature_names: Sequence[str],
    booster: Optional[Any] = None,
    top_k: int = 10,
) -> List[Tuple[str, float]]:
    """
    Select top-K features by XGBoost total_gain importance (falling back to order).
    """
    if booster is not None and hasattr(booster, "get_score"):
        try:
            scores = booster.get_score(importance_type="total_gain")
            if scores:
                ranked = sorted(scores.items(), key=lambda x: float(x[1]), reverse=True)
                valid = [(k, float(v)) for k, v in ranked if k in feature_names]
                if valid:
                    return valid[:top_k]
        except Exception as exc:
            logger.debug(f"Could not rank features from booster: {exc}")

    return [(name, 0.0) for name in list(feature_names)[:top_k]]


def build_drift_baseline(
    X_train: np.ndarray,
    feature_names: Sequence[str],
    train_scores: np.ndarray,
    booster: Optional[Any] = None,
    model_version: str = "3.0.0-ieee-cis",
    top_k: int = 10,
    include_payment_features: bool = False,
) -> Dict[str, Any]:
    """
    Build the train baseline specification (`drift_baseline.json`) for:
      - score distribution
      - top-10 features
    """
    feat_list = list(feature_names)
    name_to_idx = {name: idx for idx, name in enumerate(feat_list)}
    top_features = select_top_features(feat_list, booster=booster, top_k=top_k)

    # Monitor observable payment patterns even when gain ranks them below the top K.
    monitored = list(top_features)
    for name in ("TransactionAmt", "transaction_hour", "is_night_txn", "amt_cents"):
        if include_payment_features and name in name_to_idx and name not in dict(top_features):
            monitored.append((name, None))

    feature_specs: List[Dict[str, Any]] = []
    for rank, (feat_name, importance) in enumerate(monitored, start=1):
        col_idx = name_to_idx.get(feat_name)
        if col_idx is None:
            continue
        spec = compute_distribution_spec(X_train[:, col_idx], n_bins=10)
        feature_specs.append({
            "rank": rank,
            "feature": feat_name,
            "importance": round(float(importance), 4) if importance is not None else None,
            "spec": spec,
        })

    score_spec = compute_distribution_spec(train_scores, n_bins=10)

    return {
        "model_version": model_version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "train_row_count": int(len(train_scores)),
        "top_k": len(top_features),
        "score_distribution": score_spec,
        "features": feature_specs,
    }


def save_drift_baseline(baseline: Dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "drift_baseline.json"
    out_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    return out_path


def load_drift_baseline(baseline_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = baseline_path or _locate_saved_artifact("drift_baseline.json")
    if path is None or not path.exists():
        return None
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
        if not baseline["model_version"] or not baseline["train_row_count"]:
            return None
        specs = [baseline["score_distribution"]]
        for entry in baseline["features"]:
            if not entry["feature"] or not entry["rank"]:
                return None
            specs.append(entry["spec"])
        for spec in specs:
            edges = np.asarray(spec["cutoffs"], dtype=float)
            props = np.asarray(spec["expected_proportions"], dtype=float)
            if (edges.ndim != 1 or props.shape != (edges.size + 2,)
                    or not np.isfinite(edges).all() or not (np.diff(edges) > 0).all()
                    or not (props >= 0).all() or not np.isclose(props.sum(), 1)):
                return None
        return baseline
    except Exception as exc:
        logger.warning(f"Failed to parse drift_baseline.json ({path}): {exc}")
        return None


def _transaction_features(txn: Transaction) -> Dict[str, float]:
    """Only reconstruct observable inputs. Never synthesize history or identity."""
    amount = txn.transaction_amount if txn.transaction_amount is not None else txn.amount
    currency = (txn.currency or "").upper()
    if currency == "INR":
        amount = convert_inr_to_usd(float(amount))
    elif currency != "USD":
        amount = np.nan
    ts = txn.timestamp
    if ts is not None and ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    hour = extract_hour_of_day({"transaction_hour": txn.transaction_hour},
                               timestamp=ts.timestamp() if ts else None)
    values = compute_monetary_temporal_features(amount, hour)
    if ts is None and txn.transaction_hour is None:
        for key in ("transaction_hour", "hour_sin", "hour_cos", "is_night_txn"):
            values[key] = np.nan
    return values


def compute_live_drift_report(
    db: Session,
    limit: int = DEFAULT_DRIFT_WINDOW,
    baseline_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Compute PSI per monitored feature and for the score distribution between
    training baseline and the latest `limit` (10K) scored transactions.
    """
    limit = min(max(limit, 1), DEFAULT_DRIFT_WINDOW)
    baseline = load_drift_baseline(baseline_path)
    if baseline is None:
        return {
            "window_size": limit,
            "scored_transactions_count": 0,
            "sufficient_sample": False,
            "baseline_train_count": 0,
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "model_version": "unknown",
            "overall_status": "no_baseline",
            "score_drift": {"psi": None, "status": "no_baseline", "train_mean": None, "actual_mean": None},
            "feature_drift": [],
            "thresholds": {"stable_max": PSI_STABLE_MAX, "moderate_max": PSI_MODERATE_MAX},
        }

    records = (
        db.query(FraudPrediction, Transaction)
        .outerjoin(Transaction, FraudPrediction.transaction_id == Transaction.id)
        .filter(FraudPrediction.model_version == baseline["model_version"])
        .order_by(FraudPrediction.created_at.desc(), FraudPrediction.id.desc())
        .limit(limit)
        .all()
    )

    scored_count = len(records)
    score_spec = baseline.get("score_distribution", {})
    feature_entries = baseline.get("features", [])

    if scored_count == 0:
        return {
            "window_size": limit,
            "scored_transactions_count": 0,
            "sufficient_sample": False,
            "baseline_train_count": int(baseline.get("train_row_count", 0)),
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "model_version": baseline.get("model_version", "unknown"),
            "overall_status": "no_data",
            "sufficient_sample": False,
            "score_drift": {
                "psi": None,
                "status": "no_data",
                "train_mean": score_spec.get("mean"),
                "actual_mean": None,
                "bin_comparison": [],
            },
            "feature_drift": [
                {
                    "rank": entry["rank"],
                    "feature": entry["feature"],
                    "importance": entry.get("importance"),
                    "psi": None,
                    "status": "no_data",
                    "train_mean": entry["spec"].get("mean"),
                    "actual_mean": None,
                    "train_missing_rate": entry["spec"].get("missing_rate"),
                    "actual_missing_rate": None,
                }
                for entry in feature_entries
            ],
            "thresholds": {"stable_max": PSI_STABLE_MAX, "moderate_max": PSI_MODERATE_MAX},
        }

    scores = np.array([float(pred.fraud_score) for pred, _ in records], dtype=np.float64)
    score_psi_res = compute_psi_against_spec(scores, score_spec)
    score_drift = {
        "psi": score_psi_res["psi"],
        "status": score_psi_res["status"],
        "train_mean": score_spec.get("mean"),
        "actual_mean": score_psi_res["actual_mean"],
        "bin_comparison": score_psi_res["bin_comparison"],
    }

    df_txns = pd.DataFrame([_transaction_features(txn) for _, txn in records if txn is not None])

    feature_drift: List[Dict[str, Any]] = []
    statuses: List[str] = [score_drift["status"]]

    for entry in feature_entries:
        fname = entry["feature"]
        fspec = entry["spec"]
        col_vals: Optional[np.ndarray] = None

        if fname in df_txns.columns:
            col_vals = df_txns[fname].to_numpy(dtype=np.float32)

        if col_vals is not None:
            psi_res = compute_psi_against_spec(col_vals, fspec)
            statuses.append(psi_res["status"])
            feature_drift.append({
                "rank": entry["rank"],
                "feature": fname,
                "importance": entry.get("importance"),
                "psi": psi_res["psi"],
                "status": psi_res["status"],
                "train_mean": fspec.get("mean"),
                "actual_mean": psi_res["actual_mean"],
                "train_missing_rate": fspec.get("missing_rate"),
                "actual_missing_rate": psi_res["actual_missing_rate"],
            })
        else:
            feature_drift.append({
                "rank": entry["rank"],
                "feature": fname,
                "importance": entry.get("importance"),
                "psi": None,
                "status": "no_data",
                "train_mean": fspec.get("mean"),
                "actual_mean": None,
                "train_missing_rate": fspec.get("missing_rate"),
                "actual_missing_rate": None,
            })

    if "significant_drift" in statuses:
        overall_status = "significant_drift"
    elif "moderate_drift" in statuses:
        overall_status = "moderate_drift"
    elif "stable" in statuses:
        overall_status = "stable"
    else:
        overall_status = "no_data"

    return {
        "window_size": limit,
        "scored_transactions_count": scored_count,
        "linked_transaction_count": len(df_txns),
        "baseline_train_count": int(baseline.get("train_row_count", 0)),
        "computed_at": datetime.now(timezone.utc).isoformat(),
        "model_version": baseline.get("model_version", "unknown"),
        "overall_status": overall_status,
        "sufficient_sample": scored_count >= 30,
        "score_drift": score_drift,
        "feature_drift": feature_drift,
        "thresholds": {"stable_max": PSI_STABLE_MAX, "moderate_max": PSI_MODERATE_MAX},
    }
