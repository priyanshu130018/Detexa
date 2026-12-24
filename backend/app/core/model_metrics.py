"""
app/core/model_metrics.py
─────────────────────────────────────────────────────────────────────────────
Single authoritative loader for saved model evaluation metrics & feature
metadata (`evaluation_results.json` and `feature_metadata.json`).
Eliminates hardcoded placeholder metrics across services, seed scripts, and APIs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.config import settings
from app.core.logging import logger


def _locate_saved_artifact(filename: str) -> Optional[Path]:
    candidates = [
        Path(settings.model_path) / filename,
        Path(__file__).resolve().parents[1] / "ml" / "saved" / filename,
        Path("app/ml/saved") / filename,
        Path("backend/app/ml/saved") / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_evaluation_results() -> Dict[str, Any]:
    """Load `evaluation_results.json` produced by the IEEE-CIS training pipeline."""
    path = _locate_saved_artifact("evaluation_results.json")
    if path is None:
        logger.warning("evaluation_results.json not found in saved artifacts directory.")
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Failed to parse evaluation_results.json ({path}): {exc}")
        return {}


def load_feature_metadata() -> Dict[str, Any]:
    """Load `feature_metadata.json` describing trained model input features."""
    path = _locate_saved_artifact("feature_metadata.json")
    if path is None:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Failed to parse feature_metadata.json ({path}): {exc}")
        return {}


def build_model_metadata_payload() -> Dict[str, Any]:
    """
    Build normalized model registry metadata & metrics directly from
    `evaluation_results.json` and `feature_metadata.json`.
    """
    eval_data = load_evaluation_results()
    feat_meta = load_feature_metadata()

    tp = int(eval_data.get("tp", 0) or 0)
    tn = int(eval_data.get("tn", 0) or 0)
    fp = int(eval_data.get("fp", 0) or 0)
    fn = int(eval_data.get("fn", 0) or 0)
    total_cm = tp + tn + fp + fn
    accuracy = round((tp + tn) / total_cm, 4) if total_cm > 0 else None

    threshold = float(
        eval_data.get("optimal_threshold")
        or eval_data.get("threshold")
        or settings.fraud_threshold
    )

    metrics: Dict[str, Any] = {
        "roc_auc": eval_data.get("roc_auc"),
        "auc_roc": eval_data.get("roc_auc"),
        "pr_auc": eval_data.get("pr_auc"),
        "auc_pr": eval_data.get("pr_auc"),
        "precision": eval_data.get("precision"),
        "recall": eval_data.get("recall"),
        "f1_score": eval_data.get("f1"),
        "f1": eval_data.get("f1"),
        "accuracy": accuracy,
        "specificity": eval_data.get("specificity"),
        "optimal_threshold": threshold,
        "cost_based_thresholds": eval_data.get("cost_based_thresholds"),
        "confusion_matrix": eval_data.get("confusion_matrix"),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "dataset": eval_data.get("dataset"),
        "split_strategy": eval_data.get("split_strategy"),
        "recommended_model": eval_data.get("recommended_model"),
        "row_counts": eval_data.get("row_counts"),
        "fraud_rates": eval_data.get("fraud_rates"),
        "date_ranges": eval_data.get("date_ranges"),
        "xgboost_only": eval_data.get("xgboost_only"),
        "isolation_forest_only": eval_data.get("isolation_forest_only"),
        "xgb_if_blend_80_20": eval_data.get("xgb_if_blend_80_20"),
        "blend_comparison": eval_data.get("blend_comparison"),
        "total_features": feat_meta.get("total_features"),
    }
    # Strip None values cleanly at top level while preserving structured dicts
    clean_metrics = {k: v for k, v in metrics.items() if v is not None}

    return {
        "model_name": str(eval_data.get("model_name") or "DetexaIeeeCisFraudModel"),
        "version": str(eval_data.get("model_version") or "3.0.0-ieee-cis"),
        "algorithm": "XGBoost Classifier + Native TreeSHAP (IEEE-CIS Time-Split)",
        "threshold": threshold,
        "metrics": clean_metrics,
        "evaluation": eval_data,
        "feature_metadata": feat_meta,
    }
