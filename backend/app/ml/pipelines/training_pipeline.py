"""
app/ml/pipelines/training_pipeline.py
─────────────────────────────────────────────────────────────────────────────
IEEE-CIS Fraud Detection Training & Evaluation Pipeline:
1. Preprocessor fitted strictly on Train (frequency + OOF target-safe encodings + causal card velocity).
2. XGBoost classifier trained on Train with early stopping on Validation-Early.
3. Isolation Forest fitted strictly on legitimate Train rows (isFraud == 0) with train-only min-max calibration.
4. Thresholds tuned strictly on Validation-Late (never on Test) for both XGBoost-only and 0.8/0.2 Blend.
5. Final metrics evaluated once on held-out Test split and persisted to evaluation_results.json.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
import xgboost as xgb

from app.core.logging import logger
from app.ml.pipelines.data_preprocessor import (
    IeeeCisDataPreprocessor,
    format_dt_range,
)
from app.ml.drift import build_drift_baseline, save_drift_baseline
from app.ml.thresholding import compute_three_tier_thresholds, evaluate_fixed_thresholds

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SAVED_DIR = REPO_ROOT / "backend" / "app" / "ml" / "saved"


@dataclass
class EvaluationMetrics:
    pr_auc: float
    roc_auc: float
    f1: float
    precision: float
    recall: float
    specificity: float
    fpr: float
    fnr: float
    optimal_threshold: float
    confusion_matrix: List[List[int]]
    tp: int
    tn: int
    fp: int
    fn: int
    train_duration_sec: float
    threshold_calibration: List[Dict[str, Any]]


def _select_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Select decision threshold strictly on validation set by maximizing F1."""
    prec, rec, thr = precision_recall_curve(y_true, probs)
    p_t, r_t = prec[:-1], rec[:-1]
    f1_t = np.divide(2.0 * p_t * r_t, p_t + r_t, out=np.zeros_like(p_t), where=(p_t + r_t) > 0)
    best_idx = int(np.argmax(f1_t))
    return float(thr[best_idx]), {
        "val_f1": round(float(f1_t[best_idx]), 4),
        "val_precision": round(float(p_t[best_idx]), 4),
        "val_recall": round(float(r_t[best_idx]), 4),
    }


def _compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(np.int8)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    roc_auc = float(roc_auc_score(y_true, probs))
    pr_auc = float(average_precision_score(y_true, probs))
    precision = float(precision_score(y_true, preds, zero_division=0))
    recall = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "specificity": round(specificity, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "threshold": round(float(threshold), 6),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "confusion_matrix_dict": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def _threshold_sweep(y_true: np.ndarray, probs: np.ndarray) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for th in [round(x, 2) for x in np.arange(0.05, 1.00, 0.05)]:
        m = _compute_classification_metrics(y_true, probs, th)
        rows.append({
            "threshold": th,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "specificity": m["specificity"],
            "fpr": m["fpr"],
            "fnr": m["fnr"],
            "tp": m["tp"],
            "fp": m["fp"],
            "tn": m["tn"],
            "fn": m["fn"],
        })
    return rows


class IsolationForestAnomalyScorer:
    """
    Unsupervised Isolation Forest fitted on legitimate train rows only,
    with train-only median imputation and min-max score calibration [0, 1].
    """

    def __init__(self, n_estimators: int = 200, max_samples: int = 10000, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.imputer = SimpleImputer(strategy="median")
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination="auto",
            random_state=random_state,
            n_jobs=-1,
        )
        self.score_min_: float = 0.0
        self.score_max_: float = 1.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "IsolationForestAnomalyScorer":
        legit_mask = (np.asarray(y_train) == 0)
        X_legit = X_train[legit_mask]
        X_legit_imp = self.imputer.fit_transform(X_legit)
        self.model.max_samples = min(self.max_samples, len(X_legit_imp))
        self.model.fit(X_legit_imp)

        # Calibrate min-max on Train rows (higher = more anomalous)
        X_train_imp = self.imputer.transform(X_train)
        raw_train = -self.model.score_samples(X_train_imp)
        self.score_min_ = float(np.min(raw_train))
        self.score_max_ = float(np.max(raw_train))
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        X_imp = self.imputer.transform(X)
        raw = -self.model.score_samples(X_imp)
        denom = max(self.score_max_ - self.score_min_, 1e-12)
        return np.clip((raw - self.score_min_) / denom, 0.0, 1.0).astype(np.float64)


class IeeeCisTrainingPipeline:
    """
    End-to-end IEEE-CIS training pipeline combining XGBoost + Isolation Forest (0.8/0.2 blend).
    """

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        model_version: str = "3.0.0-ieee-cis",
        random_state: int = 42,
        blend_xgb_weight: float = 0.8,
        blend_if_weight: float = 0.2,
    ):
        if output_dir is None:
            resolved_output = DEFAULT_SAVED_DIR
        else:
            candidate = Path(output_dir)
            resolved_output = candidate if candidate.is_absolute() else (REPO_ROOT / candidate).resolve()
        self.output_dir = resolved_output
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_version = model_version
        self.random_state = random_state
        self.blend_xgb_weight = float(blend_xgb_weight)
        self.blend_if_weight = float(blend_if_weight)

        self.preprocessor: Optional[IeeeCisDataPreprocessor] = None
        self.xgb_clf: Optional[xgb.XGBClassifier] = None
        self.if_scorer: Optional[IsolationForestAnomalyScorer] = None
        self.pipeline: Optional[Pipeline] = None
        self.metrics: Optional[EvaluationMetrics] = None
        self.report_payload: Dict[str, Any] = {}
        self.optimal_threshold: float = 0.50
        self.drift_baseline: Optional[Dict[str, Any]] = None

    def train_and_evaluate(
        self,
        df: pd.DataFrame,
        splits: Dict[str, np.ndarray],
        sample_weight: Optional[np.ndarray] = None,
    ) -> Tuple[Pipeline, Dict[str, Any]]:
        """
        Execute strict chronological training, validation threshold tuning, and holdout test evaluation.
        """
        t0 = time.perf_counter()

        train_idx = splits["train_idx"]
        val_idx = splits["val_idx"]
        val_early_idx = splits["val_early_idx"]
        val_late_idx = splits["val_late_idx"]
        test_idx = splits["test_idx"]

        y_all = df["isFraud"].to_numpy(dtype=np.int8)
        y_train = y_all[train_idx]
        y_val = y_all[val_idx]
        y_val_early = y_all[val_early_idx]
        y_val_late = y_all[val_late_idx]
        y_test = y_all[test_idx]

        # 1. Fit preprocessor strictly on Train (OOF target encoding + train freq + categorical vocab)
        logger.info(f"Fitting IeeeCisDataPreprocessor strictly on {len(train_idx):,} train rows...")
        self.preprocessor = IeeeCisDataPreprocessor(random_state=self.random_state)
        X_train = self.preprocessor.fit_transform(df.iloc[train_idx], y_train)
        self.preprocessor.release_oof_cache()

        X_val_early = self.preprocessor.transform(df.iloc[val_early_idx])
        X_val_late = self.preprocessor.transform(df.iloc[val_late_idx])
        X_test = self.preprocessor.transform(df.iloc[test_idx])

        feature_names = self.preprocessor.get_feature_names_out()
        logger.info(f"Preprocessed feature count: {len(feature_names)}")

        # 2. Train XGBoost (tuned IEEE-CIS parameters + early stopping on Val-Early)
        xgb_params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "n_estimators": 700,
            "early_stopping_rounds": 50,
            "max_depth": 7,
            "min_child_weight": 10,
            "learning_rate": 0.055,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "scale_pos_weight": 3.0,
            "tree_method": "hist",
            "random_state": self.random_state,
            "n_jobs": -1,
        }
        logger.info("Training XGBoost on IEEE-CIS train split with early stopping on Val-Early...")
        t_xgb = time.perf_counter()
        self.xgb_clf = xgb.XGBClassifier(**xgb_params)
        self.xgb_clf.fit(
            X_train, y_train, sample_weight=sample_weight,
            eval_set=[(X_val_early, y_val_early)], verbose=False,
        )
        xgb_train_sec = round(time.perf_counter() - t_xgb, 2)
        best_iter = int(getattr(self.xgb_clf, "best_iteration", xgb_params["n_estimators"] - 1))

        # Prune trailing post-early-stopping trees so raw Booster margins/SHAP match predict_proba exactly
        pruned_booster = self.xgb_clf.get_booster()[: best_iter + 1]
        self.xgb_clf._Booster = pruned_booster
        self.xgb_clf.n_estimators = best_iter + 1
        self.xgb_clf.early_stopping_rounds = None

        # Attach exact trained feature list & order onto the serialized Pipeline itself
        feature_names = self.preprocessor.get_feature_names_out()
        self.xgb_clf.get_booster().feature_names = list(feature_names)

        self.pipeline = Pipeline([
            ("preprocessor", self.preprocessor),
            ("classifier", self.xgb_clf),
        ])
        self.pipeline.expected_feature_names_ = list(feature_names)

        # 3. Train Isolation Forest strictly on legitimate Train rows + calibrate min-max on Train
        logger.info("Fitting Isolation Forest strictly on legitimate train rows (isFraud == 0)...")
        t_if = time.perf_counter()
        self.if_scorer = IsolationForestAnomalyScorer(
            n_estimators=200,
            max_samples=10000,
            random_state=self.random_state,
        ).fit(X_train, y_train)
        if_train_sec = round(time.perf_counter() - t_if, 2)

        # 4. Predict on Validation-Late (for threshold tuning) and Holdout Test (for reporting)
        # Compare like with like. The fitting matrix uses out-of-fold target
        # encodings, whereas the deployed model uses the frozen mappings.
        reference = self.preprocessor.transform(df.iloc[train_idx])
        xgb_train_probs = self.xgb_clf.predict_proba(reference)[:, 1].astype(np.float64)
        self.drift_baseline = build_drift_baseline(
            X_train=reference,
            feature_names=feature_names,
            train_scores=xgb_train_probs,
            booster=self.xgb_clf.get_booster(),
            model_version=self.model_version,
            top_k=10,
            include_payment_features=True,
        )

        del reference
        xgb_val_late = self.xgb_clf.predict_proba(X_val_late)[:, 1].astype(np.float64)
        if_val_late = self.if_scorer.predict_scores(X_val_late)
        blend_val_late = self.blend_xgb_weight * xgb_val_late + self.blend_if_weight * if_val_late

        # Tune thresholds strictly on Validation-Late
        xgb_thr, xgb_val_diag = _select_best_f1_threshold(y_val_late, xgb_val_late)
        blend_thr, blend_val_diag = _select_best_f1_threshold(y_val_late, blend_val_late)

        # 5. Evaluate ONCE on untouched Holdout Test set
        logger.info("Evaluating XGBoost-only vs 0.8/0.2 XGBoost+IF blend on held-out Test split...")
        xgb_test = self.xgb_clf.predict_proba(X_test)[:, 1].astype(np.float64)
        if_test = self.if_scorer.predict_scores(X_test)
        blend_test = self.blend_xgb_weight * xgb_test + self.blend_if_weight * if_test

        xgb_test_metrics = _compute_classification_metrics(y_test, xgb_test, xgb_thr)
        blend_test_metrics = _compute_classification_metrics(y_test, blend_test, blend_thr)
        if_test_roc = round(float(roc_auc_score(y_test, if_test)), 4)
        if_test_pr = round(float(average_precision_score(y_test, if_test)), 4)

        total_duration = round(time.perf_counter() - t0, 2)

        # The exported pipeline serves XGBoost. Holdout blend results are diagnostic only.
        blend_helps_roc = blend_test_metrics["roc_auc"] > xgb_test_metrics["roc_auc"]
        blend_helps_pr = blend_test_metrics["pr_auc"] > xgb_test_metrics["pr_auc"]
        blend_helps_f1 = blend_test_metrics["f1"] > xgb_test_metrics["f1"]
        recommended_mode = "xgboost_only"
        primary_metrics = xgb_test_metrics
        primary_probs = xgb_test
        primary_val_probs = xgb_val_late
        self.optimal_threshold = primary_metrics["threshold"]

        cost_thresholds = compute_three_tier_thresholds(
            y_val_late,
            primary_val_probs,
            val_f1_threshold=self.optimal_threshold,
        ).to_dict()
        cost_thresholds["holdout_binary_costs"] = evaluate_fixed_thresholds(
            y_test, primary_probs, cost_thresholds, self.optimal_threshold
        )

        self.metrics = EvaluationMetrics(
            pr_auc=primary_metrics["pr_auc"],
            roc_auc=primary_metrics["roc_auc"],
            f1=primary_metrics["f1"],
            precision=primary_metrics["precision"],
            recall=primary_metrics["recall"],
            specificity=primary_metrics["specificity"],
            fpr=primary_metrics["fpr"],
            fnr=primary_metrics["fnr"],
            optimal_threshold=primary_metrics["threshold"],
            confusion_matrix=primary_metrics["confusion_matrix"],
            tp=primary_metrics["tp"],
            tn=primary_metrics["tn"],
            fp=primary_metrics["fp"],
            fn=primary_metrics["fn"],
            train_duration_sec=total_duration,
            threshold_calibration=_threshold_sweep(y_test, primary_probs),
        )

        dt_arr = df["TransactionDT"].to_numpy(dtype=np.float64)
        self.report_payload = {
            "model_name": "DetexaIeeeCisFraudModel",
            "model_version": self.model_version,
            "dataset": "Kaggle IEEE-CIS (train_transaction.csv + train_identity.csv left join on TransactionID)",
            "split_strategy": "Time-based chronological split by TransactionDT (70% Train / 15% Validation / 15% Held-out Test)",
            "recommended_model": recommended_mode,
            "roc_auc": primary_metrics["roc_auc"],
            "pr_auc": primary_metrics["pr_auc"],
            "precision": primary_metrics["precision"],
            "recall": primary_metrics["recall"],
            "f1": primary_metrics["f1"],
            "specificity": primary_metrics["specificity"],
            "fpr": primary_metrics["fpr"],
            "fnr": primary_metrics["fnr"],
            "optimal_threshold": primary_metrics["threshold"],
            "threshold": primary_metrics["threshold"],
            "confusion_matrix": primary_metrics["confusion_matrix"],
            "tp": primary_metrics["tp"],
            "tn": primary_metrics["tn"],
            "fp": primary_metrics["fp"],
            "fn": primary_metrics["fn"],
            "train_duration_sec": total_duration,
            "row_counts": {
                "total": int(len(df)),
                "train": int(len(train_idx)),
                "train_legit_for_if": int((y_train == 0).sum()),
                "validation": int(len(val_idx)),
                "val_early": int(len(val_early_idx)),
                "val_late": int(len(val_late_idx)),
                "test": int(len(test_idx)),
            },
            "fraud_counts": {
                "overall": int(y_all.sum()),
                "train": int(y_train.sum()),
                "validation": int(y_val.sum()),
                "val_early": int(y_val_early.sum()),
                "val_late": int(y_val_late.sum()),
                "test": int(y_test.sum()),
            },
            "fraud_rates": {
                "overall": round(float(y_all.mean()), 6),
                "train": round(float(y_train.mean()), 6),
                "validation": round(float(y_val.mean()), 6),
                "val_early": round(float(y_val_early.mean()), 6),
                "val_late": round(float(y_val_late.mean()), 6),
                "test": round(float(y_test.mean()), 6),
            },
            "date_ranges": {
                "overall": format_dt_range(np.nanmin(dt_arr), np.nanmax(dt_arr)),
                "train": format_dt_range(np.nanmin(dt_arr[train_idx]), np.nanmax(dt_arr[train_idx])),
                "validation": format_dt_range(dt_arr[val_idx].min(), dt_arr[val_idx].max()),
                "val_early": format_dt_range(dt_arr[val_early_idx].min(), dt_arr[val_early_idx].max()),
                "val_late": format_dt_range(dt_arr[val_late_idx].min(), dt_arr[val_late_idx].max()),
                "test": format_dt_range(dt_arr[test_idx].min(), dt_arr[test_idx].max()),
            },
            "xgboost_only": {
                **xgb_test_metrics,
                "best_iteration": best_iter,
                "train_seconds": xgb_train_sec,
                "validation_late_selection": xgb_val_diag,
            },
            "isolation_forest_only": {
                "test_roc_auc": if_test_roc,
                "test_pr_auc": if_test_pr,
                "train_min_raw_score": round(self.if_scorer.score_min_, 6),
                "train_max_raw_score": round(self.if_scorer.score_max_, 6),
                "train_seconds": if_train_sec,
                "fitted_on": "legitimate train rows only (isFraud == 0)",
                "calibrated_on": "train min-max",
            },
            "xgb_if_blend_80_20": {
                **blend_test_metrics,
                "weights": {"xgboost": self.blend_xgb_weight, "isolation_forest": self.blend_if_weight},
                "validation_late_selection": blend_val_diag,
            },
            "blend_comparison": {
                "roc_auc_delta": round(blend_test_metrics["roc_auc"] - xgb_test_metrics["roc_auc"], 4),
                "pr_auc_delta": round(blend_test_metrics["pr_auc"] - xgb_test_metrics["pr_auc"], 4),
                "f1_delta": round(blend_test_metrics["f1"] - xgb_test_metrics["f1"], 4),
                "blend_helps_roc_auc": blend_helps_roc,
                "blend_helps_pr_auc": blend_helps_pr,
                "blend_helps_f1": blend_helps_f1,
            },
            "threshold_calibration": self.metrics.threshold_calibration,
            "cost_based_thresholds": cost_thresholds,
            "feature_count": len(feature_names),
        }

        return self.pipeline, self.report_payload

    def save_artifacts(self, model_filename: str = "banking_fraud_pipeline.pkl") -> Dict[str, str]:
        if self.pipeline is None or self.preprocessor is None or self.if_scorer is None:
            raise ValueError("Pipeline has not been trained yet. Call train_and_evaluate first.")

        model_path = self.output_dir / model_filename
        if_path = self.output_dir / "ieee_cis_isolation_forest.joblib"
        metadata_path = self.output_dir / f"{model_filename.replace('.pkl', '')}_metadata.json"
        feature_metadata_path = self.output_dir / "feature_metadata.json"
        eval_results_path = self.output_dir / "evaluation_results.json"

        joblib.dump(self.pipeline, model_path)
        joblib.dump(self.if_scorer, if_path)

        feature_names = self.preprocessor.get_feature_names_out()

        metadata = {
            "model_name": "DetexaIeeeCisFraudModel",
            "model_version": self.model_version,
            "dataset": self.report_payload.get("dataset"),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "optimal_threshold": self.optimal_threshold,
            "metrics": asdict(self.metrics) if self.metrics else {},
            "features_count": len(feature_names),
            "features": feature_names,
            "expected_feature_names": feature_names,
            "isolation_forest_path": if_path.name,
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        feature_metadata = {
            "version": self.model_version,
            "total_features": len(feature_names),
            "feature_names": feature_names,
            "expected_feature_names": feature_names,
            "preprocessor_type": "IeeeCisDataPreprocessor",
            "classifier": "XGBClassifier",
            "anomaly_detector": "IsolationForest(legit_train_only, min_max_calibrated)",
        }
        with open(feature_metadata_path, "w", encoding="utf-8") as f:
            json.dump(feature_metadata, f, indent=2)

        with open(eval_results_path, "w", encoding="utf-8") as f:
            json.dump(self.report_payload, f, indent=2)

        drift_path = None
        if self.drift_baseline is not None:
            drift_path = save_drift_baseline(self.drift_baseline, self.output_dir)

        logger.info(
            f"Saved IEEE-CIS pipeline artifacts -> {model_path}, {if_path}, {eval_results_path}"
        )
        out = {
            "model_path": str(model_path),
            "isolation_forest_path": str(if_path),
            "metadata_path": str(metadata_path),
            "feature_metadata_path": str(feature_metadata_path),
            "eval_results_path": str(eval_results_path),
        }
        if drift_path is not None:
            out["drift_baseline_path"] = str(drift_path)
        return out


# Backward-compatible aliases
BankingTrainingPipeline = IeeeCisTrainingPipeline
ModelTrainingPipeline = IeeeCisTrainingPipeline
