"""Detexa Phase 6: Independent IEEE-CIS Model Training, Calibration, & Evaluation Pipeline.

Strictly isolated under `research/independent_data/`, `artifacts/ieee_cis_v1/models/`,
and `docs/independent_data/`. Never modifies `backend/app/`, `schema.py`, or PaySim v1/v2/v3.

Workflow:
1. Audit & load verified chronological splits (`split_metadata.json`), splitting Validation
   chronologically into `val_early` (model/feature selection & early stopping) and
   `val_late` (calibration & threshold selection).
2. Run controlled feature & temporal-drift experiments (A, B, C, D/E1, E2, E3).
3. Compare XGBoost class-weighting regimes and HistGradientBoosting candidates.
4. Compare Uncalibrated, Platt scaling, and Isotonic calibration on `val_late` (chronologically
   sub-split `val_late_fit -> val_late_eval` for unbiased calibrator selection).
5. Freeze preprocessor, model, calibrator, and threshold BEFORE touching Test labels.
6. Evaluate once on Test (overall, entity-unseen, entity-seen, ProductCD, amount bands,
   chronological sub-windows), compute SHAP & PSI drift, and save all artifacts/CSVs/plots.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.independent_data.evaluation_pipeline import (
    ACCEPTANCE_CRITERIA,
    compute_ece,
    evaluate_predictions,
    select_validation_threshold,
)
from research.independent_data.ieee_cis_adapter import MAPPED_DETEXA_FEATURES
from research.independent_data.ieee_cis_feature_pipeline import (
    ALL_D_COLUMNS,
    DRIFTING_D_COLUMNS,
    EXCLUDED_RAW_COLUMNS,
    IeeeCisPreprocessor,
    ProbabilityCalibrator,
    enrich_with_causal_and_anchor_features,
    get_experiment_feature_lists,
    load_and_join_ieee_cis,
    split_verified_chronological,
)

MODELS_DIR = ROOT / "artifacts" / "ieee_cis_v1" / "models"
DOCS_DIR = ROOT / "docs" / "independent_data"
FIGURES_DIR = DOCS_DIR / "figures" / "model_v1"
RANDOM_SEED = 42


def _get_process_rss_mb() -> float:
    """Read Windows process working-set memory in MiB without external dependencies."""
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> Optional[float]:
    """Compute Population Stability Index (PSI) between two 1D numeric arrays, handling NaNs as a bin."""
    exp_nan = np.isnan(expected)
    act_nan = np.isnan(actual)
    exp_valid = expected[~exp_nan]
    act_valid = actual[~act_nan]
    if len(exp_valid) < 20 or len(act_valid) < 20:
        return None

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_valid, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_valid, bins=edges)
    act_counts, _ = np.histogram(act_valid, bins=edges)

    # Append missingness bin if any missing values exist
    exp_all = np.append(exp_counts, int(exp_nan.sum())).astype(np.float64)
    act_all = np.append(act_counts, int(act_nan.sum())).astype(np.float64)

    eps = 1e-6
    exp_pct = np.clip(exp_all / max(len(expected), 1), eps, None)
    act_pct = np.clip(act_all / max(len(actual), 1), eps, None)
    exp_pct = exp_pct / exp_pct.sum()
    act_pct = act_pct / act_pct.sum()
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_feature_origin(feat: str) -> str:
    """Categorize feature origin for explainability & Detexa compatibility reporting."""
    if feat in MAPPED_DETEXA_FEATURES or feat == "amt_cents":
        return "Detexa_Causal_Mapped"
    if feat.startswith("V") and feat[1:].isdigit():
        return "Vesta_V_Anonymized"
    if feat.startswith("C") and feat[1:].isdigit():
        return "Vesta_C_Count"
    if feat.startswith("D") and (feat[1:].isdigit() or feat.endswith("_anchor")):
        return "Vesta_D_Timedelta"
    if feat.startswith("M") and feat[1:].isdigit():
        return "Vesta_M_Match"
    if feat.startswith("id_"):
        return "Identity_id"
    if feat in ("DeviceType", "DeviceInfo", "DeviceInfo_freq"):
        return "Identity_Device"
    if "emaildomain" in feat:
        return "Email_Domain"
    if feat.startswith("card") or feat.startswith("addr") or feat.startswith("dist") or feat in ("TransactionAmt", "ProductCD"):
        return "Tier1_Transaction_Card_Addr"
    return "Other"


def _score_threshold_points(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Compute operating metrics at key threshold policies without mutating test data."""
    prec, rec, thr = precision_recall_curve(y_true, probs)
    p_t, r_t = prec[:-1], rec[:-1]
    f1_t = np.where((p_t + r_t) > 0, 2.0 * p_t * r_t / (p_t + r_t), 0.0)

    def _pick_at(mask: np.ndarray, name: str) -> Optional[Dict[str, Any]]:
        if not np.any(mask):
            return None
        cand = np.flatnonzero(mask)
        idx = int(cand[np.argmax(f1_t[cand])])
        res = evaluate_predictions(y_true, probs, float(thr[idx]))
        res["policy"] = name
        return res

    best_f1_idx = int(np.argmax(f1_t))
    best_f1_res = evaluate_predictions(y_true, probs, float(thr[best_f1_idx]))
    best_f1_res["policy"] = "best_f1"

    return {
        "best_f1": best_f1_res,
        "recall_ge_0.75": _pick_at(r_t >= 0.75, "max_f1_at_recall_ge_0.75"),
        "recall_ge_0.85": _pick_at(r_t >= 0.85, "max_f1_at_recall_ge_0.85"),
        "precision_ge_0.60": _pick_at(p_t >= 0.60, "max_f1_at_precision_ge_0.60"),
        "detexa_gate": _pick_at((p_t >= 0.60) & (r_t >= 0.85) & (f1_t >= 0.65), "detexa_full_gate"),
    }


def _train_xgb_candidate(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ve: np.ndarray,
    y_ve: np.ndarray,
    xgb_params: Dict[str, Any],
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    t0 = time.perf_counter()
    model = xgb.XGBClassifier(**xgb_params)
    model.fit(X_tr, y_tr, eval_set=[(X_ve, y_ve)], verbose=False)
    dur = time.perf_counter() - t0
    best_iter = int(getattr(model, "best_iteration", xgb_params.get("n_estimators", 0)))
    return model, {"train_seconds": round(dur, 2), "best_iteration": best_iter}


def _train_hgb_candidate(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    hgb_params: Dict[str, Any],
) -> Tuple[HistGradientBoostingClassifier, Dict[str, Any]]:
    t0 = time.perf_counter()
    model = HistGradientBoostingClassifier(**hgb_params)
    model.fit(X_tr, y_tr)
    dur = time.perf_counter() - t0
    return model, {"train_seconds": round(dur, 2), "best_iteration": int(model.n_iter_)}


def _evaluate_candidate_on_val(
    name: str,
    model_family: str,
    feature_set_name: str,
    feature_count: int,
    probs_ve: np.ndarray,
    y_ve: np.ndarray,
    probs_vl: np.ndarray,
    y_vl: np.ndarray,
    train_info: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    ve_thr = select_validation_threshold(y_ve, probs_ve)
    ve_metrics = evaluate_predictions(y_ve, probs_ve, ve_thr["selected_threshold"])
    # Apply val_early threshold onto val_late for unbiased ranking check
    vl_metrics = evaluate_predictions(y_vl, probs_vl, ve_thr["selected_threshold"])
    vl_best_f1 = _score_threshold_points(y_vl, probs_vl)["best_f1"]

    return {
        "run_name": name,
        "model_family": model_family,
        "feature_set": feature_set_name,
        "feature_count": int(feature_count),
        "train_seconds": train_info["train_seconds"],
        "best_iteration": train_info["best_iteration"],
        "val_early_roc_auc": ve_metrics["roc_auc"],
        "val_early_pr_auc": ve_metrics["pr_auc"],
        "val_early_log_loss": ve_metrics["log_loss"],
        "val_early_brier": ve_metrics["brier_score"],
        "val_early_best_f1": ve_metrics["f1"],
        "val_early_prec_at_rec85": ve_metrics["prec_at_rec_85"],
        "val_early_rec_at_prec60": ve_metrics["rec_at_prec_60"],
        "val_late_roc_auc": vl_metrics["roc_auc"],
        "val_late_pr_auc": vl_metrics["pr_auc"],
        "val_late_log_loss": vl_metrics["log_loss"],
        "val_late_brier": vl_metrics["brier_score"],
        "val_late_best_f1": vl_best_f1["f1"],
        "val_late_best_f1_precision": vl_best_f1["precision"],
        "val_late_best_f1_recall": vl_best_f1["recall"],
        "val_late_prec_at_rec85": vl_metrics["prec_at_rec_85"],
        "val_late_rec_at_prec60": vl_metrics["rec_at_prec_60"],
        "notes": notes,
    }


def _generate_model_plots(
    feature_exp_df: pd.DataFrame,
    model_comp_df: pd.DataFrame,
    cal_eval_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    y_test: np.ndarray,
    test_probs: np.ndarray,
    unseen_mask: np.ndarray,
    frozen_threshold: float,
    segment_metrics: Dict[str, Dict[str, Any]],
    temporal_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    psi_df: pd.DataFrame,
) -> List[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    saved: List[str] = []

    # 1. Feature Experiment Comparison (A, B, C, E1, E2, E3)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    labels = feature_exp_df["run_name"].tolist()
    x = np.arange(len(labels))
    ax1.barh(x, feature_exp_df["val_late_roc_auc"], color="#2B6CB0")
    ax1.set_yticks(x)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(0.70, 1.0)
    ax1.axvline(0.85, color="#C53030", linestyle="--", linewidth=1.2, label="Target >= 0.85")
    ax1.set_xlabel("ROC-AUC (Validation Late)")
    ax1.set_title("Controlled Feature Experiments: ROC-AUC")
    ax1.legend(loc="lower right")
    for xi, v in zip(x, feature_exp_df["val_late_roc_auc"]):
        ax1.text(v + 0.003, xi, f"{v:.4f}", va="center", fontsize=8)

    ax2.barh(x, feature_exp_df["val_late_pr_auc"], color="#2F855A")
    ax2.set_yticks(x)
    ax2.set_yticklabels([])
    ax2.set_xlim(0.0, max(0.75, float(feature_exp_df["val_late_pr_auc"].max()) * 1.15))
    ax2.axvline(0.40, color="#C53030", linestyle="--", linewidth=1.2, label="Target >= 0.40")
    ax2.set_xlabel("PR-AUC (Validation Late)")
    ax2.set_title("Controlled Feature Experiments: PR-AUC")
    ax2.legend(loc="lower right")
    for xi, v in zip(x, feature_exp_df["val_late_pr_auc"]):
        ax2.text(v + 0.008, xi, f"{v:.4f}", va="center", fontsize=8)
    p1 = FIGURES_DIR / "experiment_comparison_auc_pr.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    saved.append(str(p1.relative_to(ROOT)).replace("\\", "/"))

    # 2. Model & Class Weighting Comparison
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xm = np.arange(len(model_comp_df))
    w = 0.36
    ax.bar(xm - w / 2, model_comp_df["val_late_roc_auc"], width=w, color="#3182CE", label="ROC-AUC (Val Late)")
    ax.bar(xm + w / 2, model_comp_df["val_late_pr_auc"], width=w, color="#DD6B20", label="PR-AUC (Val Late)")
    ax.set_xticks(xm)
    ax.set_xticklabels(model_comp_df["run_name"], rotation=25, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.axhline(0.85, color="#2B6CB0", linestyle=":", linewidth=1.1, label="ROC-AUC Gate (0.85)")
    ax.axhline(0.40, color="#C53030", linestyle="--", linewidth=1.1, label="PR-AUC Gate (0.40)")
    ax.set_ylabel("Score")
    ax.set_title("Model Candidate & Class-Weighting Comparison (Validation Late)")
    ax.legend(fontsize=8)
    p2 = FIGURES_DIR / "model_and_weighting_comparison.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    saved.append(str(p2.relative_to(ROOT)).replace("\\", "/"))

    # 3. Calibration Reliability Diagram
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    colors = {"none": "#4A5568", "platt": "#2B6CB0", "isotonic": "#2F855A"}
    for method, (prob_pred, prob_true) in cal_eval_curves.items():
        ax.plot(prob_pred, prob_true, marker="o", linewidth=1.8, color=colors.get(method, "#C53030"), label=method.capitalize())
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraud Frequency")
    ax.set_title("Calibration Curves on Holdout Validation Segment")
    ax.legend()
    p3 = FIGURES_DIR / "calibration_curves.png"
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)
    saved.append(str(p3.relative_to(ROOT)).replace("\\", "/"))

    # 4. Final Test ROC & PR Curves (Overall vs Entity-Unseen)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11.0, 4.8))
    for label, mask, col in [
        ("Overall Test", np.ones(len(y_test), dtype=bool), "#2B6CB0"),
        ("Entity-Unseen Test", unseen_mask, "#C53030"),
    ]:
        yt = y_test[mask]
        yp = test_probs[mask]
        fpr, tpr, _ = roc_curve(yt, yp)
        roc_v = roc_auc_score(yt, yp)
        ax_roc.plot(fpr, tpr, color=col, linewidth=2.0, label=f"{label} (AUC={roc_v:.4f})")

        pr_p, pr_r, _ = precision_recall_curve(yt, yp)
        pr_v = average_precision_score(yt, yp)
        ax_pr.plot(pr_r, pr_p, color=col, linewidth=2.0, label=f"{label} (AP={pr_v:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("Final Test ROC Curve")
    ax_roc.legend()

    ax_pr.axhline(0.60, color="#718096", linestyle=":", label="Precision Target (0.60)")
    ax_pr.axvline(0.85, color="#718096", linestyle="--", label="Recall Target (0.85)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Final Test Precision-Recall Curve")
    ax_pr.legend()
    p4 = FIGURES_DIR / "roc_and_pr_curves_test.png"
    fig.tight_layout()
    fig.savefig(p4)
    plt.close(fig)
    saved.append(str(p4.relative_to(ROOT)).replace("\\", "/"))

    # 5. Threshold Tradeoff Curve on Test
    pr_p, pr_r, pr_t = precision_recall_curve(y_test, test_probs)
    p_arr, r_arr = pr_p[:-1], pr_r[:-1]
    f1_arr = np.where((p_arr + r_arr) > 0, 2.0 * p_arr * r_arr / (p_arr + r_arr), 0.0)
    step = max(len(pr_t) // 400, 1)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(pr_t[::step], p_arr[::step], color="#2B6CB0", label="Precision", linewidth=1.8)
    ax.plot(pr_t[::step], r_arr[::step], color="#C53030", label="Recall", linewidth=1.8)
    ax.plot(pr_t[::step], f1_arr[::step], color="#2F855A", label="F1 Score", linewidth=1.8)
    ax.axvline(frozen_threshold, color="#1A202C", linestyle="--", linewidth=1.6, label=f"Frozen Thr = {frozen_threshold:.4f}")
    ax.set_xlabel("Probability Threshold")
    ax.set_ylabel("Metric Value")
    ax.set_title("Threshold Tradeoff on Holdout Test Partition")
    ax.legend()
    p5 = FIGURES_DIR / "threshold_tradeoff_curve.png"
    fig.tight_layout()
    fig.savefig(p5)
    plt.close(fig)
    saved.append(str(p5.relative_to(ROOT)).replace("\\", "/"))

    # 6. Segment (ProductCD) & Temporal Window Performance
    prod_rows = [
        {"segment": k.replace("ProductCD_", ""), "pr_auc": v["pr_auc"], "roc_auc": v["roc_auc"], "prev": v["fraud_prevalence"]}
        for k, v in segment_metrics.items()
        if k.startswith("ProductCD_")
    ]
    prod_df = pd.DataFrame(prod_rows).sort_values("pr_auc", ascending=False)
    fig, (ax_p, ax_t) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    xp = np.arange(len(prod_df))
    ax_p.bar(xp - 0.18, prod_df["roc_auc"], width=0.36, color="#2B6CB0", label="ROC-AUC")
    ax_p.bar(xp + 0.18, prod_df["pr_auc"], width=0.36, color="#C53030", label="PR-AUC")
    ax_p.set_xticks(xp)
    ax_p.set_xticklabels([f"{r['segment']}\n({r['prev']*100:.1f}%)" for _, r in prod_df.iterrows()])
    ax_p.set_ylim(0, 1.05)
    ax_p.set_title("Test Performance by ProductCD (Prevalence)")
    ax_p.legend()

    xt = np.arange(len(temporal_df))
    ax_t.plot(xt, temporal_df["roc_auc"], marker="o", color="#2B6CB0", linewidth=2.0, label="ROC-AUC")
    ax_t.plot(xt, temporal_df["pr_auc"], marker="s", color="#C53030", linewidth=2.0, label="PR-AUC")
    ax_t.plot(xt, temporal_df["f1"], marker="^", color="#2F855A", linewidth=2.0, label="F1 @ Frozen Thr")
    ax_t.set_xticks(xt)
    ax_t.set_xticklabels(temporal_df["window_name"], rotation=15, ha="right", fontsize=8.5)
    ax_t.set_ylim(0, 1.05)
    ax_t.set_title("Performance Over Chronological Test Windows")
    ax_t.legend()
    p6 = FIGURES_DIR / "segment_and_temporal_performance.png"
    fig.tight_layout()
    fig.savefig(p6)
    plt.close(fig)
    saved.append(str(p6.relative_to(ROOT)).replace("\\", "/"))

    # 7. Top 30 SHAP Feature Importance
    top30 = shap_df.head(30).iloc[::-1]
    origin_colors = {
        "Detexa_Causal_Mapped": "#2F855A",
        "Tier1_Transaction_Card_Addr": "#2B6CB0",
        "Email_Domain": "#319795",
        "Identity_Device": "#805AD5",
        "Identity_id": "#B7791F",
        "Vesta_C_Count": "#DD6B20",
        "Vesta_D_Timedelta": "#D53F8C",
        "Vesta_M_Match": "#718096",
        "Vesta_V_Anonymized": "#C53030",
    }
    bar_cols = [origin_colors.get(o, "#4A5568") for o in top30["feature_origin"]]
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    ax.barh(top30["feature"], top30["mean_abs_shap"], color=bar_cols)
    ax.set_xlabel("Mean |SHAP value| (log-odds impact)")
    ax.set_title("Top 30 Global SHAP Feature Importances (Selected IEEE-CIS Model)")
    p7 = FIGURES_DIR / "shap_top30_importance.png"
    fig.tight_layout()
    fig.savefig(p7)
    plt.close(fig)
    saved.append(str(p7.relative_to(ROOT)).replace("\\", "/"))

    # 8. Top 25 Feature PSI Drift (Train -> Test)
    top_psi = psi_df.dropna(subset=["psi_train_to_test"]).sort_values("psi_train_to_test", ascending=False).head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 6.8))
    psi_colors = ["#C53030" if v >= 0.25 else ("#DD6B20" if v >= 0.10 else "#2B6CB0") for v in top_psi["psi_train_to_test"]]
    ax.barh(top_psi["feature"], top_psi["psi_train_to_test"], color=psi_colors)
    ax.axvline(0.10, color="#DD6B20", linestyle="--", linewidth=1.2, label="Moderate Shift (0.10)")
    ax.axvline(0.25, color="#C53030", linestyle="--", linewidth=1.2, label="Severe Shift (0.25)")
    ax.set_xlabel("PSI (Train -> Test)")
    ax.set_title("Top 25 Retained Features by Covariate Drift (PSI)")
    ax.legend()
    p8 = FIGURES_DIR / "feature_drift_psi_top25.png"
    fig.tight_layout()
    fig.savefig(p8)
    plt.close(fig)
    saved.append(str(p8.relative_to(ROOT)).replace("\\", "/"))

    return saved


def run_phase6_pipeline(reuse_comparisons: bool = False) -> Dict[str, Any]:
    t_start = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading and joining verified IEEE-CIS tables...")
    merged, load_meta = load_and_join_ieee_cis()
    splits = split_verified_chronological(merged)
    train_idx = splits["train_idx"]
    val_early_idx = splits["val_early_idx"]
    val_late_idx = splits["val_late_idx"]
    test_idx = splits["test_idx"]

    y_all = merged["isFraud"].to_numpy(dtype=np.int8)
    y_tr = y_all[train_idx]
    y_ve = y_all[val_early_idx]
    y_vl = y_all[val_late_idx]
    y_te = y_all[test_idx]

    print("2. Computing strictly causal (<t) Detexa-mapped & anchor-normalized D* features...")
    extra_df = enrich_with_causal_and_anchor_features(merged, train_max_dt=splits["train_max_dt"])
    for col in extra_df.columns:
        if col not in merged.columns:
            merged[col] = extra_df[col]
    del extra_df
    gc.collect()

    exp_lists = get_experiment_feature_lists(
        load_meta["tx_columns"],
        load_meta["id_only_columns"],
        list(merged.columns),
    )

    n_neg_tr = int((y_tr == 0).sum())
    n_pos_tr = int((y_tr == 1).sum())
    full_spw = float(n_neg_tr / max(n_pos_tr, 1))
    sqrt_spw = float(np.sqrt(full_spw))

    base_xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "n_estimators": 800,
        "early_stopping_rounds": 50,
        "max_depth": 6,
        "min_child_weight": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 1.0,
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": RANDOM_SEED,
    }

    feat_csv_path = DOCS_DIR / "ieee_cis_feature_comparison.csv"
    if reuse_comparisons and feat_csv_path.is_file():
        print("3. Reusing verified feature & drift comparison CSV...")
        feature_exp_df = pd.read_csv(feat_csv_path)
        drift_sub = feature_exp_df[feature_exp_df["run_name"].isin(["exp_E1_raw_D", "exp_E2_anchor_normalized_D", "exp_E3_exclude_D"])]
        best_drift_name = str(drift_sub.sort_values("val_early_pr_auc", ascending=False).iloc[0]["run_name"])
    else:
        print("3. Running controlled feature & temporal drift experiments (A, B, C, D/E1, E2, E3)...")
        exp_configs = [
            ("exp_A_transaction_baseline", "Transaction amount, ProductCD, card, addr/dist, cyclical time"),
            ("exp_B_transaction_plus_identity", "Exp A + P/R_emaildomain, DeviceType/Info, id_01..id_38"),
            ("exp_C_detexa_mapped_causal", "Strictly mapped Detexa features (32 causal + ProductCD + DeviceType)"),
            ("exp_E1_raw_D", "Full eligible IEEE-CIS (431) + causal features with raw D1..D15 [Exp D]"),
            ("exp_E2_anchor_normalized_D", "Full eligible + causal features with anchor-normalized D1..D15"),
            ("exp_E3_exclude_D", "Full eligible + causal features excluding all D1..D15"),
        ]

        feature_exp_records: List[Dict[str, Any]] = []
        best_drift_name = "exp_E1_raw_D"
        best_drift_pr = -1.0

        for fset_name, desc in exp_configs:
            print(f"   Running {fset_name} ({len(exp_lists[fset_name])} req features)...")
            prep = IeeeCisPreprocessor(exp_lists[fset_name]).fit(merged, train_idx)
            X_tr = prep.transform(merged.iloc[train_idx])
            X_ve = prep.transform(merged.iloc[val_early_idx])
            X_vl = prep.transform(merged.iloc[val_late_idx])

            model, tinfo = _train_xgb_candidate(X_tr, y_tr, X_ve, y_ve, base_xgb_params)
            p_ve = model.predict_proba(X_ve)[:, 1]
            p_vl = model.predict_proba(X_vl)[:, 1]

            rec = _evaluate_candidate_on_val(
                name=fset_name,
                model_family="XGBoost",
                feature_set_name=fset_name,
                feature_count=len(prep.fitted_features),
                probs_ve=p_ve,
                y_ve=y_ve,
                probs_vl=p_vl,
                y_vl=y_vl,
                train_info=tinfo,
                notes=desc,
            )
            feature_exp_records.append(rec)
            print(
                f"      -> ValEarly ROC={rec['val_early_roc_auc']:.4f}, PR={rec['val_early_pr_auc']:.4f} | "
                f"ValLate ROC={rec['val_late_roc_auc']:.4f}, PR={rec['val_late_pr_auc']:.4f}"
            )

            if fset_name in ("exp_E1_raw_D", "exp_E2_anchor_normalized_D", "exp_E3_exclude_D"):
                if rec["val_early_pr_auc"] > best_drift_pr:
                    best_drift_pr = rec["val_early_pr_auc"]
                    best_drift_name = fset_name

            del X_tr, X_ve, X_vl, model
            gc.collect()

        feature_exp_df = pd.DataFrame(feature_exp_records)
        feature_exp_df.to_csv(feat_csv_path, index=False)

    print(f"4. Winning feature set from drift ablation (val_early PR-AUC): {best_drift_name}")
    win_prep = IeeeCisPreprocessor(exp_lists[best_drift_name]).fit(merged, train_idx)
    X_tr = win_prep.transform(merged.iloc[train_idx])
    X_ve = win_prep.transform(merged.iloc[val_early_idx])
    X_vl = win_prep.transform(merged.iloc[val_late_idx])

    model_candidates = [
        ("xgb_spw_1_depth6", "XGBoost", {**base_xgb_params, "scale_pos_weight": 1.0}, "Default unweighted XGBoost"),
        ("xgb_spw_3_depth6", "XGBoost", {**base_xgb_params, "scale_pos_weight": 3.0}, "Moderate scale_pos_weight=3.0"),
        ("xgb_spw_sqrt_depth6", "XGBoost", {**base_xgb_params, "scale_pos_weight": round(sqrt_spw, 3)}, f"Sqrt balanced weight={sqrt_spw:.2f}"),
        ("xgb_spw_balanced_depth6", "XGBoost", {**base_xgb_params, "scale_pos_weight": round(full_spw, 3)}, f"Full inverse weight={full_spw:.2f}"),
        (
            "xgb_tuned_spw1_depth8",
            "XGBoost",
            {
                **base_xgb_params,
                "n_estimators": 1200,
                "early_stopping_rounds": 60,
                "max_depth": 8,
                "min_child_weight": 10,
                "learning_rate": 0.04,
                "subsample": 0.8,
                "colsample_bytree": 0.6,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "scale_pos_weight": 1.0,
            },
            "Regularized depth=8, colsample=0.6, lr=0.04, spw=1.0",
        ),
        (
            "xgb_tuned_spw3_depth8",
            "XGBoost",
            {
                **base_xgb_params,
                "n_estimators": 1200,
                "early_stopping_rounds": 60,
                "max_depth": 8,
                "min_child_weight": 10,
                "learning_rate": 0.04,
                "subsample": 0.8,
                "colsample_bytree": 0.6,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "scale_pos_weight": 3.0,
            },
            "Regularized depth=8, colsample=0.6, lr=0.04, spw=3.0",
        ),
        (
            "hgb_unweighted",
            "HistGradientBoosting",
            {
                "loss": "log_loss",
                "learning_rate": 0.05,
                "max_iter": 300,
                "max_depth": 8,
                "min_samples_leaf": 30,
                "l2_regularization": 1.0,
                "early_stopping": False,
                "random_state": RANDOM_SEED,
            },
            "sklearn HistGradientBoosting unweighted (max_iter=300)",
        ),
        (
            "hgb_balanced",
            "HistGradientBoosting",
            {
                "loss": "log_loss",
                "learning_rate": 0.05,
                "max_iter": 300,
                "max_depth": 8,
                "min_samples_leaf": 30,
                "l2_regularization": 1.0,
                "class_weight": "balanced",
                "early_stopping": False,
                "random_state": RANDOM_SEED,
            },
            "sklearn HistGradientBoosting class_weight='balanced'",
        ),
    ]

    model_csv_path = DOCS_DIR / "ieee_cis_model_comparison.csv"
    if reuse_comparisons and model_csv_path.is_file():
        print("   Reusing verified model comparison CSV and retraining winning candidate...")
        model_comp_df = pd.read_csv(model_csv_path)
        best_row = model_comp_df.sort_values(["val_early_pr_auc", "val_early_roc_auc"], ascending=False).iloc[0]
        selected_name = str(best_row["run_name"])
        cand_map = {name: (family, params, note) for name, family, params, note in model_candidates}
        family, selected_params, _ = cand_map[selected_name]
        if family == "XGBoost":
            selected_model, _ = _train_xgb_candidate(X_tr, y_tr, X_ve, y_ve, selected_params)
        else:
            selected_model, _ = _train_hgb_candidate(X_tr, y_tr, selected_params)
        sel_p_ve = selected_model.predict_proba(X_ve)[:, 1]
        sel_p_vl = selected_model.predict_proba(X_vl)[:, 1]
    else:
        model_records: List[Dict[str, Any]] = []
        trained_models: Dict[str, Tuple[Any, Dict[str, Any], np.ndarray, np.ndarray]] = {}

        for run_name, family, params, note in model_candidates:
            print(f"   Training candidate: {run_name} ({family})...")
            if family == "XGBoost":
                mdl, tinfo = _train_xgb_candidate(X_tr, y_tr, X_ve, y_ve, params)
            else:
                mdl, tinfo = _train_hgb_candidate(X_tr, y_tr, params)
            p_ve = mdl.predict_proba(X_ve)[:, 1]
            p_vl = mdl.predict_proba(X_vl)[:, 1]
            rec = _evaluate_candidate_on_val(
                name=run_name,
                model_family=family,
                feature_set_name=best_drift_name,
                feature_count=len(win_prep.fitted_features),
                probs_ve=p_ve,
                y_ve=y_ve,
                probs_vl=p_vl,
                y_vl=y_vl,
                train_info=tinfo,
                notes=note,
            )
            model_records.append(rec)
            trained_models[run_name] = (mdl, params, p_ve, p_vl)
            print(
                f"      -> ValEarly ROC={rec['val_early_roc_auc']:.4f}, PR={rec['val_early_pr_auc']:.4f} | "
                f"ValLate ROC={rec['val_late_roc_auc']:.4f}, PR={rec['val_late_pr_auc']:.4f} ({tinfo['train_seconds']}s)"
            )

        model_comp_df = pd.DataFrame(model_records)
        model_comp_df.to_csv(model_csv_path, index=False)

        # Select best candidate strictly on val_early PR-AUC (primary imbalanced ranking metric)
        best_row = model_comp_df.sort_values(["val_early_pr_auc", "val_early_roc_auc"], ascending=False).iloc[0]
        selected_name = str(best_row["run_name"])
        selected_model, selected_params, sel_p_ve, sel_p_vl = trained_models[selected_name]
        print(f"5. Selected model strictly on ValEarly: {selected_name} (PR-AUC={best_row['val_early_pr_auc']:.4f})")

        # Free unselected models from memory
        for k in list(trained_models.keys()):
            if k != selected_name:
                del trained_models[k]
        gc.collect()

    # Stage 4: Calibration & Threshold selection strictly on val_late
    # Split val_late chronologically 50/50 into val_late_fit -> val_late_eval for unbiased calibrator selection
    mid_vl = len(y_vl) // 2
    p_vl_fit, y_vl_fit = sel_p_vl[:mid_vl], y_vl[:mid_vl]
    p_vl_eval, y_vl_eval = sel_p_vl[mid_vl:], y_vl[mid_vl:]

    cal_comparison: Dict[str, Any] = {}
    cal_eval_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for method in ("none", "platt", "isotonic"):
        cal = ProbabilityCalibrator(method=method).fit(p_vl_fit, y_vl_fit)
        cal_eval_probs = cal.transform(p_vl_eval)
        ll = float(log_loss(y_vl_eval, np.clip(cal_eval_probs, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        brier = float(brier_score_loss(y_vl_eval, cal_eval_probs))
        ece = compute_ece(y_vl_eval, cal_eval_probs, n_bins=10)
        roc_c = float(roc_auc_score(y_vl_eval, cal_eval_probs))
        pr_c = float(average_precision_score(y_vl_eval, cal_eval_probs))
        prob_true, prob_pred = calibration_curve(y_vl_eval, cal_eval_probs, n_bins=10, strategy="quantile")
        cal_eval_curves[method] = (prob_pred, prob_true)
        cal_comparison[method] = {
            "val_late_eval_log_loss": ll,
            "val_late_eval_brier": brier,
            "val_late_eval_ece": ece,
            "val_late_eval_roc_auc": roc_c,
            "val_late_eval_pr_auc": pr_c,
        }

    # Select best calibrator by lowest LogLoss on val_late_eval, then fit on full val_late
    best_cal_method = min(cal_comparison.keys(), key=lambda m: cal_comparison[m]["val_late_eval_log_loss"])
    final_calibrator = ProbabilityCalibrator(method=best_cal_method).fit(sel_p_vl, y_vl)
    vl_cal_probs = final_calibrator.transform(sel_p_vl)

    # Threshold analysis on val_late
    vl_thr_points = _score_threshold_points(y_vl, vl_cal_probs)
    vl_gate_selection = select_validation_threshold(y_vl, vl_cal_probs)
    frozen_threshold = float(vl_gate_selection["selected_threshold"])
    frozen_policy = str(vl_gate_selection["selection_policy"])
    print(f"   Selected calibrator={best_cal_method}, frozen_threshold={frozen_threshold:.5f} ({frozen_policy})")

    # Build threshold analysis CSV across validation & later test
    thr_rows: List[Dict[str, Any]] = []
    for key, res in vl_thr_points.items():
        if res is not None:
            thr_rows.append(
                {
                    "split": "val_late",
                    "policy_key": key,
                    "policy": res["policy"],
                    "threshold": res["threshold"],
                    "precision": res["precision"],
                    "recall": res["recall"],
                    "f1": res["f1"],
                    "fnr": res["fnr"],
                    "fpr": res["fpr"],
                    "false_alerts_per_detected_fraud": res["false_alerts_per_detected_fraud"],
                    "tp": res["confusion_matrix"]["tp"],
                    "fp": res["confusion_matrix"]["fp"],
                    "fn": res["confusion_matrix"]["fn"],
                    "tn": res["confusion_matrix"]["tn"],
                }
            )

    # Stage 5: Freeze everything and evaluate ONCE on Holdout Test
    print("6. Freezing configuration and evaluating Holdout Test once...")
    X_te = win_prep.transform(merged.iloc[test_idx])
    raw_test_probs = selected_model.predict_proba(X_te)[:, 1]
    cal_test_probs = final_calibrator.transform(raw_test_probs)

    test_overall_metrics = evaluate_predictions(y_te, cal_test_probs, frozen_threshold)

    # Record Test metrics at the frozen validation threshold AND diagnostic test threshold points
    te_thr_points = _score_threshold_points(y_te, cal_test_probs)
    thr_rows.append(
        {
            "split": "test_frozen_threshold",
            "policy_key": "frozen_from_val_late",
            "policy": frozen_policy,
            "threshold": frozen_threshold,
            "precision": test_overall_metrics["precision"],
            "recall": test_overall_metrics["recall"],
            "f1": test_overall_metrics["f1"],
            "fnr": test_overall_metrics["fnr"],
            "fpr": test_overall_metrics["fpr"],
            "false_alerts_per_detected_fraud": test_overall_metrics["false_alerts_per_detected_fraud"],
            "tp": test_overall_metrics["confusion_matrix"]["tp"],
            "fp": test_overall_metrics["confusion_matrix"]["fp"],
            "fn": test_overall_metrics["confusion_matrix"]["fn"],
            "tn": test_overall_metrics["confusion_matrix"]["tn"],
        }
    )
    for key, res in te_thr_points.items():
        if res is not None:
            thr_rows.append(
                {
                    "split": "test_diagnostic_curve",
                    "policy_key": key,
                    "policy": res["policy"],
                    "threshold": res["threshold"],
                    "precision": res["precision"],
                    "recall": res["recall"],
                    "f1": res["f1"],
                    "fnr": res["fnr"],
                    "fpr": res["fpr"],
                    "false_alerts_per_detected_fraud": res["false_alerts_per_detected_fraud"],
                    "tp": res["confusion_matrix"]["tp"],
                    "fp": res["confusion_matrix"]["fp"],
                    "fn": res["confusion_matrix"]["fn"],
                    "tn": res["confusion_matrix"]["tn"],
                }
            )
    pd.DataFrame(thr_rows).to_csv(DOCS_DIR / "ieee_cis_threshold_analysis.csv", index=False)

    # Entity-overlap & entity-unseen evaluation on Test
    unseen_train_mask = splits["test_entity_unseen_in_train_mask"]
    seen_train_mask = splits["test_entity_seen_in_train_mask"]
    unseen_tv_mask = splits["test_entity_unseen_in_train_or_val_mask"]

    entity_eval_specs = [
        ("test_overall", np.ones(len(y_te), dtype=bool), "Full chronological Test partition"),
        ("test_entity_seen_in_train", seen_train_mask, "Test rows whose entity_proxy appeared in Train"),
        ("test_entity_unseen_in_train", unseen_train_mask, "Test rows whose entity_proxy NEVER appeared in Train"),
        ("test_entity_unseen_in_train_or_val", unseen_tv_mask, "Test rows whose entity_proxy NEVER appeared in Train or Val"),
    ]
    entity_metrics: Dict[str, Dict[str, Any]] = {}
    entity_csv_rows: List[Dict[str, Any]] = []
    for name, mask, desc in entity_eval_specs:
        ev = evaluate_predictions(y_te[mask], cal_test_probs[mask], frozen_threshold)
        ev["share_of_test_rows"] = float(mask.mean())
        ev["excluded_test_rows"] = int((~mask).sum())
        ev["excluded_test_share"] = float((~mask).mean())
        ev["description"] = desc
        entity_metrics[name] = ev
        entity_csv_rows.append(
            {
                "subset": name,
                "rows": ev["rows"],
                "share_of_test": ev["share_of_test_rows"],
                "excluded_rows": ev["excluded_test_rows"],
                "excluded_share": ev["excluded_test_share"],
                "fraud_count": ev["fraud_count"],
                "fraud_prevalence": ev["fraud_prevalence"],
                "roc_auc": ev["roc_auc"],
                "pr_auc": ev["pr_auc"],
                "precision": ev["precision"],
                "recall": ev["recall"],
                "f1": ev["f1"],
                "fnr": ev["fnr"],
                "fpr": ev["fpr"],
                "false_alerts_per_detected_fraud": ev["false_alerts_per_detected_fraud"],
                "brier_score": ev["brier_score"],
                "ece": ev["ece"],
                "gate_passed": ev["acceptance_gate"]["overall_passed"],
            }
        )
    pd.DataFrame(entity_csv_rows).to_csv(DOCS_DIR / "ieee_cis_entity_metrics.csv", index=False)

    # Segmented evaluations on Test (ProductCD & Amount bands)
    test_df_meta = merged.iloc[test_idx]
    segment_metrics: Dict[str, Dict[str, Any]] = {}
    for prod in sorted(test_df_meta["ProductCD"].astype(str).unique()):
        m = (test_df_meta["ProductCD"].astype(str) == prod).to_numpy()
        segment_metrics[f"ProductCD_{prod}"] = evaluate_predictions(y_te[m], cal_test_probs[m], frozen_threshold)

    amt_te = test_df_meta["TransactionAmt"].to_numpy(dtype=np.float64)
    amt_bands = [
        ("amt_le_10", amt_te <= 10.0),
        ("amt_10_to_50", (amt_te > 10.0) & (amt_te <= 50.0)),
        ("amt_50_to_100", (amt_te > 50.0) & (amt_te <= 100.0)),
        ("amt_100_to_250", (amt_te > 100.0) & (amt_te <= 250.0)),
        ("amt_250_to_500", (amt_te > 250.0) & (amt_te <= 500.0)),
        ("amt_500_to_1000", (amt_te > 500.0) & (amt_te <= 1000.0)),
        ("amt_gt_1000", amt_te > 1000.0),
    ]
    for bname, bm in amt_bands:
        if np.any(bm):
            segment_metrics[bname] = evaluate_predictions(y_te[bm], cal_test_probs[bm], frozen_threshold)

    # Chronological Test windows (3 equal-size chronological slices)
    n_te = len(y_te)
    w_bounds = [(0, n_te // 3), (n_te // 3, 2 * n_te // 3), (2 * n_te // 3, n_te)]
    dt_te = test_df_meta["TransactionDT"].to_numpy(dtype=np.float64)
    temporal_rows: List[Dict[str, Any]] = []
    for w_i, (s_i, e_i) in enumerate(w_bounds, start=1):
        ev = evaluate_predictions(y_te[s_i:e_i], cal_test_probs[s_i:e_i], frozen_threshold)
        temporal_rows.append(
            {
                "window_name": f"Test_Window_{w_i}",
                "dt_min": float(dt_te[s_i]),
                "dt_max": float(dt_te[e_i - 1]),
                "rows": ev["rows"],
                "fraud_count": ev["fraud_count"],
                "fraud_prevalence": ev["fraud_prevalence"],
                "roc_auc": ev["roc_auc"],
                "pr_auc": ev["pr_auc"],
                "precision": ev["precision"],
                "recall": ev["recall"],
                "f1": ev["f1"],
                "fnr": ev["fnr"],
                "brier_score": ev["brier_score"],
                "ece": ev["ece"],
            }
        )
    temporal_df = pd.DataFrame(temporal_rows)
    temporal_df.to_csv(DOCS_DIR / "ieee_cis_temporal_metrics.csv", index=False)

    # Stage 6: SHAP Explainability & PSI Drift
    print("7. Computing SHAP values (5,000 Test sample) and PSI covariate drift...")
    rng = np.random.default_rng(RANDOM_SEED)
    shap_sample_size = min(5000, len(X_te))
    shap_idx = np.sort(rng.choice(len(X_te), size=shap_sample_size, replace=False))
    X_shap = X_te[shap_idx]

    if isinstance(selected_model, xgb.XGBClassifier):
        try:
            explainer = shap.TreeExplainer(selected_model)
            shap_vals = explainer.shap_values(X_shap)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
        except Exception:
            # XGBoost 3.2 serializes base_score as bracketed string '[1.67e-1]'; use native C++ TreeSHAP
            contribs = selected_model.get_booster().predict(xgb.DMatrix(X_shap), pred_contribs=True)
            shap_vals = contribs[:, :-1]
    else:
        explainer = shap.TreeExplainer(selected_model)
        shap_vals = explainer.shap_values(X_shap)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)

    # Fraud vs Legit summary stats on Test for all retained features
    fraud_mask_te = y_te == 1
    legit_mask_te = y_te == 0

    psi_rows: List[Dict[str, Any]] = []
    X_val_all = np.vstack([X_ve, X_vl])
    for j, feat in enumerate(win_prep.fitted_features):
        tr_col = X_tr[:, j]
        va_col = X_val_all[:, j]
        te_col = X_te[:, j]
        psi_tr_va = compute_psi(tr_col, va_col)
        psi_tr_te = compute_psi(tr_col, te_col)

        f_vals = te_col[fraud_mask_te]
        l_vals = te_col[legit_mask_te]
        f_med = float(np.nanmedian(f_vals)) if np.any(~np.isnan(f_vals)) else None
        l_med = float(np.nanmedian(l_vals)) if np.any(~np.isnan(l_vals)) else None
        psi_rows.append(
            {
                "feature": feat,
                "feature_origin": classify_feature_origin(feat),
                "mean_abs_shap": float(mean_abs_shap[j]),
                "xgb_gain_importance": float(selected_model.feature_importances_[j])
                if hasattr(selected_model, "feature_importances_")
                else None,
                "psi_train_to_val": psi_tr_va,
                "psi_train_to_test": psi_tr_te,
                "test_missing_rate": float(np.mean(np.isnan(te_col))),
                "test_fraud_median": f_med,
                "test_legit_median": l_med,
            }
        )

    shap_psi_df = pd.DataFrame(psi_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_psi_df["shap_rank"] = np.arange(1, len(shap_psi_df) + 1)
    shap_psi_df.to_csv(MODELS_DIR / "shap_and_psi_summary.csv", index=False)

    # Also compute explicit PSI comparison of raw D* vs anchor-normalized D* for temporal drift report
    d_psi_rows: List[Dict[str, Any]] = []
    for d_col in DRIFTING_D_COLUMNS:
        anc_col = f"{d_col}_anchor"
        if d_col in merged.columns and anc_col in merged.columns:
            raw_psi = compute_psi(
                merged.iloc[train_idx][d_col].to_numpy(dtype=np.float32),
                merged.iloc[test_idx][d_col].to_numpy(dtype=np.float32),
            )
            anc_psi = compute_psi(
                merged.iloc[train_idx][anc_col].to_numpy(dtype=np.float32),
                merged.iloc[test_idx][anc_col].to_numpy(dtype=np.float32),
            )
            d_psi_rows.append(
                {
                    "feature": d_col,
                    "raw_psi_train_to_test": raw_psi,
                    "anchor_psi_train_to_test": anc_psi,
                    "psi_reduction": (float(raw_psi - anc_psi) if raw_psi is not None and anc_psi is not None else None),
                }
            )

    shap_origin_share = (
        shap_psi_df.groupby("feature_origin")["mean_abs_shap"].sum()
        / max(float(shap_psi_df["mean_abs_shap"].sum()), 1e-12)
    ).to_dict()

    print("8. Generating plots and saving model artifacts...")
    saved_plots = _generate_model_plots(
        feature_exp_df=feature_exp_df,
        model_comp_df=model_comp_df,
        cal_eval_curves=cal_eval_curves,
        y_test=y_te,
        test_probs=cal_test_probs,
        unseen_mask=unseen_train_mask,
        frozen_threshold=frozen_threshold,
        segment_metrics=segment_metrics,
        temporal_df=temporal_df,
        shap_df=shap_psi_df,
        psi_df=shap_psi_df,
    )

    # Save model & metadata artifacts under artifacts/ieee_cis_v1/models/
    model_version = "ieee_cis_xgb_v1.0.0"
    if isinstance(selected_model, xgb.XGBClassifier):
        selected_model.save_model(str(MODELS_DIR / "ieee_cis_xgb_v1.json"))
    joblib.dump(selected_model, MODELS_DIR / "ieee_cis_model_v1.joblib")
    joblib.dump(win_prep, MODELS_DIR / "preprocessor_v1.joblib")
    joblib.dump(final_calibrator, MODELS_DIR / "calibrator_v1.joblib")

    with open(ROOT / "artifacts" / "ieee_cis_v1" / "dataset_metadata.json", "r", encoding="utf-8") as f:
        ds_meta = json.load(f)

    feature_schema_doc = {
        "model_version": model_version,
        "feature_set_name": best_drift_name,
        "feature_count": len(win_prep.fitted_features),
        "ordered_features": win_prep.fitted_features,
        "excluded_raw_columns": list(EXCLUDED_RAW_COLUMNS),
        "canonical_schema_modified": False,
        "paysim_weights_reused": False,
    }
    with open(MODELS_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(feature_schema_doc, f, indent=2)

    with open(MODELS_DIR / "preprocessing_metadata.json", "w", encoding="utf-8") as f:
        json.dump(win_prep.to_metadata_dict(), f, indent=2)

    fe_config = {
        "feature_set_selected": best_drift_name,
        "d_feature_strategy": (
            "anchor_normalized_D (TransactionDT/86400 - D_i for i!=9)"
            if "E2" in best_drift_name
            else ("exclude_D" if "E3" in best_drift_name else "raw_D")
        ),
        "causal_history_window": "Strictly < TransactionDT via entity_proxy (card1|card2|addr1|P_emaildomain)",
        "train_only_frequency_encoded": [k for k in win_prep.freq_maps.keys()],
        "raw_TransactionDT_excluded": True,
        "isFraud_excluded": True,
        "TransactionID_excluded": True,
    }
    with open(MODELS_DIR / "feature_engineering_config.json", "w", encoding="utf-8") as f:
        json.dump(fe_config, f, indent=2)

    with open(MODELS_DIR / "calibrator_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_calibrator": best_cal_method,
                "calibrator_params": final_calibrator.to_config_dict(),
                "val_late_eval_comparison": cal_comparison,
                "fit_partition": "val_late (strictly separate from val_early and test)",
            },
            f,
            indent=2,
        )

    with open(MODELS_DIR / "threshold_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "frozen_threshold": frozen_threshold,
                "selection_policy": frozen_policy,
                "val_late_meets_full_gate": vl_gate_selection["val_meets_gate"],
                "val_late_threshold_diagnostics": vl_gate_selection,
                "acceptance_criteria": ACCEPTANCE_CRITERIA,
            },
            f,
            indent=2,
        )

    total_duration = round(time.perf_counter() - t_start, 2)
    rss_mb = _get_process_rss_mb()

    training_config = {
        "selected_candidate": selected_name,
        "model_family": str(best_row["model_family"]),
        "hyperparameters": selected_params,
        "random_seed": RANDOM_SEED,
        "train_rows": int(len(y_tr)),
        "val_early_rows": int(len(y_ve)),
        "val_late_rows": int(len(y_vl)),
        "test_rows": int(len(y_te)),
        "best_iteration": int(best_row["best_iteration"]),
        "selected_model_train_seconds": float(best_row["train_seconds"]),
        "total_pipeline_seconds": total_duration,
    }
    with open(MODELS_DIR / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(training_config, f, indent=2)

    evaluation_metrics = {
        "model_version": model_version,
        "selected_candidate": selected_name,
        "selected_feature_set": best_drift_name,
        "validation_early_metrics": {
            "roc_auc": float(best_row["val_early_roc_auc"]),
            "pr_auc": float(best_row["val_early_pr_auc"]),
            "log_loss": float(best_row["val_early_log_loss"]),
        },
        "validation_late_metrics_calibrated": evaluate_predictions(y_vl, vl_cal_probs, frozen_threshold),
        "calibration_comparison": cal_comparison,
        "test_overall_metrics": test_overall_metrics,
        "entity_sensitivity_metrics": entity_metrics,
        "test_segment_metrics": segment_metrics,
        "test_temporal_windows": temporal_rows,
        "shap_origin_share": {str(k): float(v) for k, v in shap_origin_share.items()},
        "d_feature_psi_comparison": d_psi_rows,
        "top30_shap_features": shap_psi_df.head(30).to_dict(orient="records"),
        "generated_plots": saved_plots,
    }
    with open(MODELS_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(evaluation_metrics, f, indent=2)

    model_metadata = {
        "model_version": model_version,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": "IEEE-CIS Fraud Detection (Vesta Corporation)",
        "dataset_hashes": {
            fname: rec["sha256"]
            for fname, rec in ds_meta["required_training_files"].items()
        },
        "live_backend_modified": False,
        "canonical_schema_modified": False,
        "paysim_artifacts_modified": False,
        "production_ready_for_indian_banking": False,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "xgboost_version": xgb.__version__,
            "scikit_learn_version": sklearn.__version__,
            "shap_version": shap.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
            "process_working_set_mb": rss_mb,
        },
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)

    print("9. Phase 6 pipeline completed successfully!")
    print(f"   Overall Test ROC-AUC={test_overall_metrics['roc_auc']:.4f}, PR-AUC={test_overall_metrics['pr_auc']:.4f}, "
          f"P={test_overall_metrics['precision']:.4f}, R={test_overall_metrics['recall']:.4f}, "
          f"F1={test_overall_metrics['f1']:.4f}, Gate={test_overall_metrics['acceptance_gate']['overall_passed']}")
    unseen_ev = entity_metrics["test_entity_unseen_in_train"]
    print(f"   Entity-Unseen Test ROC-AUC={unseen_ev['roc_auc']:.4f}, PR-AUC={unseen_ev['pr_auc']:.4f}, "
          f"P={unseen_ev['precision']:.4f}, R={unseen_ev['recall']:.4f}, F1={unseen_ev['f1']:.4f}")
    return evaluation_metrics


if __name__ == "__main__":
    reuse = "--reuse-comparisons" in sys.argv
    run_phase6_pipeline(reuse_comparisons=reuse)
