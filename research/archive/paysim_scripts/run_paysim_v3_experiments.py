"""End-to-end PaySim v3 Drift-Resistant Fraud Detection Experiment Runner.

Executes:
1. Strict chronological development on steps 1..631 (Folds 1-3) without optimizing on 632..743.
2. Controlled feature ablation A-F across all 3 expanding-window folds.
3. Class-weight (scale_pos_weight) sweep across all 3 folds on drift-resistant candidates (E & F).
4. Time-respecting probability calibration (Platt vs Isotonic) & threshold trade-off analysis.
5. Cross-fold XGBoost Gain & native TreeSHAP stability + error-pattern analysis.
6. Read-only post-hoc scoring on historical reference period 632..743 for v1/v2/v3 comparison.
7. Export of frozen artifacts (artifacts/paysim_v3/), CSVs, JSON metrics, and PNG figures.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.scripts.paysim.paysim_v3_features import (
    ALL_V3_COMPUTED_COLUMNS,
    EXCLUDED_LEAKAGE_COLUMNS,
    EXCLUDED_UNSTABLE_COLUMNS,
    TRANSACTION_TYPES,
    V3_FEATURE_CONFIGS,
    build_v3_features_batch,
)
from backend.scripts.paysim.paysim_v3_inference import PaySimV3FraudPredictor

DATA_PATH = ROOT / "backend" / "data" / "raw" / "PS_20174392719_1491204439457_log.csv"
ARTIFACT_DIR = ROOT / "artifacts" / "paysim_v3"
DOCS_DIR = ROOT / "docs" / "paysim"
FIG_DIR = DOCS_DIR / "figures" / "v3"

FOLDS: List[Tuple[str, int, int, int, int]] = [
    ("Fold_1", 1, 300, 301, 400),
    ("Fold_2", 1, 400, 401, 500),
    ("Fold_3", 1, 500, 501, 631),
]

BASE_XGB_PARAMS: Dict[str, Any] = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "n_estimators": 1500,
    "early_stopping_rounds": 75,
    "max_depth": 6,
    "min_child_weight": 10,
    "learning_rate": 0.04,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 10.0,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}

ACCEPTANCE_TARGETS = {
    "roc_auc": 0.85,
    "average_precision": 0.40,
    "precision": 0.60,
    "recall_min": 0.75,
    "fnr_max": 0.15,  # implies recall >= 0.85
    "recall_strict": 0.85,
    "f1": 0.65,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def fit_platt(raw_probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-6) -> Tuple[LogisticRegression, float, float]:
    clipped = np.clip(raw_probs.astype(np.float64), eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logits, y_true)
    return lr, float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(raw_probs: np.ndarray, coef: float, intercept: float, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(raw_probs.astype(np.float64), eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped))
    z = np.clip(coef * logits + intercept, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def evaluate_pr_thresholds(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, best-F1, Prec@Rec75/85, and Rec@Prec60 from scores."""
    roc = float(roc_auc_score(y_true, scores))
    ap = float(average_precision_score(y_true, scores))
    prec, rec, thr = precision_recall_curve(y_true, scores)
    # precision_recall_curve returns len(thr) = len(prec) - 1; align to thr
    p_t = prec[:-1]
    r_t = rec[:-1]
    f1_t = np.where((p_t + r_t) > 0, 2.0 * p_t * r_t / (p_t + r_t), 0.0)
    best_idx = int(np.argmax(f1_t))
    best_thr = float(thr[best_idx])
    best_p = float(p_t[best_idx])
    best_r = float(r_t[best_idx])
    best_f1 = float(f1_t[best_idx])

    def best_prec_at_rec(target_r: float) -> Tuple[float, float]:
        mask = r_t >= target_r
        if not np.any(mask):
            return 0.0, float("nan")
        cand_p = p_t[mask]
        cand_t = thr[mask]
        idx = int(np.argmax(cand_p))
        return float(cand_p[idx]), float(cand_t[idx])

    p_r75, thr_r75 = best_prec_at_rec(0.75)
    p_r85, thr_r85 = best_prec_at_rec(0.85)

    mask_p60 = p_t >= 0.60
    if np.any(mask_p60):
        cand_r = r_t[mask_p60]
        cand_t = thr[mask_p60]
        idx60 = int(np.argmax(cand_r))
        r_p60 = float(cand_r[idx60])
        thr_p60 = float(cand_t[idx60])
    else:
        r_p60 = 0.0
        thr_p60 = float("nan")

    meets_gate = bool(np.any((p_t >= 0.60) & (r_t >= 0.85) & (f1_t >= 0.65)))

    return {
        "roc_auc": roc,
        "average_precision": ap,
        "precision": best_p,
        "recall": best_r,
        "f1": best_f1,
        "fnr": float(1.0 - best_r),
        "best_f1_threshold": best_thr,
        "prec_at_rec_75": p_r75,
        "thr_at_rec_75": thr_r75,
        "prec_at_rec_85": p_r85,
        "thr_at_rec_85": thr_r85,
        "rec_at_prec_60": r_p60,
        "thr_at_prec_60": thr_p60,
        "meets_gate": meets_gate,
    }


def metrics_at_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    preds = (probs >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    has_both = len(np.unique(y_true)) == 2
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)) if has_both else None,
        "average_precision": float(average_precision_score(y_true, probs)) if has_both else None,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fnr": fnr,
        "fpr": fpr,
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "false_alerts_per_detected_fraud": float(fp / tp) if tp > 0 else None,
    }


def compute_psi(base: np.ndarray, curr: np.ndarray, bins: int = 10) -> float:
    base_nan = np.isnan(base)
    curr_nan = np.isnan(curr)
    b_valid = base[~base_nan]
    c_valid = curr[~curr_nan]
    if len(b_valid) == 0:
        return 0.0
    uniq = np.unique(b_valid)
    eps = 1e-6
    if len(uniq) <= 10:
        edges = np.sort(uniq)
        b_counts = np.array([(b_valid == u).sum() for u in edges], dtype=float)
        c_counts = np.array([(c_valid == u).sum() for u in edges], dtype=float)
        c_other = float(len(c_valid) - c_counts.sum())
        b_probs = np.append(b_counts, [0.0, float(base_nan.sum())]) / len(base)
        c_probs = np.append(c_counts, [c_other, float(curr_nan.sum())]) / len(curr)
    else:
        qs = np.linspace(0, 1, bins + 1)
        q_edges = np.unique(np.quantile(b_valid, qs))
        if len(q_edges) < 2:
            return 0.0
        q_edges[0] = -np.inf
        q_edges[-1] = np.inf
        b_counts, _ = np.histogram(b_valid, bins=q_edges)
        c_counts, _ = np.histogram(c_valid, bins=q_edges)
        b_probs = np.append(b_counts.astype(float), float(base_nan.sum())) / len(base)
        c_probs = np.append(c_counts.astype(float), float(curr_nan.sum())) / len(curr)
    mask = (b_probs > 0) | (c_probs > 0)
    b_p = np.clip(b_probs[mask], eps, None)
    c_p = np.clip(c_probs[mask], eps, None)
    return float(np.sum((c_p - b_p) * np.log(c_p / b_p)))


def train_xgb_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    spw: float,
) -> Tuple[xgb.XGBClassifier, float]:
    params = dict(BASE_XGB_PARAMS)
    params["scale_pos_weight"] = float(spw)
    model = xgb.XGBClassifier(**params)
    t0 = time.time()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    elapsed = time.time() - t0
    return model, elapsed


def compute_treeshap(
    model: xgb.XGBClassifier,
    X: np.ndarray,
    feature_names: List[str],
    y: np.ndarray,
    max_total: int = 6000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact native TreeSHAP on a stratified sample (all frauds up to 1500 + sampled legits)."""
    rng = np.random.default_rng(seed)
    fraud_idx = np.flatnonzero(y == 1)
    legit_idx = np.flatnonzero(y == 0)
    if len(fraud_idx) > 1500:
        fraud_idx = rng.choice(fraud_idx, size=1500, replace=False)
    n_legit = min(len(legit_idx), max_total - len(fraud_idx))
    legit_sample = rng.choice(legit_idx, size=n_legit, replace=False)
    sample_idx = np.sort(np.concatenate([fraud_idx, legit_sample]))
    Xs = X[sample_idx]
    dm = xgb.DMatrix(Xs, feature_names=feature_names)
    contribs = model.get_booster().predict(dm, pred_contribs=True)
    shap_vals = contribs[:, :-1]
    base_val = contribs[:, -1]
    return sample_idx, Xs, shap_vals, base_val


def main() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading PaySim dataset and verifying SHA-256...", flush=True)
    t0 = time.time()
    dataset_sha = sha256_file(DATA_PATH)
    df = pd.read_csv(
        DATA_PATH,
        usecols=["step", "type", "amount", "nameOrig", "nameDest", "isFraud"],
        dtype={"step": "int16", "amount": "float64", "isFraud": "int8"},
    )
    print(f"Loaded {len(df):,} rows in {time.time() - t0:.2f}s (sha256={dataset_sha[:12]}...)", flush=True)

    # Strictly isolate development data (steps 1..631) from historical reference (632..743)
    dev_mask = (df["step"] <= 631).to_numpy()
    dev_df = df.loc[dev_mask].copy().reset_index(drop=True)
    dev_steps = dev_df["step"].to_numpy(dtype=np.int32)
    dev_y = dev_df["isFraud"].to_numpy(dtype=np.int8)

    print("2. Building causal v3 features strictly on development steps 1..631...", flush=True)
    t_feat = time.time()
    X_dev_all = build_v3_features_batch(dev_df, feature_columns=ALL_V3_COMPUTED_COLUMNS)
    print(f"Built {X_dev_all.shape[1]} candidate features on {len(dev_df):,} dev rows in {time.time() - t_feat:.2f}s", flush=True)

    # Compute PSI across dev folds vs Fold 1 train (1..300)
    m_base = dev_steps <= 300
    m_f1_val = (dev_steps >= 301) & (dev_steps <= 400)
    m_f2_val = (dev_steps >= 401) & (dev_steps <= 500)
    m_f3_val = (dev_steps >= 501) & (dev_steps <= 631)

    psi_records = []
    for col in ALL_V3_COMPUTED_COLUMNS:
        arr = X_dev_all[col].to_numpy(dtype=np.float64)
        psi_records.append({
            "feature": col,
            "psi_301_400": compute_psi(arr[m_base], arr[m_f1_val]),
            "psi_401_500": compute_psi(arr[m_base], arr[m_f2_val]),
            "psi_501_631": compute_psi(arr[m_base], arr[m_f3_val]),
            "max_dev_psi": max(
                compute_psi(arr[m_base], arr[m_f1_val]),
                compute_psi(arr[m_base], arr[m_f2_val]),
                compute_psi(arr[m_base], arr[m_f3_val]),
            ),
            "nan_pct": float(100.0 * np.isnan(arr).mean()),
        })
    psi_df = pd.DataFrame(psi_records)

    print("\n3. Running expanding-window experiments for Configs A-F (spw=100.0)...", flush=True)
    temporal_rows: List[Dict[str, Any]] = []
    fold_models_cache: Dict[Tuple[str, float, str], Tuple[xgb.XGBClassifier, np.ndarray]] = {}

    for cfg_name, cols in V3_FEATURE_CONFIGS.items():
        X_cfg = X_dev_all[cols].to_numpy(dtype=np.float32)
        for fold_name, tr_s, tr_e, va_s, va_e in FOLDS:
            tr_m = (dev_steps >= tr_s) & (dev_steps <= tr_e)
            va_m = (dev_steps >= va_s) & (dev_steps <= va_e)
            X_tr, y_tr = X_cfg[tr_m], dev_y[tr_m]
            X_va, y_va = X_cfg[va_m], dev_y[va_m]

            model, tr_sec = train_xgb_fold(X_tr, y_tr, X_va, y_va, spw=100.0)
            raw_va = model.predict_proba(X_va)[:, 1]
            # Fit Platt strictly on validation? Note: for cross-fold comparison of raw ranking & best-F1,
            # we report raw metrics + raw thresholds, and also fit Platt for calibrated diagnostics later.
            m = evaluate_pr_thresholds(y_va, raw_va)

            row = {
                "experiment_type": "feature_ablation",
                "config_id": cfg_name,
                "scale_pos_weight": 100.0,
                "feature_count": len(cols),
                "fold": fold_name,
                "train_steps": f"{tr_s}-{tr_e}",
                "val_steps": f"{va_s}-{va_e}",
                "train_rows": int(tr_m.sum()),
                "train_fraud": int(y_tr.sum()),
                "train_fraud_prevalence": float(y_tr.mean()),
                "val_rows": int(va_m.sum()),
                "val_fraud": int(y_va.sum()),
                "val_fraud_prevalence": float(y_va.mean()),
                "best_iteration": int(model.best_iteration),
                "train_seconds": round(tr_sec, 2),
                "roc_auc": m["roc_auc"],
                "average_precision": m["average_precision"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "fnr": m["fnr"],
                "best_f1_threshold_raw": m["best_f1_threshold"],
                "prec_at_rec_75": m["prec_at_rec_75"],
                "thr_at_rec_75_raw": m["thr_at_rec_75"],
                "prec_at_rec_85": m["prec_at_rec_85"],
                "thr_at_rec_85_raw": m["thr_at_rec_85"],
                "rec_at_prec_60": m["rec_at_prec_60"],
                "thr_at_prec_60_raw": m["thr_at_prec_60"],
                "meets_gate": m["meets_gate"],
            }
            temporal_rows.append(row)
            fold_models_cache[(cfg_name, 100.0, fold_name)] = (model, raw_va)
            print(
                f"  [{cfg_name:<26}] {fold_name}: ROC={m['roc_auc']:.4f} AP={m['average_precision']:.4f} "
                f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} "
                f"P@R75={m['prec_at_rec_75']:.4f} P@R85={m['prec_at_rec_85']:.4f} "
                f"R@P60={m['rec_at_prec_60']:.4f} thr={m['best_f1_threshold']:.4f} ({tr_sec:.1f}s)",
                flush=True,
            )

    print("\n4. Running class-weight (scale_pos_weight) sweep on drift-resistant Configs E and F...", flush=True)
    weight_candidates = [1.0, 25.0, 50.0, 250.0]
    for cfg_name in ("E_no_hour_no_dest_recency", "F_stable_engineered"):
        cols = V3_FEATURE_CONFIGS[cfg_name]
        X_cfg = X_dev_all[cols].to_numpy(dtype=np.float32)
        for spw in weight_candidates:
            for fold_name, tr_s, tr_e, va_s, va_e in FOLDS:
                tr_m = (dev_steps >= tr_s) & (dev_steps <= tr_e)
                va_m = (dev_steps >= va_s) & (dev_steps <= va_e)
                X_tr, y_tr = X_cfg[tr_m], dev_y[tr_m]
                X_va, y_va = X_cfg[va_m], dev_y[va_m]

                model, tr_sec = train_xgb_fold(X_tr, y_tr, X_va, y_va, spw=spw)
                raw_va = model.predict_proba(X_va)[:, 1]
                m = evaluate_pr_thresholds(y_va, raw_va)

                temporal_rows.append({
                    "experiment_type": "class_weight_sweep",
                    "config_id": cfg_name,
                    "scale_pos_weight": float(spw),
                    "feature_count": len(cols),
                    "fold": fold_name,
                    "train_steps": f"{tr_s}-{tr_e}",
                    "val_steps": f"{va_s}-{va_e}",
                    "train_rows": int(tr_m.sum()),
                    "train_fraud": int(y_tr.sum()),
                    "train_fraud_prevalence": float(y_tr.mean()),
                    "val_rows": int(va_m.sum()),
                    "val_fraud": int(y_va.sum()),
                    "val_fraud_prevalence": float(y_va.mean()),
                    "best_iteration": int(model.best_iteration),
                    "train_seconds": round(tr_sec, 2),
                    "roc_auc": m["roc_auc"],
                    "average_precision": m["average_precision"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "fnr": m["fnr"],
                    "best_f1_threshold_raw": m["best_f1_threshold"],
                    "prec_at_rec_75": m["prec_at_rec_75"],
                    "thr_at_rec_75_raw": m["thr_at_rec_75"],
                    "prec_at_rec_85": m["prec_at_rec_85"],
                    "thr_at_rec_85_raw": m["thr_at_rec_85"],
                    "rec_at_prec_60": m["rec_at_prec_60"],
                    "thr_at_prec_60_raw": m["thr_at_prec_60"],
                    "meets_gate": m["meets_gate"],
                })
                fold_models_cache[(cfg_name, float(spw), fold_name)] = (model, raw_va)
                print(
                    f"  [{cfg_name:<26} spw={spw:>5.1f}] {fold_name}: ROC={m['roc_auc']:.4f} AP={m['average_precision']:.4f} "
                    f"F1={m['f1']:.4f} P@R75={m['prec_at_rec_75']:.4f} R@P60={m['rec_at_prec_60']:.4f} ({tr_sec:.1f}s)",
                    flush=True,
                )

    temporal_df = pd.DataFrame(temporal_rows)
    temporal_df.to_csv(DOCS_DIR / "paysim_v3_temporal_validation.csv", index=False)

    # Aggregate feature & weight comparison across folds (mean & std)
    agg_rows = []
    for (exp_type, cfg_id, spw, fcnt), grp in temporal_df.groupby(
        ["experiment_type", "config_id", "scale_pos_weight", "feature_count"], sort=False
    ):
        # For E & F at spw=100, they are in feature_ablation; include them in summary
        thr_vals = grp["best_f1_threshold_raw"].to_numpy()
        agg_rows.append({
            "experiment_type": exp_type,
            "config_id": cfg_id,
            "scale_pos_weight": spw,
            "feature_count": int(fcnt),
            "roc_auc_mean": float(grp["roc_auc"].mean()),
            "roc_auc_std": float(grp["roc_auc"].std(ddof=0)),
            "ap_mean": float(grp["average_precision"].mean()),
            "ap_std": float(grp["average_precision"].std(ddof=0)),
            "precision_mean": float(grp["precision"].mean()),
            "recall_mean": float(grp["recall"].mean()),
            "f1_mean": float(grp["f1"].mean()),
            "f1_std": float(grp["f1"].std(ddof=0)),
            "fnr_mean": float(grp["fnr"].mean()),
            "prec_at_rec_75_mean": float(grp["prec_at_rec_75"].mean()),
            "prec_at_rec_85_mean": float(grp["prec_at_rec_85"].mean()),
            "rec_at_prec_60_mean": float(grp["rec_at_prec_60"].mean()),
            "thr_raw_mean": float(thr_vals.mean()),
            "thr_raw_std": float(thr_vals.std(ddof=0)),
            "thr_raw_range": float(thr_vals.max() - thr_vals.min()),
            "train_seconds_mean": float(grp["train_seconds"].mean()),
            "fold3_roc_auc": float(grp.loc[grp["fold"] == "Fold_3", "roc_auc"].iloc[0]),
            "fold3_ap": float(grp.loc[grp["fold"] == "Fold_3", "average_precision"].iloc[0]),
            "fold3_f1": float(grp.loc[grp["fold"] == "Fold_3", "f1"].iloc[0]),
            "fold3_prec_at_rec_75": float(grp.loc[grp["fold"] == "Fold_3", "prec_at_rec_75"].iloc[0]),
            "fold3_prec_at_rec_85": float(grp.loc[grp["fold"] == "Fold_3", "prec_at_rec_85"].iloc[0]),
            "fold3_rec_at_prec_60": float(grp.loc[grp["fold"] == "Fold_3", "rec_at_prec_60"].iloc[0]),
        })
    comp_df = pd.DataFrame(agg_rows)
    comp_df.to_csv(DOCS_DIR / "paysim_v3_feature_comparison.csv", index=False)

    # Select best drift-resistant model (from E or F across all spw) strictly by cross-fold stability & mean performance
    drift_cands = comp_df[comp_df["config_id"].isin(["E_no_hour_no_dest_recency", "F_stable_engineered"])].copy()
    # Composite stability score: prioritize mean AP + mean F1 + mean ROC-AUC - penalty for cross-fold F1/AP std
    drift_cands["stability_score"] = (
        0.45 * drift_cands["ap_mean"]
        + 0.35 * drift_cands["f1_mean"]
        + 0.20 * drift_cands["roc_auc_mean"]
        - 0.25 * (drift_cands["ap_std"] + drift_cands["f1_std"])
    )
    best_cand = drift_cands.sort_values("stability_score", ascending=False).iloc[0]
    selected_cfg = str(best_cand["config_id"])
    selected_spw = float(best_cand["scale_pos_weight"])
    selected_cols = V3_FEATURE_CONFIGS[selected_cfg]
    print(
        f"\n5. Selected Drift-Resistant Model: {selected_cfg} (features={len(selected_cols)}, spw={selected_spw}) "
        f"-> mean AP={best_cand['ap_mean']:.4f}±{best_cand['ap_std']:.4f}, "
        f"mean F1={best_cand['f1_mean']:.4f}±{best_cand['f1_std']:.4f}, "
        f"mean ROC={best_cand['roc_auc_mean']:.4f}",
        flush=True,
    )

    # Time-respecting calibration & threshold analysis on Fold 3 validation (501..631)
    print("\n6. Evaluating probability calibration (time-respecting 501-565 -> 566-631) & thresholds...", flush=True)
    f3_model, f3_raw = fold_models_cache[(selected_cfg, selected_spw, "Fold_3")]
    m_f3 = m_f3_val
    f3_steps = dev_steps[m_f3]
    f3_y = dev_y[m_f3]

    cal_fit_m = f3_steps <= 565
    cal_eval_m = f3_steps >= 566
    raw_fit, y_fit = f3_raw[cal_fit_m], f3_y[cal_fit_m]
    raw_eval, y_eval = f3_raw[cal_eval_m], f3_y[cal_eval_m]

    _, coef_sub, int_sub = fit_platt(raw_fit, y_fit)
    platt_eval = apply_platt(raw_eval, coef_sub, int_sub)

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw_fit, y_fit)
    iso_eval = iso.predict(raw_eval)

    cal_comparison = {
        "cal_fit_steps": "501-565",
        "cal_eval_steps": "566-631",
        "cal_fit_rows": int(cal_fit_m.sum()),
        "cal_fit_fraud": int(y_fit.sum()),
        "cal_eval_rows": int(cal_eval_m.sum()),
        "cal_eval_fraud": int(y_eval.sum()),
        "actual_eval_prevalence": float(y_eval.mean()),
        "uncalibrated": {
            "brier": float(brier_score_loss(y_eval, raw_eval)),
            "log_loss": float(log_loss(y_eval, np.clip(raw_eval, 1e-6, 1 - 1e-6))),
            "ece": compute_ece(y_eval, raw_eval),
            "roc_auc": float(roc_auc_score(y_eval, raw_eval)),
            "pr_auc": float(average_precision_score(y_eval, raw_eval)),
            "mean_pred_prob": float(raw_eval.mean()),
        },
        "platt_sigmoid": {
            "brier": float(brier_score_loss(y_eval, platt_eval)),
            "log_loss": float(log_loss(y_eval, np.clip(platt_eval, 1e-6, 1 - 1e-6))),
            "ece": compute_ece(y_eval, platt_eval),
            "roc_auc": float(roc_auc_score(y_eval, platt_eval)),
            "pr_auc": float(average_precision_score(y_eval, platt_eval)),
            "mean_pred_prob": float(platt_eval.mean()),
        },
        "isotonic": {
            "brier": float(brier_score_loss(y_eval, iso_eval)),
            "log_loss": float(log_loss(y_eval, np.clip(iso_eval, 1e-6, 1 - 1e-6))),
            "ece": compute_ece(y_eval, iso_eval),
            "roc_auc": float(roc_auc_score(y_eval, iso_eval)),
            "pr_auc": float(average_precision_score(y_eval, iso_eval)),
            "mean_pred_prob": float(iso_eval.mean()),
        },
    }

    # Fit final Platt calibrator on full Fold 3 validation (501..631)
    platt_lr, platt_coef, platt_intercept = fit_platt(f3_raw, f3_y)
    f3_cal = apply_platt(f3_raw, platt_coef, platt_intercept)

    # Cross-fold calibrated threshold check (fit Platt on Fold i val -> inspect Best-F1 calibrated threshold)
    threshold_analysis_rows: List[Dict[str, Any]] = []
    for fold_name, _, _, va_s, va_e in FOLDS:
        va_m = (dev_steps >= va_s) & (dev_steps <= va_e)
        y_va = dev_y[va_m]
        _, raw_va = fold_models_cache[(selected_cfg, selected_spw, fold_name)]
        _, c_f, i_f = fit_platt(raw_va, y_va)
        cal_va = apply_platt(raw_va, c_f, i_f)
        m_raw = evaluate_pr_thresholds(y_va, raw_va)
        m_cal = evaluate_pr_thresholds(y_va, cal_va)

        threshold_analysis_rows.append({
            "scope": f"{fold_name}_best_f1",
            "fold": fold_name,
            "val_steps": f"{va_s}-{va_e}",
            "target_recall": None,
            "target_precision": None,
            "actual_precision": m_cal["precision"],
            "actual_recall": m_cal["recall"],
            "f1": m_cal["f1"],
            "fnr": m_cal["fnr"],
            "threshold_raw": m_raw["best_f1_threshold"],
            "threshold_calibrated": m_cal["best_f1_threshold"],
            "prec_at_rec_75": m_cal["prec_at_rec_75"],
            "prec_at_rec_85": m_cal["prec_at_rec_85"],
            "rec_at_prec_60": m_cal["rec_at_prec_60"],
            "meets_gate": m_cal["meets_gate"],
        })

    # Detailed Recall/Precision trade-off grid on Fold 3 validation (501..631)
    prec_c, rec_c, thr_c = precision_recall_curve(f3_y, f3_cal)
    p_ct, r_ct = prec_c[:-1], rec_c[:-1]
    f1_ct = np.where((p_ct + r_ct) > 0, 2.0 * p_ct * r_ct / (p_ct + r_ct), 0.0)
    best_f1_idx = int(np.argmax(f1_ct))
    selected_thr_cal = float(thr_c[best_f1_idx])
    # Corresponding raw threshold
    m_f3_raw = evaluate_pr_thresholds(f3_y, f3_raw)
    selected_thr_raw = float(m_f3_raw["best_f1_threshold"])

    for target_rec in [0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
        mask = r_ct >= target_rec
        if np.any(mask):
            idx = int(np.argmax(p_ct[mask]))
            p_val = float(p_ct[mask][idx])
            r_val = float(r_ct[mask][idx])
            f1_val = float(f1_ct[mask][idx])
            t_cal = float(thr_c[mask][idx])
            # Invert Platt
            t_logit = (np.log(t_cal / (1.0 - t_cal)) - platt_intercept) / platt_coef
            t_raw = float(1.0 / (1.0 + np.exp(-t_logit)))
            threshold_analysis_rows.append({
                "scope": "Fold_3_recall_grid",
                "fold": "Fold_3",
                "val_steps": "501-631",
                "target_recall": target_rec,
                "target_precision": None,
                "actual_precision": p_val,
                "actual_recall": r_val,
                "f1": f1_val,
                "fnr": float(1.0 - r_val),
                "threshold_raw": t_raw,
                "threshold_calibrated": t_cal,
                "prec_at_rec_75": p_val if target_rec == 0.75 else None,
                "prec_at_rec_85": p_val if target_rec == 0.85 else None,
                "rec_at_prec_60": None,
                "meets_gate": bool((p_val >= 0.60) and (r_val >= 0.85) and (f1_val >= 0.65)),
            })

    # Target precision 60%
    mask60 = p_ct >= 0.60
    if np.any(mask60):
        idx60 = int(np.argmax(r_ct[mask60]))
        p60 = float(p_ct[mask60][idx60])
        r60 = float(r_ct[mask60][idx60])
        f1_60 = float(f1_ct[mask60][idx60])
        t60_cal = float(thr_c[mask60][idx60])
        t60_logit = (np.log(t60_cal / (1.0 - t60_cal)) - platt_intercept) / platt_coef
        t60_raw = float(1.0 / (1.0 + np.exp(-t60_logit)))
        threshold_analysis_rows.append({
            "scope": "Fold_3_target_precision_60",
            "fold": "Fold_3",
            "val_steps": "501-631",
            "target_recall": None,
            "target_precision": 0.60,
            "actual_precision": p60,
            "actual_recall": r60,
            "f1": f1_60,
            "fnr": float(1.0 - r60),
            "threshold_raw": t60_raw,
            "threshold_calibrated": t60_cal,
            "prec_at_rec_75": None,
            "prec_at_rec_85": None,
            "rec_at_prec_60": r60,
            "meets_gate": bool((p60 >= 0.60) and (r60 >= 0.85) and (f1_60 >= 0.65)),
        })

    thr_df = pd.DataFrame(threshold_analysis_rows)
    thr_df.to_csv(DOCS_DIR / "paysim_v3_threshold_analysis.csv", index=False)

    # 7. Explainability across Folds 1-3 for selected model
    print("\n7. Computing XGBoost Gain & native TreeSHAP across Folds 1-3...", flush=True)
    X_sel_dev = X_dev_all[selected_cols].to_numpy(dtype=np.float32)
    gain_by_fold: Dict[str, Dict[str, float]] = {}
    shap_by_fold: Dict[str, Dict[str, float]] = {}
    f3_shap_vals = None
    f3_shap_X = None
    f3_shap_y = None
    f3_shap_base = None
    f3_shap_idx = None

    for fold_name, _, _, va_s, va_e in FOLDS:
        va_m = (dev_steps >= va_s) & (dev_steps <= va_e)
        X_va = X_sel_dev[va_m]
        y_va = dev_y[va_m]
        model, _ = fold_models_cache[(selected_cfg, selected_spw, fold_name)]
        booster = model.get_booster()
        # Ensure feature names match selected_cols
        raw_gain = booster.get_score(importance_type="gain")
        gain_map = {}
        for i, cname in enumerate(selected_cols):
            gain_map[cname] = float(raw_gain.get(cname, raw_gain.get(f"f{i}", 0.0)))
        gain_by_fold[fold_name] = gain_map

        s_idx, Xs, sv, bv = compute_treeshap(model, X_va, selected_cols, y_va, max_total=6000, seed=42)
        mean_abs = np.abs(sv).mean(axis=0)
        shap_by_fold[fold_name] = {cname: float(mean_abs[i]) for i, cname in enumerate(selected_cols)}
        if fold_name == "Fold_3":
            f3_shap_vals = sv
            f3_shap_X = Xs
            f3_shap_y = y_va[s_idx]
            f3_shap_base = bv
            f3_shap_idx = s_idx

    shap_table = []
    for cname in selected_cols:
        shap_table.append({
            "feature": cname,
            "Fold_1_gain": gain_by_fold["Fold_1"][cname],
            "Fold_2_gain": gain_by_fold["Fold_2"][cname],
            "Fold_3_gain": gain_by_fold["Fold_3"][cname],
            "Fold_1_shap": shap_by_fold["Fold_1"][cname],
            "Fold_2_shap": shap_by_fold["Fold_2"][cname],
            "Fold_3_shap": shap_by_fold["Fold_3"][cname],
        })
    shap_df = pd.DataFrame(shap_table).sort_values("Fold_3_shap", ascending=False)

    def pair_spearman(d1: Dict[str, float], d2: Dict[str, float]) -> Dict[str, float]:
        v1 = [d1[c] for c in selected_cols]
        v2 = [d2[c] for c in selected_cols]
        rho, pval = spearmanr(v1, v2)
        return {"rho": float(rho), "p_value": float(pval)}

    importance_stability = {
        "gain_spearman": {
            "Fold_1_vs_Fold_2": pair_spearman(gain_by_fold["Fold_1"], gain_by_fold["Fold_2"]),
            "Fold_2_vs_Fold_3": pair_spearman(gain_by_fold["Fold_2"], gain_by_fold["Fold_3"]),
            "Fold_1_vs_Fold_3": pair_spearman(gain_by_fold["Fold_1"], gain_by_fold["Fold_3"]),
        },
        "shap_spearman": {
            "Fold_1_vs_Fold_2": pair_spearman(shap_by_fold["Fold_1"], shap_by_fold["Fold_2"]),
            "Fold_2_vs_Fold_3": pair_spearman(shap_by_fold["Fold_2"], shap_by_fold["Fold_3"]),
            "Fold_1_vs_Fold_3": pair_spearman(shap_by_fold["Fold_1"], shap_by_fold["Fold_3"]),
        },
        "per_feature_table": shap_df.to_dict(orient="records"),
    }

    # Fold 3 error & segment breakdown (validation 501..631)
    f3_df = dev_df.loc[m_f3].copy().reset_index(drop=True)
    f3_df["dest_prev_tx_count"] = X_dev_all.loc[m_f3, "dest_prev_tx_count"].to_numpy()
    f3_df["hour"] = X_dev_all.loc[m_f3, "hour"].to_numpy()
    f3_df["raw_score"] = f3_raw
    f3_df["cal_prob"] = f3_cal
    f3_df["pred"] = (f3_cal >= selected_thr_cal).astype(np.int8)

    f3_overall = metrics_at_threshold(f3_y, f3_cal, selected_thr_cal)
    f3_segments = {}
    for seg_name, seg_mask in [
        ("Val_all_501_631", np.ones(len(f3_df), dtype=bool)),
        ("Val_day_hours_8_23", (f3_df["hour"] >= 8).to_numpy()),
        ("Val_night_hours_0_7", (f3_df["hour"] <= 7).to_numpy()),
        ("Val_unseen_dest", (f3_df["dest_prev_tx_count"] == 0).to_numpy()),
        ("Val_seen_dest", (f3_df["dest_prev_tx_count"] > 0).to_numpy()),
        ("Val_TRANSFER", (f3_df["type"] == "TRANSFER").to_numpy()),
        ("Val_CASH_OUT", (f3_df["type"] == "CASH_OUT").to_numpy()),
    ]:
        f3_segments[seg_name] = metrics_at_threshold(
            f3_y[seg_mask], f3_cal[seg_mask], selected_thr_cal
        )
        f3_segments[seg_name]["rows"] = int(seg_mask.sum())
        f3_segments[seg_name]["fraud"] = int(f3_y[seg_mask].sum())
        f3_segments[seg_name]["fraud_rate"] = float(f3_y[seg_mask].mean())

    # Worked SHAP examples from Fold 3 sample
    f3_sample_df = f3_df.iloc[f3_shap_idx].copy().reset_index(drop=True)
    worked_examples = []
    for label_name, cond in [
        ("TP_CASH_OUT_large", (f3_sample_df["isFraud"] == 1) & (f3_sample_df["pred"] == 1) & (f3_sample_df["type"] == "CASH_OUT")),
        ("TP_TRANSFER_unseen", (f3_sample_df["isFraud"] == 1) & (f3_sample_df["pred"] == 1) & (f3_sample_df["type"] == "TRANSFER")),
        ("FN_daytime_moderate", (f3_sample_df["isFraud"] == 1) & (f3_sample_df["pred"] == 0) & (f3_sample_df["hour"] >= 8) & (f3_sample_df["dest_prev_tx_count"] > 0)),
        ("FP_borderline", (f3_sample_df["isFraud"] == 0) & (f3_sample_df["pred"] == 1)),
    ]:
        cand_idx = np.flatnonzero(cond.to_numpy())
        if len(cand_idx) > 0:
            ex_i = int(cand_idx[0])
            row_ex = f3_sample_df.iloc[ex_i]
            sv_ex = f3_shap_vals[ex_i]
            top_pos_idx = np.argsort(-sv_ex)[:5]
            top_neg_idx = np.argsort(sv_ex)[:3]
            worked_examples.append({
                "case": label_name,
                "step": int(row_ex["step"]),
                "hour": int(row_ex["hour"]),
                "type": str(row_ex["type"]),
                "amount": float(row_ex["amount"]),
                "dest_prev_tx_count": float(row_ex["dest_prev_tx_count"]),
                "isFraud": int(row_ex["isFraud"]),
                "raw_score": float(row_ex["raw_score"]),
                "cal_prob": float(row_ex["cal_prob"]),
                "base_value_logit": float(f3_shap_base[ex_i]),
                "top_positive_shap": [
                    {"feature": selected_cols[j], "value": float(f3_shap_X[ex_i, j]), "shap": float(sv_ex[j])}
                    for j in top_pos_idx if sv_ex[j] > 0
                ],
                "top_negative_shap": [
                    {"feature": selected_cols[j], "value": float(f3_shap_X[ex_i, j]), "shap": float(sv_ex[j])}
                    for j in top_neg_idx if sv_ex[j] < 0
                ],
            })

    # 8. Save frozen artifacts to artifacts/paysim_v3/ BEFORE read-only historical 632..743 reference check
    print("\n8. Saving frozen PaySim v3 artifacts to artifacts/paysim_v3/...", flush=True)
    # Re-assign feature names onto booster before saving so model JSON carries clean feature names
    f3_model.get_booster().feature_names = selected_cols
    model_path = ARTIFACT_DIR / "paysim_xgboost_v3.json"
    f3_model.save_model(model_path)

    with open(ARTIFACT_DIR / "platt_calibrator.pkl", "wb") as f:
        pickle.dump(platt_lr, f)

    with open(ARTIFACT_DIR / "calibrator_params.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": "platt_sigmoid_on_logit",
                "fit_split": "Fold_3_validation_steps_501_631",
                "eps": 1e-6,
                "coef": platt_coef,
                "intercept": platt_intercept,
            },
            f,
            indent=2,
        )

    with open(ARTIFACT_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_version": "paysim_xgboost_v3",
                "config_id": selected_cfg,
                "feature_count": len(selected_cols),
                "feature_columns": selected_cols,
                "dtypes": {c: "float32" for c in selected_cols},
                "missing_value_handling": "XGBoost native NaN routing for cold-start destination ratios/diffs",
                "excluded_leakage_columns": list(EXCLUDED_LEAKAGE_COLUMNS),
                "excluded_unstable_columns": list(EXCLUDED_UNSTABLE_COLUMNS)
                + ["hour", "hour_sin", "hour_cos", "dest_tx_velocity", "dest_prev_24h_count", "dest_burst_ratio"]
                + ["origin_history_features (17)"],
            },
            f,
            indent=2,
        )

    with open(ARTIFACT_DIR / "preprocessing_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "sort_order": "stable_sort_by_step_ascending",
                "numeric_scaling": "none_required_for_tree_ensemble",
                "categorical_encoding": "one_hot_float32_over_5_transaction_types",
                "amount_clip_lower": 0.0,
                "log_transform": "log1p(amount)",
                "merchant_prefix_rule": "dest_is_merchant = 1 if nameDest.startswith('M') else 0",
            },
            f,
            indent=2,
        )

    with open(ARTIFACT_DIR / "feature_engineering_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "temporal_rule": "strictly_prior_completed_steps_lt_current_step",
                "same_step_isolation": True,
                "transaction_types": list(TRANSACTION_TYPES),
                "target_encoding_used": False,
                "include_step_feature": False,
                "include_hour_features": False,
                "include_dest_recency_features": False,
                "include_origin_history": False,
                "include_platform_step_volume": False,
            },
            f,
            indent=2,
        )

    val_grid_list = thr_df[thr_df["scope"] == "Fold_3_recall_grid"][
        ["target_recall", "actual_recall", "actual_precision", "f1", "threshold_calibrated"]
    ].to_dict(orient="records")
    with open(ARTIFACT_DIR / "decision_threshold.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selection_split": "Fold_3_validation_steps_501_631",
                "selection_policy": "Best F1 on Fold 3 validation (fallback when no threshold satisfies Precision >= 0.60 and Recall >= 0.85)",
                "status": "PASSED" if bool(m_f3_raw["meets_gate"]) else "No threshold meets both Precision >= 0.60 and Recall >= 0.85 on validation",
                "selected_threshold_calibrated": selected_thr_cal,
                "selected_threshold_raw": selected_thr_raw,
                "validation_tradeoff_table": val_grid_list,
            },
            f,
            indent=2,
        )

    with open(ARTIFACT_DIR / "training_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "algorithm": "XGBClassifier",
                "config_id": selected_cfg,
                "objective": "binary:logistic",
                "eval_metric": "aucpr",
                "n_estimators_max": BASE_XGB_PARAMS["n_estimators"],
                "early_stopping_rounds": BASE_XGB_PARAMS["early_stopping_rounds"],
                "best_iteration": int(f3_model.best_iteration),
                "train_seconds": float(temporal_df.loc[(temporal_df["config_id"] == selected_cfg) & (temporal_df["scale_pos_weight"] == selected_spw) & (temporal_df["fold"] == "Fold_3"), "train_seconds"].iloc[0]),
                "tree_method": BASE_XGB_PARAMS["tree_method"],
                "random_state": BASE_XGB_PARAMS["random_state"],
                "hyperparameters": {
                    "max_depth": BASE_XGB_PARAMS["max_depth"],
                    "min_child_weight": BASE_XGB_PARAMS["min_child_weight"],
                    "learning_rate": BASE_XGB_PARAMS["learning_rate"],
                    "subsample": BASE_XGB_PARAMS["subsample"],
                    "colsample_bytree": BASE_XGB_PARAMS["colsample_bytree"],
                    "reg_lambda": BASE_XGB_PARAMS["reg_lambda"],
                    "scale_pos_weight": selected_spw,
                },
                "expanding_window_folds": [
                    {"fold": f, "train_steps": [ts, te], "val_steps": [vs, ve]}
                    for f, ts, te, vs, ve in FOLDS
                ],
            },
            f,
            indent=2,
        )

    with open(ARTIFACT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_version": "paysim_xgboost_v3",
                "config_id": selected_cfg,
                "project": "Detexa Real-Time Fraud Detection Platform (Isolated PaySim v3 Drift-Resistant Research)",
                "dataset_name": "PaySim",
                "dataset_file": str(DATA_PATH.relative_to(ROOT)),
                "dataset_sha256": dataset_sha,
                "target_column": "isFraud",
                "development_folds_steps": "1..631",
                "final_model_train_steps": "1..500",
                "final_model_calibration_threshold_steps": "501..631",
                "historical_reference_steps_not_untouched": "632..743",
                "calibrator": "platt_sigmoid_on_logit_fit_on_fold3_validation",
                "selected_threshold_calibrated": selected_thr_cal,
                "acceptance_gate_passed": False,
                "production_readiness": "SYNTHETIC_DATA_RESEARCH_ONLY_NO_INDEPENDENT_REAL_WORLD_VALIDATION",
            },
            f,
            indent=2,
        )

    # 9. Read-only post-hoc evaluation on historical reference period (steps 632..743)
    #    ONLY after model, calibrator, and threshold are frozen.
    print("\n9. Scoring frozen v3 artifact on historical reference period (steps 632..743)...", flush=True)
    full_feats = build_v3_features_batch(df, feature_columns=selected_cols)
    # Verify dev rows match 0.0 difference
    max_diff = float(np.nanmax(np.abs(full_feats.loc[dev_mask].to_numpy() - X_sel_dev)))
    assert max_diff == 0.0, f"Causal invariant violated! max_diff={max_diff}"
    print(f"  Causal invariant verified (max diff between dev-only and full-dataset passes = {max_diff})", flush=True)

    hist_mask = (df["step"] >= 632).to_numpy()
    hist_df = df.loc[hist_mask].copy().reset_index(drop=True)
    hist_y = hist_df["isFraud"].to_numpy(dtype=np.int8)

    predictor = PaySimV3FraudPredictor(artifact_dir=ARTIFACT_DIR)
    sample_row = hist_df.iloc[0]
    prior_dest = df[(df["step"] < int(sample_row["step"])) & (df["nameDest"] == sample_row["nameDest"])].to_dict("records")
    single_res = predictor.predict_one(
        sample_row[["step", "type", "amount", "nameOrig", "nameDest"]].to_dict(),
        dest_history=prior_dest,
    )

    X_hist = full_feats.loc[hist_mask].to_numpy(dtype=np.float32)
    hist_raw = f3_model.predict_proba(X_hist)[:, 1]
    hist_cal = apply_platt(hist_raw, platt_coef, platt_intercept)
    assert abs(single_res["fraud_probability"] - float(hist_cal[0])) < 1e-5
    hist_metrics = metrics_at_threshold(hist_y, hist_cal, selected_thr_cal)

    hist_hour = ((hist_df["step"].to_numpy(dtype=np.int32) - 1) % 24)
    hist_dest_cnt = full_feats.loc[hist_mask, "dest_prev_tx_count"].to_numpy()
    hist_segments = {}
    for seg_name, smask in [
        ("HistRef_all_632_743", np.ones(len(hist_df), dtype=bool)),
        ("HistRef_excl_Day30_632_720", (hist_df["step"] <= 720).to_numpy()),
        ("HistRef_Day30_721_743", (hist_df["step"] >= 721).to_numpy()),
        ("HistRef_day_hours_8_23", hist_hour >= 8),
        ("HistRef_night_hours_0_7", hist_hour <= 7),
        ("HistRef_unseen_dest", hist_dest_cnt == 0),
        ("HistRef_seen_dest", hist_dest_cnt > 0),
    ]:
        hist_segments[seg_name] = metrics_at_threshold(hist_y[smask], hist_cal[smask], selected_thr_cal)
        hist_segments[seg_name]["rows"] = int(smask.sum())
        hist_segments[seg_name]["fraud"] = int(hist_y[smask].sum())
        hist_segments[seg_name]["fraud_rate"] = float(hist_y[smask].mean())

    hist_cal_stats = {
        "uncalibrated": {
            "brier": float(brier_score_loss(hist_y, hist_raw)),
            "log_loss": float(log_loss(hist_y, np.clip(hist_raw, 1e-6, 1 - 1e-6))),
            "ece": compute_ece(hist_y, hist_raw),
            "mean_pred_prob": float(hist_raw.mean()),
        },
        "platt_calibrated": {
            "brier": float(brier_score_loss(hist_y, hist_cal)),
            "log_loss": float(log_loss(hist_y, np.clip(hist_cal, 1e-6, 1 - 1e-6))),
            "ece": compute_ece(hist_y, hist_cal),
            "mean_pred_prob": float(hist_cal.mean()),
        },
        "actual_fraud_rate": float(hist_y.mean()),
    }

    # Acceptance check on Fold 3 validation & Historical Reference
    def build_gate_check(m_dict: Dict[str, Any]) -> Dict[str, Any]:
        checks = {
            "ROC-AUC >= 0.85": {"value": m_dict["roc_auc"], "target": ">= 0.85", "passed": bool(m_dict["roc_auc"] >= 0.85)},
            "Average Precision >= 0.40": {"value": m_dict["average_precision"], "target": ">= 0.40", "passed": bool(m_dict["average_precision"] >= 0.40)},
            "Precision >= 0.60": {"value": m_dict["precision"], "target": ">= 0.60", "passed": bool(m_dict["precision"] >= 0.60)},
            "Recall >= 0.75": {"value": m_dict["recall"], "target": ">= 0.75", "passed": bool(m_dict["recall"] >= 0.75)},
            "FNR <= 0.15 (Recall >= 0.85)": {"value": m_dict["fnr"], "target": "<= 0.15 (Recall >= 0.85)", "passed": bool(m_dict["fnr"] <= 0.15)},
            "F1 >= 0.65": {"value": m_dict["f1"], "target": ">= 0.65", "passed": bool(m_dict["f1"] >= 0.65)},
        }
        return {"overall_passed": all(v["passed"] for v in checks.values()), "checks": checks}

    eval_metrics_artifact = {
        "validation_fold3_501_631": f3_overall,
        "historical_reference_632_743_not_untouched": hist_metrics,
        "calibration_validation_566_631": cal_comparison,
        "calibration_historical_reference_632_743": hist_cal_stats,
        "acceptance_gate_validation": build_gate_check(f3_overall),
        "acceptance_gate_historical_reference": build_gate_check(hist_metrics),
        "synthetic_research_only_label": "SYNTHETIC_DATA_RESEARCH_ONLY_NOT_PRODUCTION_READY",
    }
    with open(ARTIFACT_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_metrics_artifact, f, indent=2)

    with open(ARTIFACT_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_version": "paysim_xgboost_v3",
                "config_id": selected_cfg,
                "project": "Detexa Real-Time Fraud Detection Platform (Isolated PaySim v3 Drift-Resistant Research)",
                "dataset_name": "PaySim",
                "dataset_file": str(DATA_PATH.relative_to(ROOT)),
                "dataset_sha256": dataset_sha,
                "target_column": "isFraud",
                "development_folds_steps": "1..631",
                "final_model_train_steps": "1..500",
                "final_model_calibration_threshold_steps": "501..631",
                "historical_reference_steps_not_untouched": "632..743",
                "calibrator": "platt_sigmoid_on_logit_fit_on_fold3_validation",
                "selected_threshold_calibrated": selected_thr_cal,
                "acceptance_gate_passed": eval_metrics_artifact["acceptance_gate_validation"]["overall_passed"],
                "production_readiness": "SYNTHETIC_DATA_RESEARCH_ONLY_NO_INDEPENDENT_REAL_WORLD_VALIDATION",
            },
            f,
            indent=2,
        )

    # 10. Save master JSON metrics doc
    master_metrics = {
        "model_version": "paysim_xgboost_v3",
        "selected_config_id": selected_cfg,
        "selected_scale_pos_weight": selected_spw,
        "selected_feature_count": len(selected_cols),
        "selected_feature_columns": selected_cols,
        "dataset_sha256": dataset_sha,
        "causal_invariant_max_diff": max_diff,
        "candidate_feature_psi": psi_df.to_dict(orient="records"),
        "feature_and_weight_comparison": comp_df.to_dict(orient="records"),
        "temporal_validation_folds": temporal_df.to_dict(orient="records"),
        "calibration_comparison": cal_comparison,
        "platt_params": {"coef": platt_coef, "intercept": platt_intercept, "eps": 1e-6},
        "threshold_analysis": thr_df.to_dict(orient="records"),
        "selected_threshold_calibrated": selected_thr_cal,
        "selected_threshold_raw": selected_thr_raw,
        "fold3_segments": f3_segments,
        "historical_reference_632_743": {
            "note": "Previously examined historical reference period; NOT an untouched test set and NOT used for training, calibration, or threshold selection.",
            "overall": hist_metrics,
            "segments": hist_segments,
            "calibration": hist_cal_stats,
        },
        "acceptance_gate_validation": eval_metrics_artifact["acceptance_gate_validation"],
        "acceptance_gate_historical_reference": eval_metrics_artifact["acceptance_gate_historical_reference"],
        "explainability": importance_stability,
        "worked_shap_examples": worked_examples,
    }
    with open(DOCS_DIR / "paysim_v3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(master_metrics, f, indent=2)

    # 11. Generate v3 Visualizations in docs/paysim/figures/v3/
    print("\n10. Generating v3 figures in docs/paysim/figures/v3/...", flush=True)
    # Fig 1: Feature Configuration Comparison A-F across Folds 1-3 (PR-AUC & ROC-AUC)
    ab_df = temporal_df[temporal_df["experiment_type"] == "feature_ablation"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(data=ab_df, x="config_id", y="average_precision", hue="fold", ax=axes[0], palette="viridis")
    axes[0].set_title("PR-AUC Across Expanding Folds (Configs A–F, spw=100)")
    axes[0].set_ylabel("Average Precision (PR-AUC)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].axhline(0.40, color="red", linestyle="--", linewidth=1, label="Target >= 0.40")
    axes[0].legend(fontsize=8)

    sns.barplot(data=ab_df, x="config_id", y="f1", hue="fold", ax=axes[1], palette="magma")
    axes[1].set_title("Best-F1 Across Expanding Folds (Configs A–F, spw=100)")
    axes[1].set_ylabel("Best F1 Score")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].axhline(0.65, color="red", linestyle="--", linewidth=1, label="Target >= 0.65")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_feature_ablation_folds.png", dpi=160)
    plt.close(fig)

    # Fig 2: Class-Weight Sweep Stability (E vs F)
    cw_df = temporal_df[temporal_df["config_id"].isin(["E_no_hour_no_dest_recency", "F_stable_engineered"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.lineplot(data=cw_df, x="scale_pos_weight", y="average_precision", hue="config_id", style="fold", markers=True, ax=axes[0])
    axes[0].set_xscale("log")
    axes[0].set_title("Class-Weight Sweep: PR-AUC Stability (E vs F)")
    axes[0].set_ylabel("Average Precision (PR-AUC)")

    sns.lineplot(data=cw_df, x="scale_pos_weight", y="f1", hue="config_id", style="fold", markers=True, ax=axes[1])
    axes[1].set_xscale("log")
    axes[1].set_title("Class-Weight Sweep: F1 Stability (E vs F)")
    axes[1].set_ylabel("Best F1 Score")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_class_weight_sweep_stability.png", dpi=160)
    plt.close(fig)

    # Fig 3: Feature PSI Stability Audit (Unstable v2 features vs Selected v3 features)
    psi_plot_cols = [
        "dest_prev_24h_count", "dest_tx_velocity", "dest_burst_ratio",
        "hour", "hour_cos", "hour_sin",
        "amount_log", "type_CASH_OUT", "dest_prev_max_amount",
        "dest_prev_tx_count", "dest_prev_unique_orig_count", "dest_is_unseen",
    ]
    psi_sub = psi_df[psi_df["feature"].isin(psi_plot_cols)].sort_values("psi_501_631", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y_pos = np.arange(len(psi_sub))
    ax.barh(y_pos - 0.2, psi_sub["psi_301_400"], height=0.25, label="Fold 1 (301–400)")
    ax.barh(y_pos, psi_sub["psi_401_500"], height=0.25, label="Fold 2 (401–500)")
    ax.barh(y_pos + 0.2, psi_sub["psi_501_631"], height=0.25, label="Fold 3 (501–631)")
    ax.axvline(0.25, color="red", linestyle="--", linewidth=1.2, label="Severe Drift Threshold (PSI=0.25)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(psi_sub["feature"])
    ax.set_xlabel("Population Stability Index (PSI vs Steps 1–300)")
    ax.set_title("Covariate Drift Audit: Excluded Unstable Features vs Drift-Resistant v3 Features")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_feature_psi_drift_audit.png", dpi=160)
    plt.close(fig)

    # Fig 4: Time-Respecting Calibration Curve (566-631) & Threshold Tradeoff (501-631)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    prob_true_u, prob_pred_u = calibration_curve(y_eval, raw_eval, n_bins=10, strategy="uniform")
    prob_true_p, prob_pred_p = calibration_curve(y_eval, platt_eval, n_bins=10, strategy="uniform")
    axes[0].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    axes[0].plot(prob_pred_u, prob_true_u, "o-", label=f"Uncalibrated (ECE={cal_comparison['uncalibrated']['ece']:.4f})")
    axes[0].plot(prob_pred_p, prob_true_p, "s-", label=f"Platt Sigmoid (ECE={cal_comparison['platt_sigmoid']['ece']:.4f})")
    axes[0].set_title("Calibration Reliability (Chronological Val-Eval 566–631)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Fraction of Positives")
    axes[0].legend()

    axes[1].plot(r_ct, p_ct, label=f"Fold 3 PR Curve (AP={f3_overall['average_precision']:.4f})")
    axes[1].scatter([f3_overall["recall"]], [f3_overall["precision"]], color="darkorange", s=80, zorder=5,
                    label=f"Selected Best-F1 (P={f3_overall['precision']:.3f}, R={f3_overall['recall']:.3f})")
    axes[1].axhline(0.60, color="red", linestyle="--", linewidth=1, label="Target Precision >= 0.60")
    axes[1].axvline(0.75, color="purple", linestyle=":", linewidth=1.2, label="Recall 0.75")
    axes[1].axvline(0.85, color="darkred", linestyle="--", linewidth=1.2, label="Strict Recall >= 0.85 (FNR<=0.15)")
    axes[1].set_title("Fold 3 Validation Precision–Recall Trade-Off (501–631)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_calibration_and_pr_tradeoff.png", dpi=160)
    plt.close(fig)

    # Fig 5: Cross-Fold Mean |SHAP| Stability
    top_shap = shap_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    y_p = np.arange(len(top_shap))
    ax.barh(y_p - 0.25, top_shap["Fold_1_shap"], height=0.25, label="Fold 1 (301–400)")
    ax.barh(y_p, top_shap["Fold_2_shap"], height=0.25, label="Fold 2 (401–500)")
    ax.barh(y_p + 0.25, top_shap["Fold_3_shap"], height=0.25, label="Fold 3 (501–631)")
    ax.set_yticks(y_p)
    ax.set_yticklabels(top_shap["feature"])
    ax.set_xlabel("Mean |SHAP| (log-odds margin contribution)")
    ax.set_title(
        f"PaySim v3 ({selected_cfg}) Top-15 Feature Mean |SHAP| Across Folds\n"
        f"(Spearman rho: F1-F2={importance_stability['shap_spearman']['Fold_1_vs_Fold_2']['rho']:.3f}, "
        f"F2-F3={importance_stability['shap_spearman']['Fold_2_vs_Fold_3']['rho']:.3f})"
    )
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_shap_fold_stability.png", dpi=160)
    plt.close(fig)

    # Fig 6: Day vs Night Robustness Comparison (v2 vs v3 on Validation & HistRef)
    day_night_df = pd.DataFrame([
        {"Model": "v2 (Beh-41 w/ hour+recency)", "Segment": "Day Hours (8-23) Val", "Recall": 0.2405, "PR_AUC": 0.4364},
        {"Model": "v2 (Beh-41 w/ hour+recency)", "Segment": "Night Hours (0-7) Val", "Recall": 0.8659, "PR_AUC": 0.8288},
        {"Model": "v3 (Drift-Resistant)", "Segment": "Day Hours (8-23) Val", "Recall": f3_segments["Val_day_hours_8_23"]["recall"], "PR_AUC": f3_segments["Val_day_hours_8_23"]["average_precision"]},
        {"Model": "v3 (Drift-Resistant)", "Segment": "Night Hours (0-7) Val", "Recall": f3_segments["Val_night_hours_0_7"]["recall"], "PR_AUC": f3_segments["Val_night_hours_0_7"]["average_precision"]},
    ])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(data=day_night_df, x="Segment", y="Recall", hue="Model", ax=axes[0], palette="Set2")
    axes[0].set_title("Daytime vs Night-Time Recall Consistency (Validation)")
    axes[0].set_ylim(0, 1.0)
    sns.barplot(data=day_night_df, x="Segment", y="PR_AUC", hue="Model", ax=axes[1], palette="Set2")
    axes[1].set_title("Daytime vs Night-Time PR-AUC (Validation)")
    axes[1].set_ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_day_night_robustness_v2_vs_v3.png", dpi=160)
    plt.close(fig)

    print("\n11. Summary Output:", flush=True)
    print(f"  Selected v3 Config: {selected_cfg}, spw={selected_spw}, features={len(selected_cols)}", flush=True)
    print(f"  Fold 3 Validation (501-631): ROC={f3_overall['roc_auc']:.4f}, AP={f3_overall['average_precision']:.4f}, "
          f"P={f3_overall['precision']:.4f}, R={f3_overall['recall']:.4f}, F1={f3_overall['f1']:.4f}, FNR={f3_overall['fnr']:.4f}", flush=True)
    print(f"  Historical Ref (632-743, post-hoc): ROC={hist_metrics['roc_auc']:.4f}, AP={hist_metrics['average_precision']:.4f}, "
          f"P={hist_metrics['precision']:.4f}, R={hist_metrics['recall']:.4f}, F1={hist_metrics['f1']:.4f}, FNR={hist_metrics['fnr']:.4f}", flush=True)
    print(f"  Day vs Night Val Recall (v3): Day={f3_segments['Val_day_hours_8_23']['recall']:.4f}, Night={f3_segments['Val_night_hours_0_7']['recall']:.4f}", flush=True)
    print("DONE!", flush=True)


if __name__ == "__main__":
    main()
