"""Automated tests for Detexa Phase 6 IEEE-CIS model pipeline, artifacts, and leakage guards."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.independent_data.ieee_cis_feature_pipeline import (
    EXCLUDED_RAW_COLUMNS,
    IeeeCisPreprocessor,
    ProbabilityCalibrator,
    enrich_with_causal_and_anchor_features,
    get_experiment_feature_lists,
)

MODELS_DIR = ROOT / "artifacts" / "ieee_cis_v1" / "models"
DOCS_DIR = ROOT / "docs" / "independent_data"
FIGURES_DIR = DOCS_DIR / "figures" / "model_v1"


def _make_sample_df(n: int = 24, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "TransactionID": np.arange(100, 100 + n),
            "TransactionDT": np.arange(1000, 1000 + n * 100, 100, dtype=np.int64),
            "TransactionAmt": np.round(rng.uniform(5.0, 400.0, size=n), 2),
            "ProductCD": rng.choice(["W", "C", "H"], size=n),
            "card1": rng.choice([1001, 1002, 1003], size=n),
            "card2": rng.choice([111.0, 222.0, np.nan], size=n),
            "addr1": rng.choice([200.0, 300.0, np.nan], size=n),
            "addr2": rng.choice([87.0, 60.0, np.nan], size=n),
            "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n),
            "R_emaildomain": rng.choice(["gmail.com", None], size=n),
            "DeviceType": rng.choice(["desktop", "mobile", None], size=n),
            "DeviceInfo": rng.choice(["Windows", "iOS", None], size=n),
            "D1": rng.choice([0.0, 5.0, np.nan], size=n),
            "D9": rng.choice([0.25, 0.75, np.nan], size=n),
            "isFraud": rng.choice([0, 0, 1], size=n),
        }
    )


def test_feature_lists_exclude_target_and_identifiers():
    df = _make_sample_df(12)
    derived = enrich_with_causal_and_anchor_features(df, train_max_dt=1500.0)
    for c in derived.columns:
        if c not in df.columns:
            df[c] = derived[c]
    exp_lists = get_experiment_feature_lists(
        raw_tx_cols=[c for c in df.columns if c not in ("DeviceType", "DeviceInfo")],
        raw_id_cols=["TransactionID", "DeviceType", "DeviceInfo"],
        available_derived_cols=list(df.columns),
    )
    for exp_name, cols in exp_lists.items():
        for forbidden in EXCLUDED_RAW_COLUMNS:
            assert forbidden not in cols, f"Forbidden column {forbidden} leaked into {exp_name}!"


def test_causal_enrichment_has_no_future_leakage():
    df = _make_sample_df(20)
    prefix = enrich_with_causal_and_anchor_features(df.iloc[:12], train_max_dt=1800.0)
    with_future = enrich_with_causal_and_anchor_features(df, train_max_dt=1800.0).iloc[:12]
    pd.testing.assert_frame_equal(prefix, with_future)


def test_preprocessor_train_only_fit_ordering_missing_and_unseen():
    df = _make_sample_df(20)
    train_idx = np.arange(0, 12)
    test_idx = np.arange(12, 20)

    # Inject unseen category and NaN in test partition
    df_test = df.iloc[test_idx].copy().reset_index(drop=True)
    df_test.loc[0, "ProductCD"] = "Z_UNSEEN"
    df_test.loc[1, "DeviceType"] = np.nan
    df_test.loc[2, "P_emaildomain"] = "unseen_domain.org"

    feats = ["TransactionAmt", "ProductCD", "DeviceType", "P_emaildomain", "card1_freq", "D1"]
    prep = IeeeCisPreprocessor(feats).fit(df, train_idx)

    # Verify Train-only fit is invariant to permuting Test rows before transform
    X_a = prep.transform(df_test)
    # Shuffle column order in df_test and ensure identical output matrix
    df_test_shuffled_cols = df_test[list(reversed(df_test.columns))].copy()
    X_b = prep.transform(df_test_shuffled_cols)
    np.testing.assert_array_equal(X_a, X_b)

    prod_j = prep.fitted_features.index("ProductCD")
    dev_j = prep.fitted_features.index("DeviceType")
    pemail_freq_j = prep.fitted_features.index("card1_freq")
    assert X_a[0, prod_j] == -1.0  # Unseen category -> -1.0
    assert np.isnan(X_a[1, dev_j])  # Missing value -> NaN preserved
    assert X_a.dtype == np.float32
    assert pemail_freq_j >= 0


def test_probability_calibrator_bounds_and_monotonicity():
    rng = np.random.default_rng(7)
    raw = np.linspace(0.01, 0.99, 200)
    y = (raw + rng.normal(0, 0.12, size=200) > 0.5).astype(int)

    for method in ("none", "platt", "isotonic"):
        cal = ProbabilityCalibrator(method=method).fit(raw, y)
        out = cal.transform(raw)
        assert np.all((out > 0.0) & (out < 1.0))
        assert np.all(np.diff(out) >= -1e-9)


def test_saved_model_serialization_schema_and_reproducible_inference():
    with open(MODELS_DIR / "feature_schema.json", "r", encoding="utf-8") as f:
        schema_doc = json.load(f)
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        model_meta = json.load(f)
    with open(MODELS_DIR / "calibrator_config.json", "r", encoding="utf-8") as f:
        cal_cfg = json.load(f)
    with open(MODELS_DIR / "threshold_config.json", "r", encoding="utf-8") as f:
        thr_cfg = json.load(f)

    assert model_meta["live_backend_modified"] is False
    assert model_meta["canonical_schema_modified"] is False
    assert model_meta["paysim_artifacts_modified"] is False
    assert model_meta["production_ready_for_indian_banking"] is False
    assert schema_doc["canonical_schema_modified"] is False
    assert schema_doc["paysim_weights_reused"] is False
    for forbidden in EXCLUDED_RAW_COLUMNS:
        assert forbidden not in schema_doc["ordered_features"]

    prep: IeeeCisPreprocessor = joblib.load(MODELS_DIR / "preprocessor_v1.joblib")
    cal: ProbabilityCalibrator = joblib.load(MODELS_DIR / "calibrator_v1.joblib")
    mdl_joblib: xgb.XGBClassifier = joblib.load(MODELS_DIR / "ieee_cis_model_v1.joblib")

    # The JSON export is a native booster without sklearn class metadata.
    mdl_json = xgb.Booster()
    mdl_json.load_model(str(MODELS_DIR / "ieee_cis_xgb_v1.json"))

    assert prep.fitted_features == schema_doc["ordered_features"]
    assert cal.method == cal_cfg["selected_calibrator"]
    assert 0.0 < thr_cfg["frozen_threshold"] < 1.0

    # Construct synthetic DataFrame containing every required column (mix of values & NaNs)
    row_data = {}
    for feat in prep.fitted_features:
        if feat.endswith("_freq"):
            continue
        if feat in prep.categorical_maps:
            known = next(iter(prep.categorical_maps[feat].keys()))
            row_data[feat] = [known, "__UNSEEN__", np.nan]
        else:
            med = prep.train_medians.get(feat, 0.0)
            row_data[feat] = [med, med * 1.5 + 1.0, np.nan]
    sample_df = pd.DataFrame(row_data)

    X_1 = prep.transform(sample_df)
    X_2 = prep.transform(sample_df[list(reversed(sample_df.columns))])
    np.testing.assert_array_equal(X_1, X_2)

    p_joblib_1 = cal.transform(mdl_joblib.predict_proba(X_1)[:, 1])
    p_joblib_2 = cal.transform(mdl_joblib.predict_proba(X_2)[:, 1])
    # Match predict_proba's early-stopping range in the native API.
    assert mdl_json.best_iteration == mdl_joblib.best_iteration
    p_json = cal.transform(mdl_json.predict(
        xgb.DMatrix(X_1), iteration_range=(0, mdl_json.best_iteration + 1)
    ))

    np.testing.assert_allclose(p_joblib_1, p_joblib_2, rtol=0, atol=0)
    np.testing.assert_allclose(p_joblib_1, p_json, rtol=1e-6, atol=1e-6)
    assert np.all((p_joblib_1 > 0.0) & (p_joblib_1 < 1.0))


def test_entity_disjoint_metrics_partition_consistency_and_deliverables():
    entity_df = pd.read_csv(DOCS_DIR / "ieee_cis_entity_metrics.csv").set_index("subset")
    overall = entity_df.loc["test_overall"]
    seen = entity_df.loc["test_entity_seen_in_train"]
    unseen_tr = entity_df.loc["test_entity_unseen_in_train"]
    unseen_tv = entity_df.loc["test_entity_unseen_in_train_or_val"]

    assert int(seen["rows"] + unseen_tr["rows"]) == int(overall["rows"]) == 88581
    assert int(seen["fraud_count"] + unseen_tr["fraud_count"]) == int(overall["fraud_count"]) == 3083
    assert int(unseen_tv["rows"]) <= int(unseen_tr["rows"])
    assert int(unseen_tr["excluded_rows"]) == int(seen["rows"])

    temporal_df = pd.read_csv(DOCS_DIR / "ieee_cis_temporal_metrics.csv")
    assert int(temporal_df["rows"].sum()) == 88581
    assert int(temporal_df["fraud_count"].sum()) == 3083
    assert (temporal_df["dt_min"].iloc[1:].to_numpy() > temporal_df["dt_max"].iloc[:-1].to_numpy()).all()

    expected_files = [
        MODELS_DIR / "ieee_cis_xgb_v1.json",
        MODELS_DIR / "ieee_cis_model_v1.joblib",
        MODELS_DIR / "preprocessor_v1.joblib",
        MODELS_DIR / "calibrator_v1.joblib",
        MODELS_DIR / "feature_schema.json",
        MODELS_DIR / "preprocessing_metadata.json",
        MODELS_DIR / "feature_engineering_config.json",
        MODELS_DIR / "calibrator_config.json",
        MODELS_DIR / "threshold_config.json",
        MODELS_DIR / "training_config.json",
        MODELS_DIR / "evaluation_metrics.json",
        MODELS_DIR / "model_metadata.json",
        MODELS_DIR / "shap_and_psi_summary.csv",
        DOCS_DIR / "ieee_cis_model_comparison.csv",
        DOCS_DIR / "ieee_cis_feature_comparison.csv",
        DOCS_DIR / "ieee_cis_threshold_analysis.csv",
        DOCS_DIR / "ieee_cis_temporal_metrics.csv",
        DOCS_DIR / "ieee_cis_entity_metrics.csv",
        DOCS_DIR / "ieee_cis_model_training_report.md",
        DOCS_DIR / "ieee_cis_feature_experiments.md",
        DOCS_DIR / "ieee_cis_entity_generalization.md",
        DOCS_DIR / "ieee_cis_temporal_drift_report.md",
        DOCS_DIR / "ieee_cis_threshold_calibration.md",
        DOCS_DIR / "ieee_cis_detexa_compatibility.md",
        FIGURES_DIR / "experiment_comparison_auc_pr.png",
        FIGURES_DIR / "model_and_weighting_comparison.png",
        FIGURES_DIR / "calibration_curves.png",
        FIGURES_DIR / "roc_and_pr_curves_test.png",
        FIGURES_DIR / "threshold_tradeoff_curve.png",
        FIGURES_DIR / "segment_and_temporal_performance.png",
        FIGURES_DIR / "shap_top30_importance.png",
        FIGURES_DIR / "feature_drift_psi_top25.png",
    ]
    for p in expected_files:
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty Phase 6 deliverable: {p}"
