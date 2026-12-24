"""Automated unit and artifact tests for PaySim v3 temporal feature integrity and inference."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.scripts.paysim.paysim_v3_features import (
    ALL_V3_COMPUTED_COLUMNS,
    CONFIG_F_STABLE_ENGINEERED,
    DEST_RECENCY_FEATURES,
    EXCLUDED_LEAKAGE_COLUMNS,
    EXCLUDED_UNSTABLE_COLUMNS,
    HOUR_FEATURES,
    V3_FEATURE_CONFIGS,
    build_v3_features_batch,
    featurize_v3_single_transaction,
)
from backend.scripts.paysim.paysim_v3_inference import (
    PaySimV3FraudPredictor,
    predict_fraud_v3,
    predict_fraud_v3_safe,
)

V3_ARTIFACT_DIR = ROOT / "artifacts" / "paysim_v3"


def test_v3_configs_exclude_leakage_and_unstable_columns():
    forbidden_always = set(EXCLUDED_LEAKAGE_COLUMNS) | set(EXCLUDED_UNSTABLE_COLUMNS)
    for cfg_name, cols in V3_FEATURE_CONFIGS.items():
        assert len(cols) == len(set(cols)), f"Duplicate columns in {cfg_name}"
        assert forbidden_always.isdisjoint(cols), f"Forbidden cols in {cfg_name}: {forbidden_always & set(cols)}"
        assert not any(c.startswith("orig_") for c in cols), f"Origin history found in {cfg_name}"

    for drift_resistant_cfg in ("E_no_hour_no_dest_recency", "F_stable_engineered"):
        cols = set(V3_FEATURE_CONFIGS[drift_resistant_cfg])
        assert set(HOUR_FEATURES).isdisjoint(cols)
        assert set(DEST_RECENCY_FEATURES).isdisjoint(cols)


def test_synthetic_miniature_known_historical_state():
    """Verify exact hand-calculated feature values on a miniature synthetic history."""
    df = pd.DataFrame([
        {"step": 1, "type": "TRANSFER", "amount": 100.0, "nameOrig": "C_ORIG_1", "nameDest": "C_DEST_1"},
        {"step": 3, "type": "CASH_OUT", "amount": 300.0, "nameOrig": "C_ORIG_2", "nameDest": "C_DEST_1"},
        {"step": 3, "type": "CASH_IN", "amount": 900.0, "nameOrig": "C_ORIG_3", "nameDest": "C_DEST_1"},
        {"step": 5, "type": "CASH_OUT", "amount": 500.0, "nameOrig": "C_ORIG_1", "nameDest": "C_DEST_1"},
        {"step": 6, "type": "PAYMENT", "amount": 50.0, "nameOrig": "C_ORIG_4", "nameDest": "M_MERCH_1"},
    ])
    feats = build_v3_features_batch(df)

    r0 = feats.iloc[0]
    assert r0["dest_prev_tx_count"] == 0.0
    assert r0["dest_is_unseen"] == 1.0
    assert r0["dest_prev_unique_orig_count"] == 0.0
    assert np.isnan(r0["amount_diff_dest_avg"])
    assert np.isnan(r0["amount_ratio_dest_avg"])

    for idx in (1, 2):
        r = feats.iloc[idx]
        assert r["dest_prev_tx_count"] == 1.0
        assert r["dest_prev_total_amount"] == pytest.approx(100.0)
        assert r["dest_prev_avg_amount"] == pytest.approx(100.0)
        assert r["dest_prev_max_amount"] == pytest.approx(100.0)
        assert r["dest_prev_unique_orig_count"] == 1.0
        assert r["dest_prev_transfer_share"] == pytest.approx(1.0)
        assert r["dest_prev_cashout_share"] == pytest.approx(0.0)
        assert r["dest_is_unseen"] == 0.0

    r3 = feats.iloc[3]
    assert r3["dest_prev_tx_count"] == 3.0
    assert r3["dest_prev_total_amount"] == pytest.approx(1300.0)
    assert r3["dest_prev_avg_amount"] == pytest.approx(1300.0 / 3.0, rel=1e-5)
    assert r3["dest_prev_max_amount"] == pytest.approx(900.0)
    assert r3["dest_prev_unique_orig_count"] == 3.0
    assert r3["dest_prev_transfer_share"] == pytest.approx(1.0 / 3.0, rel=1e-5)
    assert r3["dest_prev_cashout_share"] == pytest.approx(1.0 / 3.0, rel=1e-5)
    assert r3["dest_prev_cashin_share"] == pytest.approx(1.0 / 3.0, rel=1e-5)
    assert r3["dest_orig_concentration"] == pytest.approx(1.0)
    assert r3["amount_ratio_dest_max"] == pytest.approx(500.0 / 901.0, rel=1e-5)

    r4 = feats.iloc[4]
    assert r4["dest_is_merchant"] == 1.0
    assert r4["is_risky_type"] == 0.0
    assert r4["dest_is_unseen"] == 1.0


def test_no_future_or_target_leakage_v3():
    base_df = pd.DataFrame([
        {"step": 10, "type": "TRANSFER", "amount": 5000.0, "nameOrig": "C_A", "nameDest": "C_D"},
        {"step": 12, "type": "CASH_OUT", "amount": 2500.0, "nameOrig": "C_B", "nameDest": "C_D"},
    ])
    extended_df = pd.DataFrame([
        {"step": 10, "type": "TRANSFER", "amount": 5000.0, "nameOrig": "C_A", "nameDest": "C_D", "isFraud": 1, "oldbalanceOrg": 99999.0},
        {"step": 12, "type": "CASH_OUT", "amount": 2500.0, "nameOrig": "C_B", "nameDest": "C_D", "isFraud": 0, "oldbalanceOrg": 0.0},
        {"step": 12, "type": "CASH_OUT", "amount": 77777.0, "nameOrig": "C_E", "nameDest": "C_D", "isFraud": 1, "oldbalanceOrg": 77777.0},
        {"step": 15, "type": "TRANSFER", "amount": 900000.0, "nameOrig": "C_F", "nameDest": "C_D", "isFraud": 1, "oldbalanceOrg": 900000.0},
    ])
    f_base = build_v3_features_batch(base_df)
    f_ext = build_v3_features_batch(extended_df).iloc[:2]
    pd.testing.assert_frame_equal(f_base, f_ext)


def test_batch_vs_single_parity_v3():
    df = pd.DataFrame([
        {"step": 1, "type": "CASH_IN", "amount": 1000.0, "nameOrig": "C_1", "nameDest": "C_D1"},
        {"step": 10, "type": "TRANSFER", "amount": 50000.0, "nameOrig": "C_2", "nameDest": "C_D1"},
        {"step": 10, "type": "CASH_OUT", "amount": 20000.0, "nameOrig": "C_3", "nameDest": "C_D1"},
        {"step": 25, "type": "CASH_OUT", "amount": 30000.0, "nameOrig": "C_1", "nameDest": "C_D1"},
        {"step": 40, "type": "PAYMENT", "amount": 120.0, "nameOrig": "C_4", "nameDest": "M_1"},
    ])
    batch_df = build_v3_features_batch(df)

    for idx, row in df.iterrows():
        single_feats = featurize_v3_single_transaction(
            row.to_dict(),
            dest_history=df[df["nameDest"] == row["nameDest"]].to_dict("records"),
        )
        for col in ALL_V3_COMPUTED_COLUMNS:
            b_val = float(batch_df.loc[idx, col])
            s_val = float(single_feats[col])
            if np.isnan(b_val):
                assert np.isnan(s_val), f"Row {idx} col {col}: expected NaN, got {s_val}"
            else:
                assert abs(b_val - s_val) < 1e-5, f"Row {idx} col {col}: batch={b_val} vs single={s_val}"


def test_v3_artifact_schema_and_files_exist():
    expected_files = [
        "paysim_xgboost_v3.json",
        "feature_schema.json",
        "preprocessing_metadata.json",
        "feature_engineering_config.json",
        "platt_calibrator.pkl",
        "calibrator_params.json",
        "decision_threshold.json",
        "training_config.json",
        "evaluation_metrics.json",
        "model_metadata.json",
    ]
    for fname in expected_files:
        assert (V3_ARTIFACT_DIR / fname).exists(), f"Missing v3 artifact: {fname}"

    with open(V3_ARTIFACT_DIR / "feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    cols = schema["feature_columns"]
    assert cols == CONFIG_F_STABLE_ENGINEERED
    assert len(cols) == 27
    forbidden = (
        set(EXCLUDED_LEAKAGE_COLUMNS)
        | set(EXCLUDED_UNSTABLE_COLUMNS)
        | set(HOUR_FEATURES)
        | set(DEST_RECENCY_FEATURES)
    )
    assert forbidden.isdisjoint(cols)


def test_v3_inference_rejects_leakage_and_matches_batch():
    for bad_key, bad_val in [
        ("oldbalanceOrg", 1000.0),
        ("newbalanceOrig", 0.0),
        ("oldbalanceDest", 0.0),
        ("newbalanceDest", 1000.0),
        ("isFlaggedFraud", 0),
        ("isFraud", 1),
    ]:
        payload = {"step": 550, "type": "TRANSFER", "amount": 1000.0, bad_key: bad_val}
        with pytest.raises(ValueError):
            predict_fraud_v3(payload, artifact_dir=V3_ARTIFACT_DIR)
        safe = predict_fraud_v3_safe(payload, artifact_dir=V3_ARTIFACT_DIR)
        assert safe["status"] == "invalid_input"
        assert safe["risk_decision"] == "REJECT_INVALID"

    predictor = PaySimV3FraudPredictor(artifact_dir=V3_ARTIFACT_DIR)
    df = pd.DataFrame([
        {"step": 100, "type": "PAYMENT", "amount": 1200.0, "nameOrig": "C_1", "nameDest": "M_1"},
        {"step": 120, "type": "TRANSFER", "amount": 80000.0, "nameOrig": "C_2", "nameDest": "C_3"},
        {"step": 200, "type": "CASH_OUT", "amount": 1250000.0, "nameOrig": "C_3", "nameDest": "C_3"},
        {"step": 250, "type": "TRANSFER", "amount": 1500000.0, "nameOrig": "C_5", "nameDest": "C_NEW"},
    ])
    batch_out = predictor.predict_batch(df)

    for idx, row in df.iterrows():
        s = int(row["step"])
        prior_dest = df[(df["step"] < s) & (df["nameDest"] == row["nameDest"])].to_dict("records")
        single_out = predictor.predict_one(row.to_dict(), dest_history=prior_dest)
        assert abs(single_out["raw_score"] - float(batch_out.loc[idx, "raw_score"])) < 1e-6
        assert abs(single_out["fraud_probability"] - float(batch_out.loc[idx, "fraud_probability"])) < 1e-6
        assert single_out["risk_decision"] == str(batch_out.loc[idx, "risk_decision"])

    raw = np.array([0.001, 0.01, 0.05, 0.25, 0.80])
    cal = predictor._calibrate(raw)
    assert np.all(np.diff(cal) > 0)
    assert np.all((cal > 0.0) & (cal < 1.0))
