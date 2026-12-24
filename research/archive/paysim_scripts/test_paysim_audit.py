"""Automated audit tests for PaySim v2 feature leakage and inference consistency."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.scripts.paysim.paysim_features import (
    BEHAVIOURAL_41_FEATURE_COLUMNS,
    EXCLUDED_LEAKAGE_COLUMNS,
    build_behavioural_features_batch,
    featurize_single_transaction,
)
from backend.scripts.paysim.paysim_inference import (
    PaySimFraudPredictor,
    predict_fraud,
    predict_fraud_safe,
)

SNAP_DIR = ROOT / "backend" / "artifacts" / "paysim_v2_frozen_snapshot"


def test_no_leakage_columns_in_schema():
    with open(SNAP_DIR / "feature_schema.json", "r", encoding="utf-8") as f:
        schema = json.load(f)
    cols = schema["feature_columns"]
    assert cols == BEHAVIOURAL_41_FEATURE_COLUMNS
    assert len(cols) == 41
    forbidden = set(EXCLUDED_LEAKAGE_COLUMNS) | {"step", "day", "prev_step_tx_count", "prev_24h_mean_tx_per_step"}
    assert forbidden.isdisjoint(cols), f"Forbidden columns found in schema: {forbidden & set(cols)}"


def test_no_future_or_target_leakage_in_batch_features():
    base_df = pd.DataFrame([
        {"step": 10, "type": "TRANSFER", "amount": 5000.0, "nameOrig": "C_A", "nameDest": "C_D"},
        {"step": 12, "type": "CASH_OUT", "amount": 2500.0, "nameOrig": "C_B", "nameDest": "C_D"},
    ])
    # Appending future transactions AND adversarial target/balance columns must not alter step 10 or 12
    extended_df = pd.DataFrame([
        {"step": 10, "type": "TRANSFER", "amount": 5000.0, "nameOrig": "C_A", "nameDest": "C_D", "isFraud": 1, "oldbalanceOrg": 99999.0},
        {"step": 12, "type": "CASH_OUT", "amount": 2500.0, "nameOrig": "C_B", "nameDest": "C_D", "isFraud": 0, "oldbalanceOrg": 0.0},
        {"step": 13, "type": "TRANSFER", "amount": 900000.0, "nameOrig": "C_A", "nameDest": "C_D", "isFraud": 1, "oldbalanceOrg": 900000.0},
        {"step": 20, "type": "CASH_OUT", "amount": 100000.0, "nameOrig": "C_D", "nameDest": "C_A", "isFraud": 1, "oldbalanceOrg": 100000.0},
    ])
    f_base = build_behavioural_features_batch(base_df)[BEHAVIOURAL_41_FEATURE_COLUMNS]
    f_ext = build_behavioural_features_batch(extended_df).iloc[:2][BEHAVIOURAL_41_FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(f_base, f_ext)


def test_same_step_isolation():
    # Two transactions for the same origin and destination within step 5 must NOT see each other
    df_single = pd.DataFrame([
        {"step": 1, "type": "TRANSFER", "amount": 1000.0, "nameOrig": "C_X", "nameDest": "C_Y"},
        {"step": 5, "type": "CASH_OUT", "amount": 500.0, "nameOrig": "C_X", "nameDest": "C_Y"},
    ])
    df_same_step = pd.DataFrame([
        {"step": 1, "type": "TRANSFER", "amount": 1000.0, "nameOrig": "C_X", "nameDest": "C_Y"},
        {"step": 5, "type": "CASH_OUT", "amount": 500.0, "nameOrig": "C_X", "nameDest": "C_Y"},
        {"step": 5, "type": "TRANSFER", "amount": 99999.0, "nameOrig": "C_X", "nameDest": "C_Y"},
        {"step": 5, "type": "CASH_OUT", "amount": 88888.0, "nameOrig": "C_Z", "nameDest": "C_Y"},
    ])
    f1 = build_behavioural_features_batch(df_single).iloc[1][BEHAVIOURAL_41_FEATURE_COLUMNS]
    f2 = build_behavioural_features_batch(df_same_step).iloc[1][BEHAVIOURAL_41_FEATURE_COLUMNS]
    pd.testing.assert_series_equal(f1, f2)


def test_cold_start_account_behaviour():
    feats = featurize_single_transaction(
        transaction={"step": 650, "type": "TRANSFER", "amount": 250000.0, "nameOrig": "C_NEW_1", "nameDest": "C_NEW_2"},
        origin_history=[],
        dest_history=[],
    )
    assert feats["orig_prev_tx_count"] == 0.0
    assert feats["orig_prev_total_amount"] == 0.0
    assert feats["orig_tx_velocity"] == 0.0
    assert feats["dest_prev_tx_count"] == 0.0
    assert feats["dest_prev_total_amount"] == 0.0
    assert feats["dest_burst_ratio"] == 0.0
    assert np.isnan(feats["orig_hours_since_last_tx"])
    assert np.isnan(feats["dest_hours_since_last_tx"])
    assert np.isnan(feats["amount_diff_orig_avg"])
    assert np.isnan(feats["amount_ratio_orig_avg"])
    assert np.isnan(feats["amount_diff_dest_avg"])
    assert np.isnan(feats["amount_ratio_dest_avg"])


def test_inference_rejects_post_authorization_and_target_fields():
    for bad_key, bad_val in [
        ("oldbalanceOrg", 1000.0),
        ("newbalanceOrig", 0.0),
        ("oldbalanceDest", 0.0),
        ("newbalanceDest", 1000.0),
        ("isFlaggedFraud", 0),
        ("isFraud", 1),
    ]:
        payload = {"step": 650, "type": "TRANSFER", "amount": 1000.0, bad_key: bad_val}
        with pytest.raises(ValueError):
            predict_fraud(payload, artifact_dir=SNAP_DIR)
        safe = predict_fraud_safe(payload, artifact_dir=SNAP_DIR)
        assert safe["status"] == "invalid_input"
        assert safe["risk_decision"] == "REJECT_INVALID"


def test_batch_vs_single_inference_and_calibration_consistency():
    predictor = PaySimFraudPredictor(artifact_dir=SNAP_DIR)
    df = pd.DataFrame([
        {"step": 100, "type": "PAYMENT", "amount": 1200.0, "nameOrig": "C_1", "nameDest": "M_1"},
        {"step": 120, "type": "TRANSFER", "amount": 80000.0, "nameOrig": "C_2", "nameDest": "C_3"},
        {"step": 200, "type": "CASH_OUT", "amount": 80000.0, "nameOrig": "C_3", "nameDest": "C_4"},
        {"step": 250, "type": "TRANSFER", "amount": 500000.0, "nameOrig": "C_5", "nameDest": "C_3"},
        {"step": 250, "type": "CASH_OUT", "amount": 150000.0, "nameOrig": "C_1", "nameDest": "C_4"},
    ])
    batch_out = predictor.predict_batch(df)

    for idx, row in df.iterrows():
        s = int(row["step"])
        prior = df[df["step"] < s]
        o_hist = prior[prior["nameOrig"] == row["nameOrig"]].to_dict("records")
        d_hist = prior[prior["nameDest"] == row["nameDest"]].to_dict("records")
        o_in = prior[prior["nameDest"] == row["nameOrig"]].to_dict("records")
        d_out = prior[prior["nameOrig"] == row["nameDest"]].to_dict("records")

        single_out = predictor.predict_one(
            row.to_dict(),
            origin_history=o_hist,
            dest_history=d_hist,
            origin_incoming_history=o_in,
            dest_outgoing_history=d_out,
        )
        assert abs(single_out["raw_score"] - float(batch_out.loc[idx, "raw_score"])) < 1e-6
        assert abs(single_out["fraud_probability"] - float(batch_out.loc[idx, "fraud_probability"])) < 1e-6
        assert single_out["risk_decision"] == str(batch_out.loc[idx, "risk_decision"])

    # Verify calibration params match saved Platt calibration formula cleanly
    with open(SNAP_DIR / "calibrator_params.json", "r", encoding="utf-8") as f:
        cal_p = json.load(f)
    raw = np.array([0.05, 0.25, 0.50, 0.76866, 0.95])
    cal_vec = predictor._calibrate(raw)
    assert np.all(np.diff(cal_vec) > 0), "Platt calibration must be strictly monotonic"
    assert np.all((cal_vec > 0.0) & (cal_vec < 1.0))
    # Direct formula verification
    eps = float(cal_p["eps"])
    logits = np.log(np.clip(raw, eps, 1 - eps) / (1 - np.clip(raw, eps, 1 - eps)))
    expected = 1.0 / (1.0 + np.exp(-(cal_p["coef"] * logits + cal_p["intercept"])))
    assert np.allclose(cal_vec, expected, atol=1e-12)
