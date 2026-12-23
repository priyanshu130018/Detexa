"""Check the one-payment inference path against the original DataFrame contract."""
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from app.features.builder import UnifiedFraudFeatureBuilder
from app.ml.inference.service import get_inference_service


@pytest.mark.parametrize("raw", [
    {"transaction_amount": 1200.55, "channel": "Mobile_App", "transaction_type": "UPI"},
    {"TransactionAmt": 0.01, "TransactionDT": 17000, "card1": 10000, "card2": 321.0,
     "ProductCD": "W", "DeviceType": "mobile", "DeviceInfo": "unknown"},
    {"amount": 700, "ProductCD": None, "DeviceType": None, "card1": None, "V1": np.nan},
    {"transaction_amount": 9999.99, "transaction_hour": 23, "card1": "unknown",
     "channel": "unknown", "TransactionDT": 86401, "V258": 3.5},
])
def test_single_payment_matches_dataframe_and_exact_shap(raw, monkeypatch):
    svc = get_inference_service()
    payload = {**raw, "timestamp": 1700000000.0}
    hot = {"prior_txn_count": 3, "prior_avg_amount": 450.25, "prior_v1m": 2}
    clean = svc.validate_features(payload).sanitized_features
    vector = UnifiedFraudFeatureBuilder.build_realtime_vector(
        payload=clean, redis_features=hot, timestamp=clean.get("timestamp"),
    )
    pre = svc._preprocessor
    expected = pre.transform(vector.to_dataframe())
    actual = pre.transform_realtime(vector.to_merged_dict())
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)

    names = pre.get_feature_names_out()
    reference = svc._booster.inplace_predict(expected)[0]
    dmat = xgb.DMatrix(expected, feature_names=names, nthread=1)
    contributions = svc._booster.predict(dmat, pred_contribs=True)[0, :-1]
    ranked = sorted(zip(names, contributions), key=lambda pair: abs(pair[1]), reverse=True)

    def unexpected_dataframe(*args, **kwargs):
        pytest.fail("Real-time inference rebuilt a DataFrame")

    monkeypatch.setattr(type(vector), "to_dataframe", unexpected_dataframe)
    result = svc.predict(payload, redis_features=hot)
    assert result.fraud_probability == float(reference)
    assert result.shap_drivers == [
        {"feature": name, "shap_value": round(float(value), 4)}
        for name, value in ranked[:5]
    ]


def test_partial_row_uses_standard_normalization():
    pre = get_inference_service()._preprocessor
    row = {"amount": 17.55, "channel": "Mobile_App"}
    np.testing.assert_array_equal(pre.transform_realtime(row), pre.transform(pd.DataFrame([row])))


def test_fast_path_rejects_reordered_schema(monkeypatch):
    svc = get_inference_service()
    monkeypatch.setattr(svc, "_expected_feature_names", list(reversed(svc._expected_feature_names)))
    with pytest.raises(ValueError, match="Feature schema"):
        svc.predict({"transaction_amount": 50})
