"""
backend/tests/unit/test_ml_models.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for Machine Learning models and inference wrappers.
"""

import pytest
from app.ml.models.banking_fraud_model import BankingFraudModel
from app.ml.models.behavior_model import BehaviorAnomalyModel


@pytest.mark.unit
class TestMLModelsUnit:
    def test_banking_fraud_model_singleton_and_loading(self):
        model1 = BankingFraudModel.get_instance()
        model2 = BankingFraudModel.get_instance()
        assert model1 is model2
        assert model1.MODEL_VERSION == "3.0.0-ieee-cis"

    def test_banking_fraud_model_prediction_range(self):
        model = BankingFraudModel.get_instance()
        payload = {
            "customer_id": "CUST_1001",
            "account_type": "Savings",
            "transaction_type": "UPI",
            "transaction_amount": 1500.0,
            "transaction_direction": "Debit",
            "account_balance": 25000.0,
            "merchant_category": "Electronics",
            "state": "Maharashtra",
            "credit_score": 720,
            "has_loan": False,
            "loan_type": "None",
            "emi_amount": 0.0,
            "transaction_status": "Completed",
            "channel": "Mobile Banking",
            "kyc_status": "Verified",
            "transaction_hour": 14,
            "transaction_date": "2026-10-07",
            "transaction_time": "14:30:00",
        }
        score, shap_drivers = model.predict(payload)
        assert 0.0 <= score <= 1.0
        assert isinstance(score, float)
        if shap_drivers is not None:
            assert isinstance(shap_drivers, list)

    def test_banking_fraud_batch_prediction(self):
        model = BankingFraudModel.get_instance()
        payloads = [
            {
                "customer_id": "CUST_1001",
                "account_type": "Savings",
                "transaction_type": "UPI",
                "transaction_amount": 250.0,
                "account_balance": 15000.0,
                "merchant_category": "Grocery",
                "state": "Karnataka",
                "credit_score": 780,
                "channel": "Mobile Banking",
                "kyc_status": "Verified",
                "transaction_hour": 10,
            },
            {
                "customer_id": "CUST_9999",
                "account_type": "Current",
                "transaction_type": "IMPS",
                "transaction_amount": 450000.0,
                "account_balance": 1000.0,
                "merchant_category": "Jewellery",
                "state": "Maharashtra",
                "credit_score": 500,
                "channel": "Net Banking",
                "kyc_status": "Pending",
                "transaction_hour": 3,
            },
        ]
        results = model.predict_batch(payloads)
        assert len(results) == 2
        for score, shap in results:
            assert 0.0 <= score <= 1.0

    def test_behavior_anomaly_model_prediction(self):
        model = BehaviorAnomalyModel.get_instance()
        payload = {
            "session_id": "sess-unit-01",
            "login_hour": 2,
            "typing_speed": 1.2,
            "mouse_velocity": 500.0,
            "is_vpn": True,
            "is_tor": True,
            "failed_logins": 5,
        }
        score, latency, factors = model.predict(payload)
        assert 0.0 <= score <= 1.0
        assert latency >= 0.0
        assert isinstance(factors, list)
        assert "TOR Exit Node Connection" in factors
        assert "VPN / Proxy IP Detected" in factors
        assert "Multiple Failed Login Attempts (5)" in factors

    def test_behavior_anomaly_obvious_anomalies_score_higher_than_normal(self):
        BehaviorAnomalyModel._instance = None
        model = BehaviorAnomalyModel.get_instance()
        assert model._loaded and model._pipeline is not None
        assert hasattr(model._pipeline, "score_lo")
        assert hasattr(model._pipeline, "score_hi")
        assert model._pipeline.score_hi > model._pipeline.score_lo

        normal_payload = {
            "session_id": "sess-normal",
            "login_hour": 14,
            "typing_speed": 4.2,
            "mouse_velocity": 220.0,
            "failed_logins": 0,
            "is_vpn": 0,
            "is_tor": 0,
            "device_change": 0,
        }
        anomalous_payload = {
            "session_id": "sess-anomaly",
            "login_hour": 2,
            "typing_speed": 25.0,
            "mouse_velocity": 2500.0,
            "failed_logins": 5,
            "is_vpn": 1,
            "is_tor": 1,
            "device_change": 1,
        }

        normal_score, _, _ = model.predict(normal_payload)
        anomaly_score, _, _ = model.predict(anomalous_payload)
        assert 0.0 <= normal_score <= 1.0
        assert 0.0 <= anomaly_score <= 1.0
        assert anomaly_score > normal_score, (
            f"Expected anomalous score ({anomaly_score:.4f}) > normal score ({normal_score:.4f})"
        )
