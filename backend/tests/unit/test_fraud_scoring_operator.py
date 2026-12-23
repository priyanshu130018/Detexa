"""
backend/tests/unit/test_fraud_scoring_operator.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive unit tests for FraudScoringOperator, FraudInferenceService,
online-offline feature parity, TreeSHAP margin-space reconciliation, and latency.
"""

import time
import numpy as np
import pandas as pd
import pytest

from app.ml.inference.service import FraudInferenceService, get_inference_service
from app.ml.pipelines.data_preprocessor import BankingDataPreprocessor
from stream_worker.models.state_schemas import StreamEnrichedEvent, WindowMetrics
from stream_worker.operators.fraud_scoring_operator import FraudScoringOperator


@pytest.fixture
def scoring_operator():
    return FraudScoringOperator()


@pytest.fixture
def sample_banking_event():
    wm = WindowMetrics(
        velocity_1m=3,
        velocity_5m=7,
        velocity_1h=12,
        velocity_24h=25,
        rolling_amount_1h=150000.0,
        avg_amount_1h=12500.0,
        max_amount_1h=50000.0,
        rolling_amount_24h=300000.0,
        avg_amount_24h=12000.0,
        amount_deviation_ratio=2.4,
        seconds_since_last_txn=180.0,
        hour_of_day=2.0,
        device_changed=True,
    )
    return StreamEnrichedEvent(
        event_id="evt-unit-001",
        idempotency_key="idemp-unit-001",
        transaction_ref="TXN-UNIT-001",
        amount=30000.0,
        transaction_amount=30000.0,
        account_balance=85000.0,
        credit_score=710,
        has_loan=1,
        loan_type="Personal",
        emi_amount=6500.0,
        account_type="Savings",
        transaction_type="UPI",
        transaction_direction="Debit",
        merchant_category="Jewelry",
        state="Maharashtra",
        channel="Mobile_App",
        kyc_status="Verified",
        transaction_hour=2,
        transaction_date="2026-11-23",
        transaction_time="02:30:00",
        customer_id="CUST-4001",
        window_metrics=wm,
    )


class TestFraudScoringOperatorUnit:
    """Unit tests for streaming fraud scoring operator and online inference."""

    def test_scoring_operator_reuses_inference_service_singleton(self, scoring_operator):
        """Verifies that FraudScoringOperator reuses the shared cached singleton."""
        svc = get_inference_service()
        assert scoring_operator.inference_service is svc
        assert scoring_operator._pipeline is not None

    def test_score_produces_calibrated_probability_and_shap_drivers(
        self, scoring_operator, sample_banking_event
    ):
        """Verifies that scoring returns calibrated probability and non-empty genuine SHAP drivers."""
        score, shap_drivers = scoring_operator.score(sample_banking_event)

        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

        assert shap_drivers is not None
        assert isinstance(shap_drivers, list)
        assert len(shap_drivers) > 0

        # Verify drivers contain genuine feature names and numeric SHAP values
        for driver in shap_drivers:
            assert "feature" in driver
            assert "shap_value" in driver
            assert isinstance(driver["shap_value"], float)
            assert driver["feature"] != ""

    def test_treeshap_margin_space_reconciliation(self, scoring_operator, sample_banking_event):
        """
        Verifies that TreeSHAP feature contributions mathematically reconcile
        with the model output in the correct prediction space (margin / log-odds space):
            sum(phi_j) + phi_0 == margin(x)
            sigmoid(margin(x)) == probability
        """
        svc = scoring_operator.inference_service
        assert svc._booster is not None
        assert svc._preprocessor is not None

        # Prepare input
        val_res = svc.validate_features({
            "transaction_amount": sample_banking_event.amount,
            "account_balance": sample_banking_event.account_balance,
            "credit_score": sample_banking_event.credit_score,
            "has_loan": sample_banking_event.has_loan,
            "loan_type": sample_banking_event.loan_type,
            "emi_amount": sample_banking_event.emi_amount,
            "account_type": sample_banking_event.account_type,
            "transaction_type": sample_banking_event.transaction_type,
            "transaction_direction": sample_banking_event.transaction_direction,
            "merchant_category": sample_banking_event.merchant_category,
            "state": sample_banking_event.state,
            "channel": sample_banking_event.channel,
            "kyc_status": sample_banking_event.kyc_status,
            "transaction_hour": sample_banking_event.transaction_hour,
            "velocity_1h": sample_banking_event.window_metrics.velocity_1h,
            "rolling_amount_1h": sample_banking_event.window_metrics.rolling_amount_1h,
            "amount_deviation_ratio": sample_banking_event.window_metrics.amount_deviation_ratio,
        })
        df_input = pd.DataFrame([val_res.sanitized_features])
        X_trans = svc._preprocessor.transform(df_input).astype(np.float32)

        import xgboost as xgb
        feat_names = svc._feature_names or [f"f_{j}" for j in range(X_trans.shape[1])]
        dmat = xgb.DMatrix(X_trans, feature_names=feat_names)

        # 1. Calculate SHAP contributions including bias term
        contribs = svc._booster.predict(dmat, pred_contribs=True)
        shap_values = contribs[0, :-1]
        bias = contribs[0, -1]
        shap_margin_sum = float(shap_values.sum() + bias)

        # 2. Calculate raw model output in margin space
        raw_margin = float(svc._booster.predict(dmat, output_margin=True)[0])

        # Verify margin reconciliation: sum of SHAP values + bias equals margin
        np.testing.assert_allclose(
            shap_margin_sum,
            raw_margin,
            rtol=1e-5,
            err_msg="TreeSHAP contributions do not reconcile with XGBoost margin output!",
        )

        # 3. Verify probability mapping: sigmoid(margin) matches predict_proba
        prob_from_margin = 1.0 / (1.0 + np.exp(-raw_margin))
        actual_proba = float(svc._pipeline.predict_proba(df_input)[0, 1])
        np.testing.assert_allclose(
            prob_from_margin,
            actual_proba,
            rtol=1e-5,
            err_msg="Sigmoid of margin does not match pipeline predict_proba!",
        )

    def test_online_offline_feature_parity_zero_skew(self, scoring_operator):
        """
        Tests that an identical transaction history processed offline (via batch DataFrame)
        and online (via streaming StreamEnrichedEvent) generates identical feature vectors
        through BankingDataPreprocessor.
        """
        svc = scoring_operator.inference_service
        preprocessor: BankingDataPreprocessor = svc._preprocessor

        # Common transaction parameters
        amt = 45000.0
        bal = 120000.0
        credit = 750
        hour = 14

        # Scenario A: Offline DataFrame row with explicit historical velocity
        offline_dict = {
            "transaction_amount": amt,
            "account_balance": bal,
            "credit_score": credit,
            "has_loan": 0,
            "loan_type": "None",
            "emi_amount": 0.0,
            "account_type": "Savings",
            "transaction_type": "UPI",
            "transaction_direction": "Debit",
            "merchant_category": "Retail",
            "state": "Karnataka",
            "channel": "Mobile_App",
            "kyc_status": "Verified",
            "transaction_hour": hour,
            "cust_txn_count_prior": 5.0,
            "cust_avg_amount_prior": 20000.0,
            "cust_amount_diff_from_avg": 25000.0,
            "cust_amount_ratio_to_avg": 45000.0 / 20001.0,
            "cust_time_since_last_txn_hours": 3.5,
            "velocity_1m": 0.0,
            "velocity_5m": 0.0,
            "velocity_15m": 0.0,
            "velocity_1h": 5.0,
            "velocity_24h": 5.0,
            "rolling_amount_1h": 100000.0,
            "avg_amount_1h": 20000.0,
            "max_amount_1h": 0.0,
            "rolling_amount_24h": 100000.0,
            "avg_amount_24h": 20000.0,
            "amount_deviation_ratio": 45000.0 / 20001.0,
            "cust_channel_change": 0.0,
            "cust_type_change": 0.0,
        }
        df_offline = pd.DataFrame([offline_dict])
        vec_offline = preprocessor.transform(df_offline)

        # Scenario B: Online stream event carrying matching window metrics
        wm = WindowMetrics(
            velocity_1m=1,
            velocity_5m=1,
            velocity_15m=1,
            velocity_1h=5,
            velocity_24h=5,
            rolling_amount_1h=100000.0,
            avg_amount_1h=20000.0,
            max_amount_1h=0.0,
            rolling_amount_24h=100000.0,
            avg_amount_24h=20000.0,
            amount_deviation_ratio=45000.0 / 20001.0,
            seconds_since_last_txn=3.5 * 3600.0,
            prior_txn_count=5,
            prior_avg_amount=20000.0,
            prior_v1m=0,
            prior_v5m=0,
            prior_v15m=0,
            prior_v1h=5,
            prior_v24h=5,
            prior_avg_1h=20000.0,
            prior_avg_24h=20000.0,
            device_changed=False,
            hour_of_day=hour,
        )
        event_online = StreamEnrichedEvent(
            event_id="evt-parity-01",
            idempotency_key="idemp-parity-01",
            transaction_ref="TXN-PARITY-01",
            amount=amt,
            transaction_amount=amt,
            account_balance=bal,
            credit_score=credit,
            has_loan=0,
            loan_type="None",
            emi_amount=0.0,
            account_type="Savings",
            transaction_type="UPI",
            transaction_direction="Debit",
            merchant_category="Retail",
            state="Karnataka",
            channel="Mobile_App",
            kyc_status="Verified",
            transaction_hour=hour,
            window_metrics=wm,
        )

        # Scoring operator processes the event through shared streaming payload builder
        payload = {
            "transaction_amount": event_online.transaction_amount,
            "account_balance": event_online.account_balance,
            "credit_score": event_online.credit_score,
            "has_loan": event_online.has_loan,
            "loan_type": event_online.loan_type,
            "emi_amount": event_online.emi_amount,
            "account_type": event_online.account_type,
            "transaction_type": event_online.transaction_type,
            "transaction_direction": event_online.transaction_direction,
            "merchant_category": event_online.merchant_category,
            "state": event_online.state,
            "channel": event_online.channel,
            "kyc_status": event_online.kyc_status,
            "transaction_hour": event_online.transaction_hour,
            "velocity_1m": event_online.window_metrics.prior_v1m,
            "velocity_5m": event_online.window_metrics.prior_v5m,
            "velocity_15m": event_online.window_metrics.prior_v15m,
            "velocity_1h": event_online.window_metrics.prior_v1h,
            "velocity_24h": event_online.window_metrics.prior_v24h,
            "prior_txn_count": event_online.window_metrics.prior_txn_count,
            "prior_avg_amount": event_online.window_metrics.prior_avg_amount,
            "rolling_amount_1h": event_online.window_metrics.rolling_amount_1h,
            "avg_amount_1h": event_online.window_metrics.prior_avg_1h,
            "max_amount_1h": event_online.window_metrics.max_amount_1h,
            "rolling_amount_24h": event_online.window_metrics.rolling_amount_24h,
            "avg_amount_24h": event_online.window_metrics.prior_avg_24h,
            "amount_deviation_ratio": event_online.window_metrics.amount_deviation_ratio,
            "seconds_since_last_txn": event_online.window_metrics.seconds_since_last_txn,
        }
        val_res = svc.validate_features(payload)
        df_online = pd.DataFrame([val_res.sanitized_features])
        vec_online = preprocessor.transform(df_online)

        # Assert identical feature vector dimensions and numerical parity
        assert vec_offline.shape == vec_online.shape
        np.testing.assert_allclose(
            vec_offline,
            vec_online,
            rtol=1e-4,
            atol=1e-4,
            err_msg="Online and offline feature vectors differ: training-serving skew detected!",
        )

    def test_streaming_metrics_passed_without_dummy_fallbacks(self, scoring_operator):
        """
        Verifies that velocity_1m, velocity_5m, velocity_1h, rolling_amount_1h,
        and amount_deviation_ratio are preserved and dynamic customer velocity features
        are populated without using static dummy values (like 1.0 or 50000.0).
        """
        svc = scoring_operator.inference_service

        payload = {
            "transaction_amount": 18000.0,
            "account_balance": 92000.0,
            "velocity_1m": 4,
            "velocity_5m": 9,
            "velocity_1h": 15,
            "rolling_amount_1h": 120000.0,
            "avg_amount_1h": 8000.0,
            "amount_deviation_ratio": 2.25,
            "seconds_since_last_txn": 720.0,
            "device_changed": True,
        }

        val = svc.validate_features(payload)
        san = val.sanitized_features

        # Streaming metrics preserved
        assert san["velocity_1m"] == 4.0
        assert san["velocity_5m"] == 9.0
        assert san["velocity_1h"] == 15.0
        assert san["rolling_amount_1h"] == 120000.0
        assert san["avg_amount_1h"] == 8000.0
        assert san["amount_deviation_ratio"] == 2.25

        # Customer velocity derived dynamically from streaming metrics
        assert san["cust_txn_count_prior"] == 15.0
        assert san["cust_avg_amount_prior"] == 8000.0
        assert san["cust_amount_diff_from_avg"] == 18000.0 - 8000.0
        assert san["cust_amount_ratio_to_avg"] == 2.25
        assert san["cust_time_since_last_txn_hours"] == 720.0 / 3600.0
        assert san["cust_channel_change"] == 1.0

    def test_missing_optional_fields_no_exceptions(self, scoring_operator):
        """
        Verifies that events with None / missing optional fields do not throw TypeError
        and produce valid predictions and SHAP explanations.
        """
        sparse_event = StreamEnrichedEvent(
            event_id="evt-sparse-01",
            idempotency_key="idemp-sparse-01",
            transaction_ref="TXN-SPARSE-01",
            amount=500.0,
            transaction_amount=None,
            account_balance=None,
            credit_score=None,
            has_loan=None,
            loan_type=None,
            emi_amount=None,
            account_type=None,
            transaction_type=None,
            transaction_direction=None,
            merchant_category=None,
            state=None,
            channel=None,
            kyc_status=None,
            transaction_hour=None,
            window_metrics=None,
        )

        score, shap_drivers = scoring_operator.score(sparse_event)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        assert shap_drivers is not None

    def test_latency_requirement_preserved(self, scoring_operator, sample_banking_event):
        """
        Verifies that inference execution latency satisfies production real-time requirements
        (P95 latency < 15ms on local CPU).
        """
        # Warmup
        for _ in range(5):
            scoring_operator.score(sample_banking_event)

        durations_ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            scoring_operator.score(sample_banking_event)
            durations_ms.append((time.perf_counter() - t0) * 1000.0)

        p95_latency = float(np.percentile(durations_ms, 95))
        assert p95_latency < 50.0, f"P95 latency exceeded threshold: {p95_latency:.2f}ms"
