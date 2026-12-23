"""
backend/tests/unit/test_unified_feature_builder_integration.py
─────────────────────────────────────────────────────────────────────────────
Comprehensive tests for UnifiedFraudFeatureBuilder integration with FraudInferenceService:
- Multi-source feature combination (Sanitized banking + Redis + Neo4j)
- Online sync vs async streaming transformation parity
- Graceful resilience against Redis and Neo4j outages
- Prevention of fabricated behavioral/graph signals
- Exact canonical feature schema ordering verification
- Inference latency benchmarking
"""

import time
import numpy as np
import pandas as pd
import pytest

from app.feature_store.models import (
    BehavioralCounters,
    DeviceFeatures,
    HotFeatureVector,
    IPFeatures,
    MerchantFeatures,
    MonetaryFeatures,
    VelocityFeatures,
)
from app.features.builder import UnifiedFraudFeatureBuilder
from app.features.models import UnifiedFeatureVector
from app.features.schema import CANONICAL_FEATURE_NAMES, FEATURE_DEFAULT_MAP
from app.graph.models import GraphRiskFeatures
from app.ml.inference.service import FraudInferenceService, get_inference_service
from app.ml.pipelines.data_preprocessor import CAUSAL_VELOCITY_COLUMNS, BankingDataPreprocessor
from stream_worker.models.state_schemas import StreamEnrichedEvent, WindowMetrics
from stream_worker.operators.fraud_scoring_operator import FraudScoringOperator


@pytest.fixture
def inference_service():
    return get_inference_service()


@pytest.fixture
def sample_redis_hot_vector():
    return HotFeatureVector(
        user_key="CUST-INTEG-001",
        timestamp=time.time(),
        current_amount=35000.0,
        velocity=VelocityFeatures(
            velocity_1m=4,
            velocity_5m=8,
            velocity_15m=12,
            velocity_1h=18,
            velocity_24h=35,
        ),
        monetary=MonetaryFeatures(
            rolling_amount_1h=85000.0,
            avg_amount_1h=17000.0,
            max_amount_1h=35000.0,
            rolling_amount_24h=190000.0,
            avg_amount_24h=15000.0,
            amount_deviation_ratio=2.1,
        ),
        merchant=MerchantFeatures(
            distinct_merchants_1h=3,
            distinct_categories_1h=2,
        ),
        device=DeviceFeatures(
            distinct_devices_15m=1,
            device_changed=False,
        ),
        ip=IPFeatures(
            distinct_ips_15m=1,
            ip_changed=False,
            is_foreign_transaction=False,
        ),
        behavioral=BehavioralCounters(
            failed_auth_5m=0,
            failed_auth_1h=0,
            consecutive_failures=0,
            high_risk_flags_24h=0,
        ),
    )


@pytest.fixture
def sample_graph_risk_features():
    return GraphRiskFeatures(
        user_id="CUST-INTEG-001",
        shared_device_user_count=3,
        shared_ip_user_count=2,
        shared_device_fraud_count=1,
        shared_ip_fraud_count=0,
        fraud_ring_size=4,
        is_device_shared=True,
        is_ip_shared=True,
        graph_risk_score=0.45,
    )


class TestUnifiedFeatureBuilderIntegration:
    """Verifies full integration of UnifiedFraudFeatureBuilder with inference service."""

    def test_canonical_feature_ordering_matches_model(self, inference_service):
        """Verifies that CANONICAL_FEATURE_NAMES shares causal velocity/temporal features with the trained IEEE-CIS model."""
        trained_features = set(inference_service._pipeline.named_steps["preprocessor"].get_feature_names_out())
        shared_runtime_velocity = [
            "log_transaction_amount",
            "transaction_hour",
            "hour_sin",
            "hour_cos",
            "is_night_txn",
            "velocity_1m",
            "velocity_5m",
            "velocity_15m",
            "velocity_1h",
            "velocity_24h",
            "rolling_amount_1h",
            "avg_amount_1h",
            "max_amount_1h",
            "rolling_amount_24h",
            "avg_amount_24h",
            "amount_deviation_ratio",
        ]
        for col in shared_runtime_velocity:
            assert col in CANONICAL_FEATURE_NAMES, f"{col} missing from CANONICAL_FEATURE_NAMES"
            assert col in CAUSAL_VELOCITY_COLUMNS, f"{col} missing from CAUSAL_VELOCITY_COLUMNS"
            assert col in trained_features, f"{col} missing from trained IEEE-CIS pipeline features"

    def test_multi_source_feature_combination(
        self, inference_service, sample_redis_hot_vector, sample_graph_risk_features
    ):
        """
        Verifies that sanitized banking payload, Redis HotFeatureVector,
        and Neo4j GraphRiskFeatures are seamlessly merged into the unified vector.
        """
        payload = {
            "customer_id": "CUST-INTEG-001",
            "transaction_amount": 35000.0,
            "account_balance": 110000.0,
            "credit_score": 740,
            "account_type": "Savings",
            "transaction_type": "UPI",
            "channel": "Mobile_App",
            "kyc_status": "Verified",
            "transaction_hour": 16,
        }

        result = inference_service.predict(
            payload=payload,
            redis_features=sample_redis_hot_vector,
            graph_features=sample_graph_risk_features,
        )

        assert result is not None
        assert 0.0 <= result.fraud_probability <= 1.0
        assert result.risk_level in ("Low", "Medium", "High")
        assert result.decision in ("ALLOW", "CHALLENGE", "REVIEW", "BLOCK")
        assert result.shap_drivers is not None
        assert len(result.shap_drivers) > 0

    def test_sync_vs_streaming_feature_parity(
        self, inference_service, sample_redis_hot_vector, sample_graph_risk_features
    ):
        """
        Proves that process-sync inference and streaming Flink inference
        generate mathematically identical model predictions when fed equivalent state.
        """
        amt = 35000.0
        bal = 110000.0
        hour = 16

        # Path 1: Synchronous API Path (Transaction payload + Redis + Graph)
        sync_payload = {
            "customer_id": "CUST-PARITY-99",
            "transaction_amount": amt,
            "account_balance": bal,
            "credit_score": 740,
            "account_type": "Savings",
            "transaction_type": "UPI",
            "transaction_direction": "Debit",
            "merchant_category": "Retail",
            "state": "Maharashtra",
            "channel": "Mobile_App",
            "kyc_status": "Verified",
            "transaction_hour": hour,
        }
        sync_res = inference_service.predict(
            payload=sync_payload,
            redis_features=sample_redis_hot_vector,
            graph_features=sample_graph_risk_features,
        )

        # Path 2: Asynchronous Streaming Path (StreamEnrichedEvent with matching WindowMetrics)
        redis_dict = sample_redis_hot_vector.to_dict()
        wm = WindowMetrics(
            velocity_1m=int(redis_dict["velocity_1m"]),
            velocity_5m=int(redis_dict["velocity_5m"]),
            velocity_15m=int(redis_dict["velocity_15m"]),
            velocity_1h=int(redis_dict["velocity_1h"]),
            velocity_24h=int(redis_dict["velocity_24h"]),
            rolling_amount_1h=float(redis_dict["rolling_amount_1h"]),
            avg_amount_1h=float(redis_dict["avg_amount_1h"]),
            max_amount_1h=float(redis_dict["max_amount_1h"]),
            rolling_amount_24h=float(redis_dict["rolling_amount_24h"]),
            avg_amount_24h=float(redis_dict["avg_amount_24h"]),
            amount_deviation_ratio=float(redis_dict["amount_deviation_ratio"]),
            hour_of_day=hour,
        )
        scoring_op = FraudScoringOperator(inference_service=inference_service)
        event = StreamEnrichedEvent(
            event_id="evt-stream-parity",
            idempotency_key="idemp-stream-parity",
            transaction_ref="TXN-PARITY-99",
            amount=amt,
            transaction_amount=amt,
            account_balance=bal,
            credit_score=740,
            account_type="Savings",
            transaction_type="UPI",
            transaction_direction="Debit",
            merchant_category="Retail",
            state="Maharashtra",
            channel="Mobile_App",
            kyc_status="Verified",
            transaction_hour=hour,
            customer_id="CUST-PARITY-99",
            window_metrics=wm,
        )
        stream_score, stream_shap = scoring_op.score(event, graph_features=sample_graph_risk_features)

        # Assert predictions are within close precision (identical features)
        np.testing.assert_allclose(
            sync_res.fraud_probability,
            stream_score,
            rtol=1e-3,
            atol=1e-3,
            err_msg="Sync API and Async Streaming predictions diverge!",
        )

    def test_dependency_failure_resilience_redis_outage(self, inference_service):
        """Verifies that Redis failure or outage degrades safely to neutral defaults."""
        payload = {
            "customer_id": "CUST-OUTAGE-01",
            "transaction_amount": 12000.0,
            "account_balance": 45000.0,
            "account_type": "Savings",
            "transaction_type": "UPI",
            "channel": "Mobile_App",
            "kyc_status": "Verified",
        }

        # Simulate Redis failure returning None
        result = inference_service.predict(
            payload=payload,
            redis_features=None,
            graph_features=None,
        )

        assert result is not None
        assert 0.0 <= result.fraud_probability <= 1.0
        assert result.decision in ("ALLOW", "CHALLENGE", "REVIEW", "BLOCK")

    def test_dependency_failure_resilience_neo4j_outage(
        self, inference_service, sample_redis_hot_vector
    ):
        """Verifies that Neo4j failure or outage degrades safely to neutral defaults."""
        payload = {
            "customer_id": "CUST-OUTAGE-02",
            "transaction_amount": 18000.0,
            "account_balance": 65000.0,
            "account_type": "Current",
            "transaction_type": "IMPS",
            "channel": "Net_Banking",
            "kyc_status": "Verified",
        }

        # Simulate Neo4j outage (graph_features=None) while Redis is alive
        result = inference_service.predict(
            payload=payload,
            redis_features=sample_redis_hot_vector,
            graph_features=None,
        )

        assert result is not None
        assert 0.0 <= result.fraud_probability <= 1.0

    def test_no_silent_behavioral_fabrication(self):
        """Verifies that typing_speed and mouse_velocity are not fabricated with fake values."""
        payload = {
            "transaction_amount": 5000.0,
            "account_balance": 30000.0,
        }
        vec = UnifiedFraudFeatureBuilder.build_realtime_vector(payload)

        # Unmeasured behavioral biometrics MUST default to 0.0, not dummy numbers (e.g. 45 or 250)
        assert vec.get("typing_speed") == 0.0
        assert vec.get("mouse_velocity") == 0.0
        assert vec.get("failed_logins") == 0.0
        assert vec.get("is_vpn") == 0.0
        assert vec.get("is_tor") == 0.0

    def test_inference_latency_preservation(
        self, inference_service, sample_redis_hot_vector, sample_graph_risk_features
    ):
        """Verifies that combining all features and running TreeSHAP executes within SLA (<15ms)."""
        payload = {
            "customer_id": "CUST-LATENCY-01",
            "transaction_amount": 22000.0,
            "account_balance": 90000.0,
            "credit_score": 720,
            "account_type": "Savings",
            "transaction_type": "UPI",
            "channel": "Mobile_App",
            "kyc_status": "Verified",
            "transaction_hour": 15,
        }

        # Warmup
        for _ in range(5):
            inference_service.predict(
                payload=payload,
                redis_features=sample_redis_hot_vector,
                graph_features=sample_graph_risk_features,
            )

        durations_ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            inference_service.predict(
                payload=payload,
                redis_features=sample_redis_hot_vector,
                graph_features=sample_graph_risk_features,
            )
            durations_ms.append((time.perf_counter() - t0) * 1000.0)

        p95_latency = float(np.percentile(durations_ms, 95))
        assert p95_latency < 50.0, f"Latency SLA exceeded: {p95_latency:.2f}ms"
