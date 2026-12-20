"""
backend/tests/unit/test_streaming_feature_enrichment.py
─────────────────────────────────────────────────────────────────────────────
Unit tests for StreamEnrichedEvent, FeatureEnrichmentOperator, and KafkaSinkOperator.
Verifies Indian banking schema alignment, zero PCA legacy, and window metrics preservation.
"""

from datetime import datetime, timezone
import time
import pytest
from unittest.mock import MagicMock, patch

from stream_worker.models.state_schemas import (
    StreamEnrichedEvent,
    TransactionRecord,
    UserStreamState,
    WindowMetrics,
)
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from stream_worker.operators.kafka_sink import KafkaSinkOperator
from app.streaming.event_schemas import (
    AggregatedFeatures,
    EventHeader,
    EventType,
    FraudAlertEvent,
    ScoredTransactionEvent,
    TransactionPayload,
)


@pytest.mark.unit
class TestStreamEnrichedEventSchema:
    def test_enriched_event_initialization_with_banking_fields(self):
        event = StreamEnrichedEvent(
            event_id="evt-001",
            idempotency_key="idemp-001",
            transaction_ref="TXN-IN-1001",
            amount=2500.50,
            currency="INR",
            merchant="Swiggy Bangalore",
            category="Food & Dining",
            country="IN",
            user_id="usr-123",
            customer_id="CUST008899",
            device_fingerprint="fp-chrome-99",
            ip_address="103.21.244.1",
            user_agent="Mozilla/5.0",
            transaction_amount=2500.50,
            account_type="Savings",
            transaction_type="UPI",
            transaction_direction="Debit",
            account_balance=85000.75,
            merchant_category="Food & Dining",
            state="Karnataka",
            credit_score=780,
            has_loan=1,
            loan_type="Home",
            emi_amount=15200.0,
            transaction_status="Success",
            channel="Mobile_App",
            kyc_status="Verified",
            transaction_hour=14,
            transaction_date="2026-11-23",
            transaction_time="14:30",
        )

        assert event.customer_id == "CUST008899"
        assert event.transaction_ref == "TXN-IN-1001"
        assert event.amount == 2500.50
        assert event.currency == "INR"
        assert event.country == "IN"
        assert event.account_balance == 85000.75
        assert event.credit_score == 780
        assert event.has_loan == 1
        assert event.channel == "Mobile_App"
        assert event.pca_features == {}

    def test_enriched_event_serialization_and_deserialization(self):
        wm = WindowMetrics(
            velocity_1m=3,
            velocity_5m=7,
            velocity_1h=15,
            rolling_amount_1h=12500.0,
            avg_amount_1h=833.33,
            amount_deviation_ratio=3.0,
            is_unusual_hour=True,
            hour_of_day=3.5,
        )

        original = StreamEnrichedEvent(
            event_id="evt-ser-01",
            idempotency_key="idemp-ser-01",
            transaction_ref="TXN-SER-01",
            amount=5000.0,
            customer_id="CUST001",
            account_type="Current",
            transaction_type="NEFT",
            account_balance=150000.0,
            window_metrics=wm,
        )

        d = original.to_dict()
        assert isinstance(d, dict)
        assert d["customer_id"] == "CUST001"
        assert d["window_metrics"]["velocity_1m"] == 3
        assert d["window_metrics"]["rolling_amount_1h"] == 12500.0
        assert "pca_features" in d

        restored = StreamEnrichedEvent.from_dict(d)
        assert restored.event_id == original.event_id
        assert restored.customer_id == original.customer_id
        assert restored.account_balance == 150000.0
        assert isinstance(restored.window_metrics, WindowMetrics)
        assert restored.window_metrics.velocity_1m == 3
        assert restored.window_metrics.hour_of_day == 3.5

    def test_missing_optional_fields_are_none(self):
        event = StreamEnrichedEvent(
            event_id="evt-sparse",
            idempotency_key="idemp-sparse",
            transaction_ref="TXN-SPARSE-01",
            amount=100.0,
        )

        assert event.customer_id is None
        assert event.account_balance is None
        assert event.credit_score is None
        assert event.has_loan is None
        assert event.loan_type is None
        assert event.emi_amount is None
        assert event.transaction_status is None
        assert event.channel is None
        assert event.kyc_status is None
        assert event.transaction_date is None
        assert event.transaction_time is None
        assert event.pca_features == {}


@pytest.mark.unit
class TestFeatureEnrichmentOperator:
    def setup_method(self):
        self.operator = FeatureEnrichmentOperator(max_history_per_key=100)

    def test_enrichment_with_full_indian_banking_payload(self):
        raw_event = {
            "header": {
                "event_id": "evt-kafka-101",
                "idempotency_key": "idemp-kafka-101",
                "partition_key": "CUST004455",
            },
            "payload": {
                "transaction_ref": "TXN-IN-2026",
                "customer_id": "CUST004455",
                "user_id": "usr-uuid-44",
                "transaction_amount": 18500.0,
                "amount": 18500.0,
                "currency": "INR",
                "merchant": "Amazon India",
                "category": "E-Commerce",
                "merchant_category": "Electronics",
                "country": "IN",
                "device_fingerprint": "dev-fp-777",
                "ip_address": "49.207.180.12",
                "user_agent": "DetexaMobile/2.0",
                "account_type": "Salary",
                "transaction_type": "IMPS",
                "transaction_direction": "Debit",
                "account_balance": 92000.50,
                "state": "Maharashtra",
                "credit_score": 745,
                "has_loan": 1,
                "loan_type": "Personal",
                "emi_amount": 4500.0,
                "transaction_status": "Success",
                "channel": "Net_Banking",
                "kyc_status": "Verified",
                "transaction_hour": 16,
                "transaction_date": "2026-11-23",
                "transaction_time": "16:45",
            },
        }

        enriched = self.operator.process_event(raw_event)

        assert enriched.transaction_ref == "TXN-IN-2026"
        assert enriched.customer_id == "CUST004455"
        assert enriched.user_id == "usr-uuid-44"
        assert enriched.amount == 18500.0
        assert enriched.transaction_amount == 18500.0
        assert enriched.currency == "INR"
        assert enriched.country == "IN"
        assert enriched.merchant == "Amazon India"
        assert enriched.category == "E-Commerce"
        assert enriched.merchant_category == "Electronics"
        assert enriched.account_type == "Salary"
        assert enriched.transaction_type == "IMPS"
        assert enriched.transaction_direction == "Debit"
        assert enriched.account_balance == 92000.50
        assert enriched.state == "Maharashtra"
        assert enriched.credit_score == 745
        assert enriched.has_loan == 1
        assert enriched.loan_type == "Personal"
        assert enriched.emi_amount == 4500.0
        assert enriched.transaction_status == "Success"
        assert enriched.channel == "Net_Banking"
        assert enriched.kyc_status == "Verified"
        assert enriched.transaction_hour == 16
        assert enriched.transaction_date == "2026-11-23"
        assert enriched.transaction_time == "16:45"
        assert enriched.user_agent == "DetexaMobile/2.0"
        assert enriched.pca_features == {}
        assert isinstance(enriched.window_metrics, WindowMetrics)
        assert enriched.window_metrics.velocity_1m >= 1

    def test_enrichment_does_not_fabricate_missing_production_values(self):
        minimal_raw_event = {
            "payload": {
                "transaction_ref": "TXN-MINIMAL-01",
                "amount": 250.0,
                "merchant": "Chai Point",
            }
        }

        enriched = self.operator.process_event(minimal_raw_event)

        assert enriched.transaction_ref == "TXN-MINIMAL-01"
        assert enriched.amount == 250.0
        assert enriched.customer_id is None
        assert enriched.account_balance is None
        assert enriched.credit_score is None
        assert enriched.has_loan is None
        assert enriched.loan_type is None
        assert enriched.emi_amount is None
        assert enriched.transaction_status is None
        assert enriched.channel is None
        assert enriched.kyc_status is None
        assert enriched.state is None
        assert enriched.transaction_hour is None
        assert enriched.transaction_date is None
        assert enriched.transaction_time is None
        assert enriched.pca_features == {}

    def test_enrichment_flat_dict_support(self):
        flat_payload = {
            "transaction_ref": "TXN-FLAT-01",
            "customer_id": "CUST_FLAT_99",
            "amount": 1200.0,
            "account_type": "Savings",
            "transaction_type": "UPI",
            "account_balance": 34000.0,
            "credit_score": 710,
        }

        enriched = self.operator.process_event(flat_payload)
        assert enriched.transaction_ref == "TXN-FLAT-01"
        assert enriched.customer_id == "CUST_FLAT_99"
        assert enriched.amount == 1200.0
        assert enriched.account_type == "Savings"
        assert enriched.account_balance == 34000.0
        assert enriched.credit_score == 710

    def test_customer_id_partition_key_fallback(self):
        event_without_user_id = {
            "payload": {
                "transaction_ref": "TXN-FALLBACK-01",
                "customer_id": "CUST_KEYED_123",
                "amount": 100.0,
            }
        }

        self.operator.process_event(event_without_user_id)
        assert "CUST_KEYED_123" in self.operator._state_store
        assert self.operator._state_store["CUST_KEYED_123"].total_txns_seen == 1

    def test_failed_status_triggers_failure_tracking(self):
        failed_event = {
            "payload": {
                "transaction_ref": "TXN-FAIL-01",
                "customer_id": "CUST_FAIL_TEST",
                "amount": 5000.0,
                "transaction_status": "Failed",
            }
        }

        enriched = self.operator.process_event(failed_event)
        state = self.operator._state_store["CUST_FAIL_TEST"]
        assert len(state.failed_attempts) == 1

    def test_sliding_window_velocity_and_monetary_evolution(self):
        customer = "CUST_BURST_TEST"

        # Event 1: First transaction seen (prior history is empty)
        e1 = self.operator.process_event({
            "payload": {
                "transaction_ref": "TXN-BURST-1",
                "customer_id": customer,
                "amount": 1000.0,
            }
        })
        assert e1.window_metrics.velocity_1m == 1
        assert e1.window_metrics.rolling_amount_1h == 0.0

        # Event 2: Evaluated with history = [Event 1]
        e2 = self.operator.process_event({
            "payload": {
                "transaction_ref": "TXN-BURST-2",
                "customer_id": customer,
                "amount": 2000.0,
            }
        })
        assert e2.window_metrics.velocity_1m == 1
        assert e2.window_metrics.rolling_amount_1h == 1000.0
        assert e2.window_metrics.avg_amount_1h == 1000.0

        # Event 3: Evaluated with history = [Event 1, Event 2]
        e3 = self.operator.process_event({
            "payload": {
                "transaction_ref": "TXN-BURST-3",
                "customer_id": customer,
                "amount": 3000.0,
            }
        })
        assert e3.window_metrics.velocity_1m == 2
        assert e3.window_metrics.rolling_amount_1h == 3000.0
        assert e3.window_metrics.avg_amount_1h == 1500.0


@pytest.mark.unit
class TestKafkaSinkSerialization:
    @patch("app.streaming.kafka_producer.KafkaEventProducer.get_instance")
    def test_kafka_sink_preserves_banking_fields_and_no_pca(self, mock_get_producer):
        mock_producer = MagicMock()
        mock_get_producer.return_value = mock_producer

        sink = KafkaSinkOperator()

        event = StreamEnrichedEvent(
            event_id="evt-sink-001",
            idempotency_key="idemp-sink-001",
            transaction_ref="TXN-SINK-99",
            customer_id="CUST009911",
            user_id="usr-sink-1",
            amount=7500.0,
            currency="INR",
            merchant="Flipkart Online",
            category="Retail",
            merchant_category="Electronics",
            country="IN",
            device_fingerprint="fp-device-9",
            ip_address="115.110.220.5",
            user_agent="DetexaApp/1.5",
            account_type="Savings",
            transaction_type="UPI",
            transaction_direction="Debit",
            account_balance=65000.0,
            state="Maharashtra",
            credit_score=760,
            has_loan=0,
            loan_type="None",
            emi_amount=0.0,
            transaction_status="Success",
            channel="Mobile_App",
            kyc_status="Verified",
            transaction_hour=11,
            transaction_date="2026-11-23",
            transaction_time="11:15",
            window_metrics=WindowMetrics(velocity_1m=2, velocity_5m=4, rolling_amount_1h=15000.0),
        )

        sink.emit_scored_and_alerts(
            event=event,
            fraud_score=0.88,
            risk_level="High",
            decision="BLOCK",
            reason_codes=["RULE_BURST_VELOCITY", "ML_HIGH_RISK"],
            shap_drivers=[{"feature": "velocity_1m", "shap_value": 0.35}],
            latency_ms=12.5,
        )

        # Verify scored event published
        assert mock_producer.send_scored_event.called
        scored_call_args = mock_producer.send_scored_event.call_args[0]
        scored_event: ScoredTransactionEvent = scored_call_args[0]

        assert isinstance(scored_event, ScoredTransactionEvent)
        payload = scored_event.payload
        assert payload.customer_id == "CUST009911"
        assert payload.transaction_ref == "TXN-SINK-99"
        assert payload.amount == 7500.0
        assert payload.account_type == "Savings"
        assert payload.transaction_type == "UPI"
        assert payload.account_balance == 65000.0
        assert payload.credit_score == 760
        assert payload.state == "Maharashtra"
        assert payload.channel == "Mobile_App"
        assert payload.kyc_status == "Verified"

        # Verify window features preserved in AggregatedFeatures
        assert scored_event.streaming_features.velocity_1m == 2
        assert scored_event.streaming_features.velocity_5m == 4
        assert scored_event.streaming_features.rolling_amount_1h == 15000.0

        # Verify Alert published with Indian Rupee formatting
        assert mock_producer.send_alert_event.called
        alert_call_args = mock_producer.send_alert_event.call_args[0]
        alert_event: FraudAlertEvent = alert_call_args[0]
        assert alert_event.customer_id == "CUST009911"
        assert "₹" in alert_event.description
        assert "7,500.00" in alert_event.description

    @patch("app.streaming.kafka_producer.KafkaEventProducer.get_instance")
    def test_kafka_sink_handles_sparse_payload_without_crashing(self, mock_get_producer):
        mock_producer = MagicMock()
        mock_get_producer.return_value = mock_producer

        sink = KafkaSinkOperator()

        sparse_event = StreamEnrichedEvent(
            event_id="evt-sparse-sink",
            idempotency_key="idemp-sparse-sink",
            transaction_ref="TXN-SPARSE-SINK",
            amount=50.0,
        )

        sink.emit_scored_and_alerts(
            event=sparse_event,
            fraud_score=0.10,
            risk_level="Low",
            decision="ALLOW",
            reason_codes=["ML_LOW_RISK_NORMAL"],
            shap_drivers=None,
            latency_ms=5.0,
        )

        assert mock_producer.send_scored_event.called
        scored_event = mock_producer.send_scored_event.call_args[0][0]
        assert scored_event.payload.customer_id is None
        assert scored_event.payload.account_balance is None
        assert scored_event.payload.credit_score is None
        # Should not publish alert for ALLOW
        assert not mock_producer.send_alert_event.called
