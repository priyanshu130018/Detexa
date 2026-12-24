"""
backend/tests/integration/test_end_to_end_platform_integration.py
─────────────────────────────────────────────────────────────────────────────
Verification suite for Detexa end-to-end platform integration:
1. TransactionOut/TransactionDetailOut prediction + SHAP eager-loading via list_filtered
2. IEEE-CIS Predict API payload & synthetic Indian display fields + single USD_TO_INR_RATE constant
3. System metrics & FraudDetectionService reading evaluation_results.json dynamically
4. KafkaEventConsumer output -> Redis pub/sub -> RealtimeBroadcaster -> /api/v1/ws/events
"""

import json
from pathlib import Path
import time
import uuid

import fakeredis
from fastapi.testclient import TestClient
import pytest

from app.core.model_metrics import load_evaluation_results
from app.core.realtime_broadcaster import (
    REDIS_REALTIME_CHANNEL,
    get_realtime_broadcaster,
)
from app.db.models import DecisionType, Device, FraudPrediction, IPAddress, RiskLevel, Transaction
from app.features.shared_features import (
    USD_TO_INR_RATE,
    convert_usd_to_inr,
    enrich_indian_display_fields,
)
from app.graph import EntityLinkGraphService, EntityLinkRepository
from app.services.fraud_service import FraudDetectionService
from app.streaming.event_schemas import TransactionIngestionEvent, TransactionPayload
from app.streaming.kafka_consumer import KafkaEventConsumer


REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.api
def test_transaction_list_and_detail_expose_eager_loaded_prediction_and_shap(
    client: TestClient,
    auth_headers: dict,
    db_session,
    test_user,
):
    txn_id = uuid.uuid4()
    txn = Transaction(
        id=txn_id,
        transaction_ref=f"TXN-SHAP-{uuid.uuid4().hex[:6]}",
        user_id=test_user.id,
        customer_id="CUST-SHAP-01",
        amount=convert_usd_to_inr(120.0),
        currency="INR",
        merchant="Reliance Digital",
        category="Electronics",
        country="IN",
        transaction_type="UPI",
        state="Karnataka",
        fraud_score=0.81,
        risk_level=RiskLevel.HIGH,
        is_fraud=True,
    )
    pred = FraudPrediction(
        id=uuid.uuid4(),
        transaction_id=txn_id,
        endpoint="/api/v1/predict/transaction",
        fraud_score=0.81,
        risk_level=RiskLevel.HIGH,
        is_fraud=True,
        decision=DecisionType.BLOCK,
        shap_values=[
            {"feature": "TransactionAmt", "shap_value": 0.42},
            {"feature": "velocity_1h", "shap_value": 0.31},
        ],
        latency_ms=1.84,
        model_version="3.0.0-ieee-cis",
    )
    db_session.add(txn)
    db_session.add(pred)
    db_session.commit()

    list_resp = client.get("/api/v1/transactions", headers=auth_headers)
    assert list_resp.status_code == 200
    items = list_resp.json()["items"]
    matched = next(i for i in items if i["id"] == str(txn_id))

    assert matched["prediction"] is not None
    assert matched["prediction"]["fraud_score"] == pytest.approx(0.81)
    assert matched["prediction"]["decision"] == "BLOCK"
    assert matched["prediction"]["model_version"] == "3.0.0-ieee-cis"
    assert matched["prediction"]["latency_ms"] == pytest.approx(1.84)
    assert len(matched["prediction"]["shap_values"]) == 2
    assert matched["payment_mode"] == "UPI"
    assert matched["city"] == "Bengaluru"
    assert matched["vpa"].endswith(("@okicici", "@ybl", "@oksbi", "@okhdfcbank", "@paytm"))

    detail_resp = client.get(f"/api/v1/transactions/{txn_id}", headers=auth_headers)
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["prediction"]["shap_values"][0]["feature"] == "TransactionAmt"


@pytest.mark.api
def test_ieee_cis_predict_payload_and_evaluation_metrics_loaded_from_artifact(
    client: TestClient,
    auth_headers: dict,
    db_session,
):
    eval_artifact = load_evaluation_results()
    assert eval_artifact, "evaluation_results.json must exist and load"

    resp_eval = client.get("/api/v1/system/evaluation", headers=auth_headers)
    assert resp_eval.status_code == 200
    assert resp_eval.json()["roc_auc"] == pytest.approx(eval_artifact["roc_auc"])
    assert resp_eval.json()["pr_auc"] == pytest.approx(eval_artifact["pr_auc"])

    resp_models = client.get("/api/v1/system/models", headers=auth_headers)
    assert resp_models.status_code == 200
    models = resp_models.json()
    assert len(models) >= 1
    assert models[0]["metrics"]["roc_auc"] == pytest.approx(eval_artifact["roc_auc"])
    assert models[0]["metrics"]["pr_auc"] == pytest.approx(eval_artifact["pr_auc"])

    svc = FraudDetectionService(db_session)
    meta = svc._get_or_create_model_metadata("3.0.0-ieee-cis")
    assert meta.metrics["roc_auc"] == pytest.approx(eval_artifact["roc_auc"])
    assert meta.metrics["roc_auc"] != pytest.approx(0.54)

    ieee_ui_payload = {
        "amount": 18500.0,
        "transaction_amount": 18500.0,
        "currency": "INR",
        "ProductCD": "C",
        "payment_mode": "Credit_Card",
        "card1": 4421,
        "card4": "visa",
        "card6": "credit",
        "P_emaildomain": "gmail.com",
        "R_emaildomain": "gmail.com",
        "DeviceType": "mobile",
        "DeviceInfo": "Android 14",
        "velocity_1h": 2,
        "velocity_24h": 5,
        "transaction_hour": 14,
        "merchant": "Flipkart India",
        "category": "electronics",
    }
    pred_resp = client.post("/api/v1/predict/transaction", json=ieee_ui_payload, headers=auth_headers)
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert 0.0 <= pred_data["fraud_score"] <= 1.0
    assert pred_data["payment_mode"] == "Credit_Card"
    assert pred_data["city"]
    assert pred_data["vpa"]


@pytest.mark.unit
def test_usd_to_inr_conversion_and_synthetic_indian_enrichment_plus_readme():
    raw_ieee = {
        "TransactionID": 999123,
        "TransactionAmt": 100.0,
        "ProductCD": "H",
        "card1": 7788,
    }
    enriched = enrich_indian_display_fields(raw_ieee)
    assert enriched["TransactionAmt"] == pytest.approx(100.0)
    assert enriched["amount"] == pytest.approx(round(100.0 * USD_TO_INR_RATE, 2))
    assert enriched["transaction_amount"] == pytest.approx(enriched["amount"])
    assert enriched["currency"] == "INR"
    assert enriched["payment_mode"] == "IMPS"
    assert enriched["city"]
    assert "@" in enriched["vpa"]

    # Stream TransactionPayload applies the same ingest enrichment
    payload = TransactionPayload(**raw_ieee)
    assert payload.amount == pytest.approx(round(100.0 * USD_TO_INR_RATE, 2))
    assert payload.payment_mode == "IMPS"
    assert payload.city
    assert payload.vpa

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8").lower()
    assert "synthetic" in readme_text
    assert "usd_to_inr_rate" in readme_text


@pytest.mark.api
def test_kafka_consumer_redis_pubsub_to_realtime_ws_events(client: TestClient):
    server = fakeredis.FakeServer()
    redis_pub = fakeredis.FakeRedis(server=server, decode_responses=True)
    redis_sub = fakeredis.FakeRedis(server=server, decode_responses=True)

    broadcaster = get_realtime_broadcaster()
    broadcaster.start_redis_subscriber(redis_client=redis_sub, channel=REDIS_REALTIME_CHANNEL)
    try:
        with client.websocket_connect("/api/v1/ws/events") as ws:
            welcome = ws.receive_json()
            assert welcome["event"] == "connection_established"

            def fake_score_callback(evt: TransactionIngestionEvent):
                return {
                    "transaction_ref": evt.payload.transaction_ref,
                    "customer_id": evt.payload.customer_id,
                    "amount": evt.payload.amount,
                    "currency": evt.payload.currency,
                    "payment_mode": evt.payload.payment_mode,
                    "city": evt.payload.city,
                    "vpa": evt.payload.vpa,
                    "fraud_score": 0.91,
                    "risk_level": "High",
                    "decision": "BLOCK",
                    "is_fraud": True,
                    "shap_values": [{"feature": "TransactionAmt", "shap_value": 0.5}],
                    "latency_ms": 1.2,
                }

            consumer = KafkaEventConsumer(
                on_event_callback=fake_score_callback,
                publish_output_to_redis=True,
                redis_client=redis_pub,
                redis_channel=REDIS_REALTIME_CHANNEL,
            )
            consumer.process_raw_message(json.dumps({
                "transaction_ref": "TXN-WS-STREAM-001",
                "customer_id": "CUST-WS-1",
                "TransactionAmt": 250.0,
                "ProductCD": "W",
            }))

            received_events = []
            deadline = time.time() + 3.0
            while time.time() < deadline and len(received_events) < 3:
                msg = ws.receive_json()
                if msg.get("event") != "heartbeat":
                    received_events.append(msg)

            event_types = {e["event"] for e in received_events}
            assert "new_transaction" in event_types
            assert "decision_event" in event_types
            assert "fraud_alert" in event_types

            tx_msg = next(e for e in received_events if e["event"] == "new_transaction")
            assert tx_msg["data"]["transaction_ref"] == "TXN-WS-STREAM-001"
            assert tx_msg["data"]["amount"] == pytest.approx(round(250.0 * USD_TO_INR_RATE, 2))
            assert tx_msg["data"]["payment_mode"] == "UPI"
            assert tx_msg["data"]["city"]
            assert tx_msg["data"]["vpa"]
            assert tx_msg["data"]["decision"] == "BLOCK"
    finally:
        broadcaster.stop_redis_subscriber()


@pytest.mark.integration
def test_redis_sets_and_postgres_entity_link_graph_replaces_neo4j(db_session):
    server = fakeredis.FakeServer()
    fake_redis = fakeredis.FakeRedis(server=server, decode_responses=True)

    repo = EntityLinkRepository(redis_client=fake_redis)
    graph_svc = EntityLinkGraphService(repo=repo)

    dev = Device(id=uuid.uuid4(), device_fingerprint="fp-shared-ring-99", is_trusted=False)
    ip = IPAddress(id=uuid.uuid4(), ip_address="103.21.124.88", geo_country="IN", geo_city="Mumbai")
    db_session.add_all([dev, ip])
    db_session.flush()

    t1 = Transaction(
        id=uuid.uuid4(),
        transaction_ref="TXN-RING-001",
        customer_id="CUST-RING-A",
        device_id=dev.id,
        ip_id=ip.id,
        amount=12000.0,
        currency="INR",
        merchant="Reliance Digital",
        category="Electronics",
        country="IN",
        risk_level=RiskLevel.HIGH,
        is_fraud=True,
    )
    t2 = Transaction(
        id=uuid.uuid4(),
        transaction_ref="TXN-RING-002",
        customer_id="CUST-RING-B",
        device_id=dev.id,
        ip_id=ip.id,
        amount=18000.0,
        currency="INR",
        merchant="Reliance Digital",
        category="Electronics",
        country="IN",
        risk_level=RiskLevel.LOW,
        is_fraud=False,
    )
    db_session.add_all([t1, t2])
    db_session.commit()

    repo.record_transaction_graph(
        user_id="CUST-RING-A",
        transaction_ref="TXN-RING-001",
        amount=12000.0,
        device_fingerprint="fp-shared-ring-99",
        ip_address="103.21.124.88",
        is_fraud=True,
    )
    repo.record_transaction_graph(
        user_id="CUST-RING-B",
        transaction_ref="TXN-RING-002",
        amount=18000.0,
        device_fingerprint="fp-shared-ring-99",
        ip_address="103.21.124.88",
        is_fraud=False,
    )

    feats = repo.get_user_graph_features(
        user_id="CUST-RING-B",
        current_device_fp="fp-shared-ring-99",
        current_ip="103.21.124.88",
        db=db_session,
    )
    assert feats.shared_device_user_count == 2
    assert feats.shared_ip_user_count == 2
    assert feats.shared_device_fraud_count == 1
    assert feats.is_device_shared is True

    rings = repo.detect_fraud_rings(min_users_per_device=2, db=db_session)
    assert any(r.entity_key == "fp-shared-ring-99" and r.user_count == 2 for r in rings)

    sub = repo.get_entity_subgraph("Device", "fp-shared-ring-99", depth=2, db=db_session)
    node_ids = {n["id"] for n in sub.nodes}
    assert "fp-shared-ring-99" in node_ids
    assert "TXN-RING-001" in node_ids
    assert "CUST-RING-A" in node_ids

    # Missing entity returns empty nodes (no hardcoded 6-node mock graph)
    empty_sub = repo.get_entity_subgraph("Device", "does-not-exist", depth=2, db=db_session)
    assert empty_sub.nodes == []
    assert empty_sub.edges == []
    assert graph_svc is not None
