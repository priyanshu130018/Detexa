"""
API tests for POST /api/v1/alerts/{id}/feedback.
"""

from datetime import datetime, timezone
import uuid

from fastapi.testclient import TestClient
import pytest

from app.db.models import (
    AlertFeedback,
    AlertStatus,
    AuditLog,
    FraudAlert,
    RiskLevel,
    Transaction,
)


@pytest.mark.api
class TestAlertFeedbackAPI:
    def test_submit_alert_feedback_confirmed_fraud_and_false_positive(
        self, client: TestClient, auth_headers: dict, db_session, test_user
    ):
        txn = Transaction(
            id=uuid.uuid4(),
            user_id=test_user.id,
            transaction_ref=f"TXN-API-FB-{uuid.uuid4().hex[:6]}",
            amount=12000.0,
            transaction_amount=12000.0,
            currency="INR",
            fraud_score=0.78,
            risk_level=RiskLevel.HIGH,
            is_fraud=False,
            timestamp=datetime.now(timezone.utc),
        )
        db_session.add(txn)
        db_session.flush()

        alert = FraudAlert(
            id=uuid.uuid4(),
            user_id=test_user.id,
            transaction_id=txn.id,
            alert_type="credit_fraud",
            risk_level=RiskLevel.HIGH,
            score=0.78,
            status=AlertStatus.OPEN,
            description="API feedback test alert",
            created_at=datetime.now(timezone.utc),
        )
        db_session.add(alert)
        db_session.commit()

        # 1. Submit confirmed_fraud
        resp = client.post(
            f"/api/v1/alerts/{alert.id}/feedback",
            json={"feedback": "confirmed_fraud", "notes": "Verified with cardholder"},
            headers=auth_headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["alert_id"] == str(alert.id)
        assert body["transaction_id"] == str(txn.id)
        assert body["analyst_id"] == str(test_user.id)
        assert body["feedback"] == "confirmed_fraud"
        assert body["status"] == "resolved"
        assert body["created_at"] is not None

        db_session.refresh(txn)
        db_session.refresh(alert)
        assert txn.label == 1
        assert txn.is_fraud is True
        assert alert.status == AlertStatus.RESOLVED

        # Verify AlertFeedback & AuditLog rows in DB
        fb_rows = db_session.query(AlertFeedback).filter(AlertFeedback.alert_id == alert.id).all()
        assert len(fb_rows) == 1
        assert fb_rows[0].analyst_id == test_user.id
        assert fb_rows[0].label == "confirmed_fraud"

        audit_rows = (
            db_session.query(AuditLog)
            .filter(AuditLog.entity_id == str(alert.id), AuditLog.action == "ALERT_FEEDBACK_SUBMITTED")
            .all()
        )
        assert len(audit_rows) == 1

        # 2. Submit false_positive
        resp2 = client.post(
            f"/api/v1/alerts/{alert.id}/feedback",
            json={"feedback": "false_positive"},
            headers=auth_headers,
        )
        assert resp2.status_code == 200
        assert resp2.json()["feedback"] == "false_positive"
        assert resp2.json()["status"] == "false_positive"

        db_session.refresh(txn)
        assert txn.label == 0
        assert txn.is_fraud is False

        # 3. Verify GET /alerts returns latest feedback fields
        list_resp = client.get("/api/v1/alerts", headers=auth_headers)
        assert list_resp.status_code == 200
        items = list_resp.json()["items"]
        matched = [a for a in items if a["id"] == str(alert.id)]
        assert len(matched) == 1
        assert matched[0]["feedback_label"] == "false_positive"
        assert matched[0]["feedback_analyst_id"] == str(test_user.id)

        # 4. Invalid feedback label -> 422
        bad_resp = client.post(
            f"/api/v1/alerts/{alert.id}/feedback",
            json={"feedback": "unknown_label"},
            headers=auth_headers,
        )
        assert bad_resp.status_code == 422

        # 5. Missing alert -> 404
        missing_resp = client.post(
            f"/api/v1/alerts/{uuid.uuid4()}/feedback",
            json={"feedback": "confirmed_fraud"},
            headers=auth_headers,
        )
        assert missing_resp.status_code == 404

        db_session.refresh(alert)
        assert alert.status == AlertStatus.FALSE_POSITIVE
        assert alert.resolution_notes is None
        assert {row.label for row in alert.feedbacks} == {"confirmed_fraud", "false_positive"}
        assert db_session.query(AuditLog).filter_by(entity_id=str(alert.id)).count() == 2

    def test_requires_admin(self, client, auth_headers, db_session, test_user):
        url = f"/api/v1/alerts/{uuid.uuid4()}/feedback"
        body = {"feedback": "confirmed_fraud"}
        assert client.post(url, json=body).status_code in (401, 403)
        test_user.is_admin = False
        db_session.commit()
        assert client.post(url, json=body, headers=auth_headers).status_code == 403
        assert db_session.query(AlertFeedback).count() == 0

    def test_failed_commit_leaves_no_partial_feedback(self, db_session, test_user, monkeypatch):
        from fastapi import HTTPException
        from sqlalchemy.orm import Session
        from app.services.alert_service import AlertService

        txn = Transaction(transaction_ref=str(uuid.uuid4()), amount=250, currency="INR")
        db_session.add(txn)
        db_session.flush()
        alert = FraudAlert(transaction_id=txn.id, alert_type="credit_fraud",
                           risk_level=RiskLevel.HIGH, score=0.8, description="rollback")
        db_session.add(alert)
        db_session.flush()
        with Session(bind=db_session.connection(), join_transaction_mode="create_savepoint") as session:
            def fail_commit():
                session.flush()
                raise RuntimeError("simulated write failure")

            monkeypatch.setattr(session, "commit", fail_commit)
            with pytest.raises(HTTPException) as error:
                AlertService(session).submit_feedback(alert.id, "confirmed_fraud", test_user.id)
            assert error.value.status_code == 500
        db_session.refresh(alert)
        db_session.refresh(txn)
        assert alert.status == AlertStatus.OPEN
        assert txn.label is None
        assert db_session.query(AlertFeedback).filter_by(alert_id=alert.id).count() == 0
        assert db_session.query(AuditLog).filter_by(entity_id=str(alert.id)).count() == 0
