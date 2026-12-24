"""
app/api/v1/endpoints/predict.py
─────────────────────────────────────────────────────────────────────────────
AI Prediction REST API endpoints: Single/Batch Indian Banking Fraud & Behavioral Anomaly.
"""

from datetime import datetime, timezone
import logging
from uuid import UUID
from fastapi import Body, APIRouter, Depends, HTTPException, status

from sqlalchemy import func
from sqlalchemy.orm import Session
from app.db.session import get_db
from app.db.shap import ShapJob
from app.ml.inference.shap_queue import make_job, clock

logger = logging.getLogger("detexa.predict")

from app.api.deps import get_behavior_service, get_current_user, get_fraud_service
from app.db.models import User
from app.models.schemas import (
    BatchBankingFraudIn,
    BatchBankingFraudOut,
    BatchCreditFraudIn,
    BatchCreditFraudOut,
    BehaviorIn,
    BehaviorPredictionOut,
    FraudPredictionOut,
    TransactionIn,
)
from app.services.behavior_service import BehaviorDetectionService
from app.services.fraud_service import FraudDetectionService

router = APIRouter(prefix="/predict", tags=["AI Prediction & Risk Scoring"])


@router.post(
    "/transaction",
    response_model=FraudPredictionOut,
    status_code=status.HTTP_200_OK,
    summary="Predict Indian Banking Transaction Fraud (Single)",
    description="Run the XGBoost pipeline on an Indian banking transaction payload to compute fraud score, risk level, automated decision (ALLOW/CHALLENGE/REVIEW/BLOCK), and TreeSHAP explainability drivers.",
)
@router.post(
    "/credit",
    response_model=FraudPredictionOut,
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def predict_transaction(
    payload: TransactionIn,
    fraud_svc: FraudDetectionService = Depends(get_fraud_service),
    current_user: User = Depends(get_current_user),
) -> FraudPredictionOut:
    data = payload.model_dump()
    if not data.get("user_id"):
        data["user_id"] = str(current_user.id)
    if not data.get("customer_id") and data.get("user_id"):
        data["customer_id"] = str(data["user_id"])

    result_dict = fraud_svc.predict_banking(data)
    result = FraudPredictionOut(**result_dict)

    # Push real-time event to connected WebSockets and SSE clients
    try:
        from app.core.realtime_broadcaster import get_realtime_broadcaster
        rb = get_realtime_broadcaster()
        amt = result.amount_inr or data.get("transaction_amount") or data.get("amount") or 0.0
        rb.push_new_transaction({
            "id": result.transaction_id,
            "transaction_ref": result.transaction_ref or result.transaction_id,
            "customer_id": data.get("customer_id"),
            "amount": amt,
            "transaction_amount": amt,
            "account_type": data.get("account_type", "Savings"),
            "transaction_type": result.payment_mode or data.get("transaction_type", "UPI"),
            "payment_mode": result.payment_mode or data.get("payment_mode", "UPI"),
            "city": result.city or data.get("city"),
            "vpa": result.vpa or data.get("vpa"),
            "channel": data.get("channel", "Mobile_App"),
            "kyc_status": data.get("kyc_status", "Verified"),
            "state": data.get("state", "Maharashtra"),
            "merchant": data.get("merchant", "Online Merchant"),
            "category": data.get("merchant_category") or data.get("category", "Retail"),
            "country": data.get("country", "IN"),
            "fraud_score": result.fraud_score,
            "risk_level": result.risk_level,
            "decision": result.decision,
            "is_fraud": result.is_fraud,
            "latency_ms": result.latency_ms,
            "model_version": result.model_version,
            "timestamp": data.get("timestamp") or str(result.transaction_id),
        })
        rb.push_decision({
            "transaction_id": result.transaction_id,
            "decision": result.decision,
            "fraud_score": result.fraud_score,
            "risk_level": result.risk_level,
        })
        if result.is_fraud or result.risk_level == "High" or result.decision in ("BLOCK", "REVIEW"):
            rb.push_fraud_alert({
                "id": f"alt_{result.transaction_id[:8]}",
                "transaction_id": result.transaction_id,
                "alert_type": "banking_fraud",
                "risk_level": result.risk_level,
                "score": result.fraud_score,
                "description": f"High risk {data.get('transaction_type', 'UPI')} transaction of ₹{amt:,.2f} flagged ({result.decision})",
                "status": "open",
            })
    except Exception as exc:
        logger.warning(f"Failed to buffer recent transaction/alert to Redis: {exc}")

    return result


@router.post(
    "/transaction/batch",
    response_model=BatchBankingFraudOut,
    status_code=status.HTTP_200_OK,
    summary="Predict Indian Banking Transaction Fraud (Batch)",
    description="Run high-throughput batch inference over an array of banking transaction payloads.",
)
@router.post(
    "/credit/batch",
    response_model=BatchBankingFraudOut,
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
)
def predict_transaction_batch(
    payload: BatchBankingFraudIn,
    fraud_svc: FraudDetectionService = Depends(get_fraud_service),
    current_user: User = Depends(get_current_user),
) -> BatchBankingFraudOut:
    items = [t.model_dump() for t in payload.transactions]
    for item in items:
        if not item.get("user_id"):
            item["user_id"] = str(current_user.id)
        if not item.get("customer_id") and item.get("user_id"):
            item["customer_id"] = str(item["user_id"])
    return BatchBankingFraudOut(**fraud_svc.predict_batch(items))


@router.post(
    "/behavior",
    response_model=BehaviorPredictionOut,
    status_code=status.HTTP_200_OK,
    summary="Predict Behavioral Anomaly",
    description="Evaluate session telemetry, keystroke cadence, mouse velocity, device consistency, and network reputation for anomaly detection.",
)
def predict_behavior(
    payload: BehaviorIn,
    behavior_svc: BehaviorDetectionService = Depends(get_behavior_service),
    current_user: User = Depends(get_current_user),
) -> BehaviorPredictionOut:
    data = payload.model_dump()
    if not data.get("user_id"):
        data["user_id"] = str(current_user.id)
    return behavior_svc.predict_behavior(data)


@router.post(
    "/realtime",
    status_code=status.HTTP_200_OK,
    summary="Real-time fraud inference",
    description="Set defer_shap=true to request a separate TreeSHAP result. Poll the returned explanation ID.",
)
def predict_realtime(
    payload: TransactionIn,
    defer_shap: bool = False,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    from app.ml.inference import get_inference_service
    from app.feature_store import get_feature_store
    from app.graph import get_graph_service

    data = payload.model_dump()
    user_key = str(payload.customer_id or payload.user_id or current_user.id)
    amt = payload.transaction_amount or payload.amount or 0.0

    # Fetch live features from Redis Feature Store & Entity Link Graph with graceful degradation
    try:
        redis_hot = get_feature_store().get_hot_features(
            user_key=user_key,
            current_amount=amt,
            current_merchant=payload.merchant,
            current_category=payload.merchant_category or payload.category,
            current_device=payload.device_fingerprint,
            current_ip=payload.ip_address,
            current_country=payload.country or "IN",
        )
    except Exception:
        redis_hot = None

    try:
        graph_feats = get_graph_service().get_features(
            user_id=user_key,
            current_device_fp=payload.device_fingerprint,
            current_ip=payload.ip_address,
        )
    except Exception:
        graph_feats = None

    tasks = []
    result = get_inference_service().predict(
        payload=data,
        redis_features=redis_hot,
        graph_features=graph_feats,
        defer_shap=tasks.append if defer_shap else None,
    )

    response = result.to_dict()
    if not tasks:
        return response

    try:
        job = make_job(tasks[0], result.model_version, owner_id=current_user.id, now=clock(db))
        ticket = str(job.id)
        db.add(job)
        db.commit()
    except Exception:
        db.rollback()
        logging.getLogger(__name__).warning("SHAP submission failed, computing inline")
        try:
            response.update(shap_drivers=tasks[0](), shap_status="ready")
        except Exception:
            response.update(shap_status="failed")
        return response
    return {**response, "shap_status": "pending", "explanation_id": ticket}


@router.get("/realtime/shap/{explanation_id}", summary="Retrieve your deferred SHAP result")
def realtime_shap(explanation_id: UUID, current_user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    # Keep snapshots out of polling responses and evaluate expiry in the same query.
    now = func.clock_timestamp() if db.get_bind().dialect.name == "postgresql" else clock(db)
    job = db.query(ShapJob.state, ShapJob.model_version, ShapJob.result).filter(
        ShapJob.id == explanation_id, ShapJob.owner_id == current_user.id,
        ShapJob.expires_at.is_(None) | (ShapJob.expires_at > now),
    ).one_or_none()
    if job is None:
        raise HTTPException(status_code=404, detail="Explanation missing or expired")
    state = "pending" if job.state in ("queued", "running") else job.state
    return {"status": state, "model_version": job.model_version, "shap_drivers": job.result}


@router.post("/realtime/batch", summary="Score up to 64 payments with deferred explanations")
def realtime_batch(payloads: list[TransactionIn] = Body(min_length=1, max_length=64),
                   db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    from app.ml.inference import get_inference_service
    from app.feature_store import get_feature_store
    from app.graph import get_graph_service

    requests = [dict(user_key=str(p.customer_id or p.user_id or current_user.id),
                     current_amount=p.transaction_amount or p.amount or 0.0,
                     current_merchant=p.merchant, current_category=p.merchant_category or p.category,
                     current_device=p.device_fingerprint, current_ip=p.ip_address,
                     current_country=p.country or "IN") for p in payloads]
    features = get_feature_store().get_hot_batch(requests)
    graph = get_graph_service()
    rows = [(p.model_dump(), hot, graph.get_features(
        user_id=req["user_key"], current_device_fp=p.device_fingerprint, current_ip=p.ip_address))
        for p, req, hot in zip(payloads, requests, features, strict=True)]
    try:
        scored = get_inference_service().predict_deferred_batch(rows)
    except RuntimeError as exc:
        raise HTTPException(503, "Batch scoring unavailable") from exc
    now = clock(db)
    jobs = [make_job(task, result.model_version, owner_id=current_user.id, now=now)
            for result, task in scored]
    response = [{**result.to_dict(), "shap_status": "pending", "explanation_id": str(job.id)}
                for (result, _), job in zip(scored, jobs)]
    db.add_all(jobs)
    db.commit()
    return response
