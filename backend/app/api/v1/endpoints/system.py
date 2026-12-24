"""
app/api/v1/endpoints/system.py
─────────────────────────────────────────────────────────────────────────────
System health, readiness, and ML model registry REST API endpoints.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List
import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.deps import get_current_admin_user, get_current_user, get_db
from app.core.config import settings
from app.core.logging import logger
from app.core.model_metrics import build_model_metadata_payload, load_evaluation_results
from app.core.redis import get_redis_client
from app.db.models import User
from app.db.session import engine
from app.models.schemas import HealthResponse, ModelMetadataOut, ReadinessResponse
from app.repositories.model_repo import ModelMetadataRepository

router = APIRouter(prefix="/system", tags=["System Health & Model Registry"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness Probe",
    description="Check whether the application process is running and responsive.",
)
def liveness_probe() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        app=settings.app_name,
        version=settings.app_version,
        env=settings.app_env,
        timestamp=datetime.utcnow(),
    )


@router.get(
    "/readiness",
    response_model=ReadinessResponse,
    summary="Readiness Probe",
    description="Verify database connectivity, Redis cache availability, and loaded ML model status.",
)
def readiness_probe() -> ReadinessResponse:
    db_ok = True
    redis_ok = True
    models_ok = True

    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
    except Exception as e:
        db_ok = False
        logger.error(f"Database readiness probe failed: {e}")

    try:
        r = get_redis_client()
        if r:
            r.ping()
    except Exception:
        redis_ok = False

    try:
        from app.ml.models.banking_fraud_model import BankingFraudModel
        from app.ml.models.behavior_model import BehaviorAnomalyModel
        m1 = BankingFraudModel.get_instance()
        m2 = BehaviorAnomalyModel.get_instance()
        models_ok = m1 is not None and m2 is not None
    except Exception:
        models_ok = False

    overall_status = "ready" if (db_ok and models_ok) else "degraded"
    return ReadinessResponse(
        status=overall_status,
        database="connected" if db_ok else "disconnected",
        redis="connected" if (redis_ok and settings.redis_enabled) else "disabled/unreachable",
        models_loaded=models_ok,
        timestamp=datetime.utcnow(),
    )


@router.get(
    "/models",
    response_model=List[ModelMetadataOut],
    summary="List Active ML Models",
    description="Retrieve registry metadata, active algorithms, thresholds, and real performance metrics loaded from evaluation_results.json.",
)
def list_models(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> List[ModelMetadataOut]:
    repo = ModelMetadataRepository(db)
    models = repo.list_active()
    artifact_meta = build_model_metadata_payload()

    if not models:
        return [
            ModelMetadataOut(
                id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
                model_name=artifact_meta["model_name"],
                version=artifact_meta["version"],
                algorithm=artifact_meta["algorithm"],
                threshold=float(artifact_meta["threshold"]),
                is_active=True,
                metrics=artifact_meta["metrics"],
                trained_at=datetime.now(timezone.utc),
            )
        ]

    # Ensure active classifier model metrics reflect current evaluation_results.json
    enriched: List[ModelMetadataOut] = []
    for m in models:
        out = ModelMetadataOut.model_validate(m)
        if "behavior" not in out.model_name.lower() and artifact_meta.get("metrics"):
            out.metrics = dict(artifact_meta["metrics"])
            out.threshold = float(artifact_meta["threshold"])
            if not out.version or out.version == "2.0.0":
                out.version = artifact_meta["version"]
        enriched.append(out)
    return enriched


@router.get(
    "/evaluation",
    summary="Get Offline Model Evaluation Results",
    description="Returns full held-out test metrics, split metadata, and blend comparison directly from evaluation_results.json.",
)
def get_model_evaluation(
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    return load_evaluation_results()


@router.get(
    "/drift",
    summary="Get Feature & Score Drift (PSI)",
    description="Compute Population Stability Index (PSI) for available payment features and for the score distribution between training baseline and the latest 10K scored transactions.",
)
def get_model_drift(
    window_size: int = 10000,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_admin_user),
) -> Dict[str, Any]:
    from app.ml.drift import compute_live_drift_report

    return compute_live_drift_report(db=db, limit=min(max(1, window_size), 10000))


@router.get("/shap-queue", summary="Inspect retained SHAP jobs and due work")
def shap_queue_health(db: Session = Depends(get_db),
                      admin: User = Depends(get_current_admin_user)):
    from app.ml.inference.shap_queue import queue_stats
    return queue_stats(db)
