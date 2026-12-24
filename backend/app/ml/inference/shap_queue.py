"""Transactional TreeSHAP outbox with fenced, expiring leases."""
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import logging
import uuid

import numpy as np
from sqlalchemy import delete, func, select, update

from app.db.models import FraudAlert, FraudPrediction
from app.db.shap import ShapJob
from app.ml.inference.shap_jobs import ShapTask

log = logging.getLogger(__name__)
MAX_ATTEMPTS = 5
LEASE_SECONDS = 60
TTL = timedelta(minutes=5)


@lru_cache(maxsize=16)
def schema_id(names):
    return hashlib.sha256("\0".join(names).encode()).hexdigest()


def clock(session):
    if session.get_bind().dialect.name == "postgresql":
        return session.scalar(select(func.clock_timestamp()))
    return datetime.now(timezone.utc)


def make_job(task, version, *, prediction_id=None, owner_id=None, now=None):
    if task.matrix.shape != (1, len(task.names)):
        raise ValueError("Expected one validated feature row")
    return ShapJob(id=uuid.uuid4(), prediction_id=prediction_id, owner_id=owner_id,
                   model_version=version, feature_schema=schema_id(task.names),
                   features=task.matrix.astype("<f4", copy=False).tobytes(),
                   available_at=now or datetime.now(timezone.utc))


def claim(factory, size=16, lease_seconds=LEASE_SECONDS):
    """Commit ownership before inference. No database locks during TreeSHAP."""
    token = uuid.uuid4()
    with factory.begin() as db:
        now = clock(db)
        rows = db.execute(
            select(ShapJob.id, ShapJob.features, ShapJob.feature_schema,
                   ShapJob.model_version, ShapJob.attempts)
            .where(ShapJob.expires_at.is_(None), ShapJob.state.in_(["queued", "running"]), ShapJob.available_at <= now)
            .order_by(ShapJob.available_at, ShapJob.id).limit(size)
            .with_for_update(skip_locked=True)
        ).all()
        exhausted = [r.id for r in rows if r.attempts >= MAX_ATTEMPTS]
        if exhausted:
            db.execute(update(ShapJob).where(ShapJob.id.in_(exhausted)).values(
                state="failed", lease=None, error="LeaseExpired", expires_at=now + TTL, features=None))
        ready = [r for r in rows if r.attempts < MAX_ATTEMPTS]
        if ready:
            db.execute(update(ShapJob).where(ShapJob.id.in_([r.id for r in ready])).values(
                state="running", lease=token, attempts=ShapJob.attempts + 1,
                available_at=now + timedelta(seconds=lease_seconds)))
    return token, ready


def finish(factory, token, results, errors):
    """Fence stale workers and atomically deliver drivers with the final state."""
    with factory.begin() as db:
        now = clock(db)
        owned = db.scalars(select(ShapJob).where(
            ShapJob.id.in_([*results, *errors]), ShapJob.lease == token,
            ShapJob.state == "running", ShapJob.available_at > now,
        ).with_for_update()).all()
        for job in owned:
            job.lease = None
            if job.id in errors:
                job.error = errors[job.id]
                if job.attempts < MAX_ATTEMPTS:
                    job.state = "queued"
                    job.available_at = now + timedelta(seconds=2 ** (job.attempts - 1))
                    continue
                job.state = "failed"
                log.error("SHAP job %s exhausted retries (%s)", job.id, job.error)
            else:
                drivers = results[job.id]
                if job.prediction_id is not None:
                    changed = db.execute(update(FraudPrediction).where(
                        FraudPrediction.id == job.prediction_id,
                        FraudPrediction.model_version == job.model_version,
                    ).values(shap_values=drivers))
                    if changed.rowcount != 1:
                        raise RuntimeError("Prediction version mismatch")
                    db.execute(update(FraudAlert).where(
                        FraudAlert.prediction_id == job.prediction_id
                    ).values(shap_values=drivers))
                else:
                    job.result = drivers
                job.state = "ready"
                job.error = None
            job.features = None
            job.expires_at = now + TTL
        return len(owned)


def process_once(factory, service, size=16):
    token, rows = claim(factory, size)
    if not rows:
        return 0
    names = tuple(service._expected_feature_names)
    results, errors, matrices, ids = {}, {}, [], []
    for row in rows:
        if row.model_version != service.MODEL_VERSION or row.feature_schema != schema_id(names):
            errors[row.id] = "ModelMismatch"
        elif not row.features or len(row.features) != 4 * len(names):
            errors[row.id] = "InvalidSnapshot"
        else:
            ids.append(row.id)
            matrices.append(np.frombuffer(row.features, dtype="<f4"))
    if ids:
        try:
            drivers = ShapTask(service._booster, names, np.vstack(matrices)).compute_batch()
            results.update(zip(ids, drivers))
        except Exception:
            # Isolate a bad row before retrying healthy records.
            for key, matrix in zip(ids, matrices):
                try:
                    results[key] = ShapTask(service._booster, names, matrix[None, :])()
                except Exception as failure:
                    errors[key] = type(failure).__name__
    return finish(factory, token, results, errors)


def purge_expired(factory):
    with factory.begin() as db:
        db.execute(delete(ShapJob).where(ShapJob.expires_at <= clock(db)))
