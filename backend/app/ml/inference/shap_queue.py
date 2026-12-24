"""Transactional TreeSHAP outbox with fenced, expiring leases."""
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import logging
import uuid

import numpy as np
from sqlalchemy import String, case, cast, column, delete, func, select, update
from sqlalchemy.dialects.postgresql import JSONB, UUID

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


def queue_stats(db):
    """One consistent snapshot. Terminal counts cover retained jobs only."""
    now = clock(db)
    queued = ShapJob.state == "queued"
    running = ShapJob.state == "running"
    due = ShapJob.available_at <= now
    count = func.count()
    row = db.execute(select(
        count.filter(queued).label("queued"),
        count.filter(running).label("running"),
        count.filter(queued & ~due).label("delayed"),
        count.filter(running & due).label("expired_leases"),
        count.filter(ShapJob.state == "failed").label("failed"),
        count.filter(ShapJob.state == "ready").label("ready"),
        count.filter(ShapJob.attempts > 1).label("retried"),
        func.min(ShapJob.available_at).filter((queued | running) & due).label("oldest"),
    )).one()
    result = dict(row._mapping)
    oldest = result.pop("oldest")
    result["backlog"] = row.queued + row.running
    result["oldest_due_seconds"] = (
        (now - oldest.replace(tzinfo=oldest.tzinfo or timezone.utc)).total_seconds()
        if oldest else 0
    )
    return result


def _deliver_batch(db, token, results, now):
    """Fence and complete a batch in one UPDATE, then publish stream results atomically."""
    jobs = ShapJob.__table__
    # A single typed bind keeps SQL text and compilation cost independent of batch size.
    payload = [{"job_id": str(key), "drivers": drivers} for key, drivers in results.items()]
    data = func.jsonb_to_recordset(cast(payload, JSONB)).table_valued(
        column("job_id", UUID), column("drivers", JSONB)).render_derived(with_types=True)
    delivered = db.execute(update(jobs).where(
        jobs.c.id == data.c.job_id, jobs.c.lease == token,
        jobs.c.state == "running", jobs.c.available_at > now,
    ).values(state="ready", lease=None, error=None, features=None, expires_at=now + TTL,
             result=case((jobs.c.prediction_id.is_(None), data.c.drivers.cast(jobs.c.result.type))))
        .returning(jobs.c.id, jobs.c.prediction_id, jobs.c.model_version)).all()
    stream = [dict(target=str(r.prediction_id), version=r.model_version, drivers=results[r.id])
              for r in delivered if r.prediction_id is not None]
    if stream:
        pred = FraudPrediction.__table__
        alert = FraudAlert.__table__
        rows = func.jsonb_to_recordset(cast(stream, JSONB)).table_valued(
            column("target", UUID), column("version", String), column("drivers", JSONB)
        ).render_derived(with_types=True)
        changed = db.execute(update(pred).where(
            pred.c.id == rows.c.target, pred.c.model_version == rows.c.version,
        ).values(shap_values=rows.c.drivers.cast(pred.c.shap_values.type)))
        if changed.rowcount != len(stream):
            raise RuntimeError("Prediction version mismatch")
        db.execute(update(alert).where(alert.c.prediction_id == rows.c.target)
                   .values(shap_values=rows.c.drivers.cast(pred.c.shap_values.type)))
    return len(delivered)


def finish(factory, token, results, errors):
    """Fence stale workers and atomically deliver drivers with the final state."""
    with factory.begin() as db:
        now = clock(db)
        if results and not errors and db.get_bind().dialect.name == "postgresql":
            return _deliver_batch(db, token, results, now)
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


def process_once(factory, service, size=64, *, cache=None):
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
            task = ShapTask(service._booster, names, np.vstack(matrices))
            drivers = cache.explain(task) if cache is not None else task.compute_batch()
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
