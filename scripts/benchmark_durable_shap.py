"""Exercise independent consumers in a disposable local PostgreSQL schema."""
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import uuid

from sqlalchemy import insert, select, func, text
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]
from app.db.base import Base, ShapJob, User
from app.db.session import engine
from app.ml.inference.service import get_inference_service
from app.ml.inference.shap_queue import claim, process_once, schema_id


def sessions(schema):
    return sessionmaker(engine.execution_options(schema_translate_map={None: schema}))


def consume(schema, stop, ready):
    service = get_inference_service()
    factory = sessions(schema)
    ready.put(True)
    while not stop.is_set():
        if not process_once(factory, service):
            stop.wait(.025)


def crash(schema):
    _, rows = claim(sessions(schema), 8, lease_seconds=2)
    if len(rows) == 8:
        os._exit(17)


def run(frame, seconds=30, workers=6):
    if engine.url.host != "127.0.0.1" or engine.dialect.name != "postgresql":
        raise ValueError("Use an isolated local PostgreSQL database")
    service = get_inference_service()
    matrix = service._preprocessor.transform(frame.drop(columns=["isFraud"])).astype("<f4")
    template = dict(feature_schema=schema_id(tuple(service._expected_feature_names)),
                    model_version=service.MODEL_VERSION)
    schema = "bench_" + uuid.uuid4().hex
    factory = sessions(schema)
    ctx = mp.get_context("spawn")
    stop, ready = ctx.Event(), ctx.Queue()
    pool = []

    def submit(owner, start, end):
        with factory.begin() as db:
            if start == 0:
                db.add(User(id=owner, name="Load", email=f"{owner}@example.invalid",
                            hashed_password="disabled"))
                db.flush()
            now = db.scalar(select(func.clock_timestamp()))
            db.execute(insert(ShapJob), [
                dict(template, owner_id=owner, available_at=now,
                     features=matrix[i % len(matrix)].tobytes()) for i in range(start, end)])

    def counts(owner):
        with factory() as db:
            return dict(db.execute(select(ShapJob.state, func.count()).where(
                ShapJob.owner_id == owner).group_by(ShapJob.state)).all())

    with engine.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
        Base.metadata.create_all(conn.execution_options(schema_translate_map={None: schema}))
    try:
        owner = uuid.uuid4()
        submit(owner, 0, 8)
        victim = ctx.Process(target=crash, args=(schema,))
        victim.start()
        victim.join()
        assert victim.exitcode == 17 and counts(owner) == {"running": 8}
        for _ in range(workers):
            worker = ctx.Process(target=consume, args=(schema, stop, ready))
            worker.start()
            pool.append(worker)
        for _ in pool:
            ready.get(timeout=90)
        time.sleep(3)
        with factory() as db:
            jobs = db.scalars(select(ShapJob)).all()
            assert len(jobs) == 8 and all(j.state == "ready" and j.attempts == 2 for j in jobs)
            expected = service._shap_task(matrix[:8]).compute_batch()
            assert sorted(map(str, expected)) == sorted(str(j.result) for j in jobs)
        print("Recovered 8/8 after forced exit", flush=True)
        for rate in (500, 1000):
            owner = uuid.uuid4()
            start = time.monotonic()
            for i in range(seconds * 20):
                time.sleep(max(0, start + i / 20 - time.monotonic()))
                submit(owner, i * rate // 20, (i + 1) * rate // 20)
            time.sleep(max(0, start + seconds - time.monotonic()))
            print(rate, "window", time.monotonic() - start, counts(owner), flush=True)
            while True:
                states = counts(owner)
                if states.get("ready") == rate * seconds:
                    break
                if states.get("failed") or time.monotonic() - start > 600 or any(
                        not p.is_alive() for p in pool):
                    raise RuntimeError(states)
                time.sleep(.25)
            elapsed = time.monotonic() - start
            print(rate, states, "elapsed", elapsed, "TPS", rate * seconds / elapsed, flush=True)
    finally:
        stop.set()
        for worker in pool:
            worker.join()
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))


if __name__ == "__main__":
    from scripts.retrain import prepare_dataset
    data, splits = prepare_dataset(Path(sys.argv[1]))
    run(data.iloc[splits["test_idx"]])
