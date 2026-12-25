"""Profile worker stages on an otherwise idle disposable Compose stack."""
import cProfile
import os
import pstats
import secrets
from urllib.parse import urlparse


def profile():
    if (urlparse(os.environ["DATABASE_URL"]).hostname != "ci-db"
            or urlparse(os.environ["REDIS_URL"]).hostname != "redis"
            or os.environ["KAFKA_BOOTSTRAP_SERVERS"] != "kafka:9092"):
        raise SystemExit("The isolated CI database and brokers are required")
    from app.ml.inference.shap_reuse import ExplanationCache
    from app.db.session import SessionLocal
    from app.db.shap import ShapJob
    from app.ml.inference.shap_queue import process_once
    from app.streaming.kafka_consumer import KafkaEventConsumer
    from stream_worker.batch import process_batch
    from stream_worker.job import KafkaRedisStreamJob

    with SessionLocal() as db:
        if db.query(ShapJob).filter(ShapJob.expires_at.is_(None)).first():
            raise RuntimeError("Queue must be idle")
    job = KafkaRedisStreamJob()
    decoder = KafkaEventConsumer()
    service = job.scoring_op.inference_service
    cache = ExplanationCache(service._booster)
    tag = secrets.token_hex(8)
    for step in range(17):
        if step == 1:
            profiler = cProfile.Profile()
            profiler.enable()
        rows = [decoder._decode_event(dict(transaction_ref=f"{tag}-{i}",
                customer_id=f"{tag}-{i % 512}", amount=10 + (71*i) % 50000,
                merchant=f"shop-{i % 32}", transaction_type="UPI"))
                for i in range(step*128, (step+1)*128)]
        assert process_batch(job, rows) == 128
        for _ in range(2):
            assert process_once(SessionLocal, service, 64, cache=cache) == 64
    profiler.disable()
    print("SHAP reuse", cache.hits, "computed", cache.misses)
    stats = pstats.Stats(profiler).strip_dirs()
    stats.sort_stats("cumulative").print_stats(
        "process_batch|process_once|compute_batch|predict_deferred_batch|write_batch|_deliver_batch|_encode_row|inplace_predict|send_records|:.*\\(claim\\)")
    stats.sort_stats("tottime").print_stats(12)


if __name__ == "__main__":
    profile()
