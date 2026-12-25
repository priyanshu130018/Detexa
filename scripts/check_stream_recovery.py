"""Force real consumer exits on a dedicated test topic in disposable Linux Compose."""
import json
import multiprocessing as mp
import os
import secrets
import time
from urllib.parse import urlparse

from kafka import KafkaConsumer, KafkaProducer, TopicPartition
import psycopg2
import redis

BROKER = "kafka:9092"


def consumer_for(tag):
    consumer = KafkaConsumer(bootstrap_servers=BROKER, api_version=(3, 7, 0),
                             group_id=tag, enable_auto_commit=False, auto_offset_reset="earliest")
    consumer.assign([TopicPartition(tag, 0)])
    return consumer


def crash(*args, **kwargs):
    os._exit(17)


def run_child(tag, stage):
    from app.streaming.kafka_consumer import KafkaEventConsumer
    from stream_worker.job import KafkaRedisStreamJob
    from stream_worker.batch import process_batch

    job = KafkaRedisStreamJob()
    if stage == "after_redis":
        job.postgres_sink.write_batch = crash
    elif stage == "after_commit":
        job.kafka_sink.producer.send_records = crash
    worker = KafkaEventConsumer(topic=tag, group_id=tag,
                                batch_callback=lambda events: process_batch(job, events))
    worker._consumer = consumer_for(tag)
    worker._running = True
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        worker._poll_batch()
        if worker._consumer.committed(TopicPartition(tag, 0)) == 2:
            worker._consumer.close()
            return
    raise TimeoutError(stage)


def main():
    if (urlparse(os.environ["DATABASE_URL"]).hostname != "ci-db"
            or urlparse(os.environ["REDIS_URL"]).hostname != "redis"
            or os.environ["KAFKA_BOOTSTRAP_SERVERS"] != BROKER):
        raise SystemExit("Requires the isolated CI database (ci-db)")
    from app.feature_store.keys import FeatureKeyBuilder
    tag = "recovery-" + secrets.token_hex(6)
    producer = KafkaProducer(bootstrap_servers=BROKER, api_version=(3, 7, 0), acks="all")
    for i in range(2):
        value = dict(header=dict(event_type="TRANSACTION_INGESTED", idempotency_key=f"{tag}-{i}",
                                 partition_key=tag), payload=dict(
            transaction_ref=tag, amount=123, transaction_type="UPI", customer_id=tag))
        producer.send(tag, partition=0, value=json.dumps(value).encode()).get(timeout=30)
    producer.close()
    for stage, exitcode, expected in [
        ("after_redis", 17, (0, 0, 0)), ("after_commit", 17, (1, 1, 1)),
        ("recover", 0, (1, 1, 0)),
    ]:
        child = mp.get_context("fork").Process(target=run_child, args=(tag, stage))
        child.start()
        child.join(timeout=90)
        if child.is_alive():
            child.terminate()
            child.join()
        assert child.exitcode == exitcode, (stage, child.exitcode)
        consumer = consumer_for(tag)
        offset = consumer.committed(TopicPartition(tag, 0))
        consumer.close()
        assert offset == (2 if stage == "recover" else None), (stage, offset)
        with psycopg2.connect(os.environ["DATABASE_URL"]) as db, db.cursor() as cur:
            cur.execute("""SELECT count(t.id), count(p.id), count(d.transaction_ref)
                FROM transactions t LEFT JOIN fraud_predictions p ON t.id=p.transaction_id
                LEFT JOIN stream_deliveries d ON t.transaction_ref=d.transaction_ref
                WHERE t.transaction_ref=%s""", (tag,))
            assert cur.fetchone() == expected
            cur.execute("SELECT count(*) FROM shap_jobs WHERE prediction_id IS NOT NULL AND "
                        "prediction_id IN (SELECT p.id FROM fraud_predictions p JOIN transactions t "
                        "ON t.id=p.transaction_id WHERE t.transaction_ref=%s)", (tag,))
            assert cur.fetchone()[0] == expected[1]
        cache = redis.Redis.from_url(os.environ["REDIS_URL"])
        assert int(cache.hget(FeatureKeyBuilder.counters_hash_key(tag), "total_txns_seen")) == 1
        print(stage, "txn/pred/pending", expected, "offset", offset, "Redis 1", flush=True)


if __name__ == "__main__":
    main()
