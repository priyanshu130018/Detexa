"""Local synthetic test. Never points at Detexa production topics or Redis."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter_ns, sleep
from uuid import uuid4
import redis
import numpy as np
from kafka import KafkaProducer
from app.streaming import (TransactionPayload, TransactionIngestionEvent, EventHeader,
                           EventType, RealTimeDecisionEngine, AggregatedFeatures)
from .worker import Shadow, consume, enqueue_feedback
from .engine import HERE, MODEL, parse, vector, FIELDS

BROKER = "127.0.0.1:19095"


def fixtures(count):
    root = MODEL.parents[2]
    def table(name):
        with (root/(name+".csv")).open() as stream:
            yield from csv.DictReader(stream)
    dates = {r["customer_id"]:r["opened_date"] for r in table("customers")}
    cats = {r["recipient_id"]:r["category"] for r in table("recipients")}
    for i,r in enumerate(table("events")):
        if i>=count:
            break
        context = {k:r[k] for k in ["event_time","recipient_id","initiation","payment_type"]}
        context.update(category=cats[r["recipient_id"]],opened_date=dates[r["customer_id"]])
        payload = TransactionPayload(transaction_ref=r["transaction_id"],customer_id=r["customer_id"],
                                     transaction_type="UPI",amount=int(r["amount_paise"])/100,
                                     transaction_direction="Debit",currency="INR",
                                     device_fingerprint=r["device_id"],upi_context=context)
        yield TransactionIngestionEvent(header=EventHeader(event_type=EventType.TRANSACTION_INGESTED),payload=payload)


def bench():
    scope = uuid4().hex
    topic = "detexa.shadow.test."+scope
    client = redis.Redis(port=16385,decode_responses=True,socket_timeout=4)
    worker = Shadow(client,scope)
    events = list(fixtures(550))
    engine = RealTimeDecisionEngine()
    def decisions():
        return [engine.evaluate(ev.payload,AggregatedFeatures(),[.01,.49,.68,.99][i%4])
                for i,ev in enumerate(events)]
    snapshot = [ev.model_dump_json() for ev in events]
    before = decisions()
    starts,finished = {},{}
    stop,ready = Event(),Event()
    def done(result):
        if isinstance(result,str):
            raise AssertionError(result)
        finished[result["transaction_ref"]] = perf_counter_ns()
    producer = KafkaProducer(bootstrap_servers=BROKER,api_version=(2,5,0),acks="all",
                             max_block_ms=15000,request_timeout_ms=12000)
    assert producer.partitions_for(topic)=={0}
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(consume,worker,BROKER,topic,stop,ready,done)
        try:
            for _ in range(150):
                if future.done():
                    future.result()
                if ready.wait(.1):
                    break
            assert ready.is_set()
            for i,ev in enumerate(events):
                if i==50:
                    for _ in range(300):
                        if future.done():
                            future.result()
                        if len(finished)==50:
                            break
                        sleep(.05)
                    assert len(finished)==50
                ref = ev.payload.transaction_ref
                starts[ref] = perf_counter_ns()
                producer.send(topic,key=ref.encode(),value=ev.model_dump_json().encode())
                sleep(.02)
            producer.flush(timeout=15)
            for _ in range(200):
                if future.done():
                    future.result()
                if len(finished)==len(events):
                    break
                sleep(.05)
        finally:
            stop.set()
            producer.close(timeout=5)
            future.result(timeout=15)
    assert len(finished)==len(events)
    assert client.xlen(worker.prefix+"scores")==len(events)
    assert decisions()==before and snapshot==[ev.model_dump_json() for ev in events]
    assert worker.process(events[-1].model_dump())=="duplicate"
    assert worker.process(events[0].model_dump())=="late"
    assert worker.process({"payload":{"transaction_type":"UPI"}})=="unsupported"
    assert client.xlen(worker.prefix+"scores")==len(events)
    # Use an independent scope for tied timestamps, retry and feedback checks.
    check_feedback(client,events[0].model_dump())
    sample = list(starts)[50:]
    lat = [(finished[k]-starts[k])/1e6 for k in sample]
    result = {"samples":len(sample),"warmup":50,"unchanged_decisions":len(before),
              "startup_max_ms":max((finished[k]-starts[k])/1e6 for k in list(starts)[:50]),
              "offered_per_s":(len(sample)-1)*1e9/(starts[sample[-1]]-starts[sample[0]]),
              "ms":dict(zip(["p50","p95","p99","max"],np.percentile(lat,[50,95,99,100])))}
    print(result)
    (HERE/"latency.json").write_text(json.dumps(result,indent=2)+"\n")


def check_feedback(client,event):
    from datetime import datetime,timedelta
    w = Shadow(client,uuid4().hex)
    p = event["payload"]
    t = datetime.fromisoformat(p["upi_context"]["event_time"])
    assert isinstance(w.process(event),dict)
    for kind in ("failed","confirmed"):
        enqueue_feedback(w.state,kind,p["transaction_ref"],(t+timedelta(seconds=3)).isoformat())
    for seconds,expected in [(3,0),(4,1)]:
        p["transaction_ref"] = "next"+str(seconds)
        p["upi_context"]["event_time"] = (t+timedelta(seconds=seconds)).isoformat()
        args,context = parse(event)
        w.drain(args[2])
        features = dict(zip(FIELDS,vector(args,context,w.state.apply(args))))
        assert features["prior_confirmed_payers"]==features["known_failures_24h"]==expected
        assert isinstance(w.process(event),dict)
        assert w.process(event)=="duplicate"
    assert client.xlen(w.prefix+"scores")==3


if __name__=="__main__":
    bench()
