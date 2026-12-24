"""Loopback-only V1 replay. No Detexa API, live topics, DB or action handlers."""
import csv
import hashlib
import io
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import redis
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from kafka import KafkaProducer
from scipy.special import logit

from .engine import MODEL, FIELDS, vector
from .worker import Shadow, consume

ROOT = MODEL.parents[2]
DIST = Path(__file__).resolve().parents[2]/"frontend/dist"
BROKER = "127.0.0.1:19175"
BASE_HASH = "7fe3f660e96035ca082b7997e42d5e44d664732571e394d3e4a88b1fbcecbf6c"
app = FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
app.mount("/assets",StaticFiles(directory=DIST/"assets",check_dir=False))
snapshot = {"phase":"starting","count":0}


class Observer(Shadow):
    def __init__(self,client,scope):
        super().__init__(client,scope)
        data = (MODEL.parents[1]/"D_XGBoost.joblib").read_bytes()
        if hashlib.sha256(data).hexdigest()!=BASE_HASH:
            raise RuntimeError("unexpected baseline file")
        self.base = joblib.load(io.BytesIO(data))
        self.base["model"].set_params(n_jobs=1)
        self.idx = [FIELDS.index(k) for k in self.base["features"]]
        self.thresholds = [float(b["threshold"]) for b in (self.base,self.model.b)]

    def baseline(self,rows):
        x = np.asarray(rows,dtype=float)[:,self.idx]
        p = self.base["model"].predict_proba(x)[:,1].astype(float)
        z = logit(np.clip(p,1e-10,1-1e-10)).reshape(-1,1)
        return self.base["calibrator"].predict_proba(z)[:,1]

    def observe(self,row):
        return {"baseline":float(self.baseline([row])[0])}


def table(name):
    with (ROOT/(name+".csv")).open() as src:
        yield from csv.DictReader(src)


def seconds(s):
    return int(datetime.fromisoformat(s).timestamp())


def requests():
    cats = {r["recipient_id"]:r["category"] for r in table("recipients")}
    opened = {r["customer_id"]:date.fromisoformat(r["opened_date"]) for r in table("customers")}
    for r in table("events"):
        dt = datetime.fromisoformat(r["event_time"])
        u,v = r["customer_id"],r["recipient_id"]
        args = ("payment",r["transaction_id"],int(dt.timestamp()),u,v,r["device_id"],cats[v],
                int(r["amount_paise"]),r["payment_type"])
        ctx = (r["initiation"],dt.hour,dt.weekday()>=5,(dt.date()-opened[u]).days)
        yield args,ctx,r["event_time"],opened[u].isoformat()


def envelope(entry):
    (_,ref,_,u,v,d,cat,paise,rail),ctx,stamp,opened = entry
    return {"header":{"event_type":"TRANSACTION_INGESTED","source":"synthetic-v1","timestamp":stamp},
            "payload":{"transaction_ref":ref,"customer_id":u,"device_fingerprint":d,
                       "amount":paise/100,"currency":"INR","transaction_direction":"Debit",
                       "transaction_type":"UPI","upi_context":{"payment_type":rail,"category":cat,
                       "recipient_id":v,"initiation":ctx[0],"event_time":stamp,"opened_date":opened}}}


class Monitor:
    """Score at request time. Evaluate only after the entire 45-day window matures."""
    def __init__(self,limits):
        self.limits = limits
        self.alerts = [0,0]
        self.metrics = [dict(tp=0,fp=0,value=0,first=0) for _ in limits]
        self.rows,self.diff = deque(maxlen=12),deque(maxlen=12)
        self.pending = deque()
        self.count = self.disagree = self.frauds = self.total = self.mature = self.first = 0
        self.dates = []
        self.labels = {}
        incidents = set()
        for r in table("labels"):
            if r["is_fraud"]=="1":
                ref = r["transaction_id"]
                self.labels[ref] = (int(r["gross_fraud_paise"]),r["incident_id"] not in incidents)
                incidents.add(r["incident_id"])
                self.dates.append((seconds(r["label_available_at"]),"confirmed",ref))
        self.dates.sort()
        self.confirmed = 0

    def record(self,entry,a,b):
        args,_,stamp,_ = entry
        ref,t = args[1:3]
        flags = [int(float(p)>=cut) for p,cut in zip([a,b],self.limits)]
        self.count += 1
        self.stamp = stamp
        for j,flag in enumerate(flags):
            self.alerts[j] += flag
        row = dict(id=ref,at=stamp,kind=args[-1],amount=args[-2],scores=[float(a),float(b)],flags=flags)
        self.rows.appendleft(row)
        if flags[0]!=flags[1]:
            self.disagree += 1
            self.diff.appendleft(row)
        self.pending.append((t+45*86400,ref,flags))
        self.advance(t)

    def advance(self,t):
        while self.confirmed<len(self.dates) and self.dates[self.confirmed][0]<t:
            self.confirmed += 1
        while self.pending and self.pending[0][0]<t:
            _,ref,flags = self.pending.popleft()
            value,first = self.labels.get(ref,(0,False))
            fraud = ref in self.labels
            self.mature += 1
            self.frauds += fraud
            self.total += value
            self.first += first
            for stats,flag in zip(self.metrics,flags):
                if flag:
                    stats["tp" if fraud else "fp"] += 1
                    stats["value"] += value
                    stats["first"] += first

    def publish(self,phase):
        global snapshot
        snapshot = dict(phase=phase,stamp=self.stamp,count=self.count,confirmed=self.confirmed,
                        limits=self.limits,alerts=self.alerts.copy(),disagree=self.disagree,
                        mature=self.mature,frauds=self.frauds,total=self.total,first=self.first,
                        metrics=[v.copy() for v in self.metrics],rows=list(self.rows),diff=list(self.diff))


def warm(worker,monitor,source,updates):
    """Historical Redis replay before switching to individually delivered June requests."""
    while True:
        batch = []
        for entry in source:
            if entry[2][:7]=="2025-06":
                start = entry
                break
            batch.append(entry)
            if len(batch)==2000:
                start = None
                break
        if batch:
            pipe = worker.client.pipeline(transaction=False)
            idx = []
            for args,_,_,_ in batch:
                while updates and updates[-1][0]<args[2]:
                    t,k,ref = updates.pop()
                    worker.state.apply((k,ref,t),pipe)
                idx.append(len(pipe))
                worker.state.apply(args,pipe)
            states = pipe.execute()
            if not all(isinstance(s,list) or s=="recorded" for s in states):
                raise RuntimeError("unordered synthetic history")
            matrix = np.array([vector(entry[0],entry[1],states[i]) for entry,i in zip(batch,idx)],dtype=float)
            for entry,a,b in zip(batch,worker.baseline(matrix),worker.model.score(matrix)):
                monitor.record(entry,a,b)
            monitor.publish("warming")
        if start is not None:
            return start


def replay():
    from itertools import chain
    scope = "demo-"+uuid.uuid4().hex
    topic = "detexa.synthetic.upi."+scope
    client = redis.Redis(host="127.0.0.1",port=16475,decode_responses=True,socket_timeout=10)
    worker = Observer(client,scope)
    monitor = Monitor(worker.thresholds)
    source = requests()
    updates = monitor.dates+[(seconds(r["result_time"]),"failed",r["transaction_id"])
                             for r in table("results") if r["status"]=="failed"]
    updates.sort(reverse=True)
    first = warm(worker,monitor,source,updates)
    # Schedule remaining outcomes by visibility time, never by payment time.
    client.zadd(worker.prefix+"feedback",{k+":"+ref:t for t,k,ref in updates})
    producer = KafkaProducer(bootstrap_servers=BROKER,api_version=(2,5,0),acks="all",max_block_ms=20000)
    if producer.partitions_for(topic)!={0}:
        raise RuntimeError("synthetic topic must be ordered")
    stop,ready = threading.Event(),threading.Event()
    from queue import Queue
    replies = Queue()

    def reader():
        try:
            consume(worker,BROKER,topic,stop,ready,replies.put)
        except Exception:
            logging.exception("shadow consumer stopped")
            replies.put(None)

    threading.Thread(target=reader,daemon=True).start()
    try:
        if not ready.wait(30):
            raise RuntimeError("Kafka unavailable")
        for entry in chain([first],source):
            payload = json.dumps(envelope(entry)).encode()
            producer.send(topic,value=payload).get(timeout=15)
            result = replies.get(timeout=20)
            if not isinstance(result,dict) or result["transaction_ref"]!=entry[0][1]:
                raise RuntimeError("unmatched Kafka observation")
            monitor.record(entry,result["baseline"],result["score"])
            monitor.publish("live")
            time.sleep(.095)
        worker.drain(2_000_000_000)
        monitor.advance(2_000_000_000)
        monitor.publish("complete")
    finally:
        stop.set()
        producer.close(timeout=3)


def run():
    global snapshot
    try:
        replay()
    except Exception:
        logging.exception("Synthetic replay stopped")
        snapshot = dict(snapshot,phase="error")


@app.get("/shadow")
@app.get("/")
def dashboard():
    return FileResponse(DIST/"index.html")


@app.get("/shadow/feed")
def feed():
    async def stream():
        import asyncio
        while True:
            yield "data: "+json.dumps(snapshot)+"\n\n"
            await asyncio.sleep(.5)
    return StreamingResponse(stream(),media_type="text/event-stream",headers={"Cache-Control":"no-store"})


if __name__=="__main__":
    if os.getenv("UPI_SHADOW_ENABLED")!="1":
        raise SystemExit("Local shadow mode disabled")
    import uvicorn
    threading.Thread(target=run,daemon=True).start()
    uvicorn.run(app,host="127.0.0.1",port=8771,access_log=False)
