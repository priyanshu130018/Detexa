"""Recover a stopped local V1 June stream from its captured rows and live Redis state."""
import csv
import json
import logging
from itertools import islice
from pathlib import Path
import threading
from uuid import uuid4
import redis
import uvicorn
from kafka import KafkaProducer,KafkaConsumer,TopicPartition
from . import local
from .june import OUT
from .engine import SHA256,token


def resume(scope):
    db = redis.Redis(host="127.0.0.1",port=16475,decode_responses=True,socket_timeout=20)
    worker = local.Observer(db,scope)
    monitor = local.Monitor(worker.thresholds)
    monitor.dates = [v for v in monitor.dates if int(v[2])>=495216]
    source = islice(local.requests(),495215,None)
    path = OUT/(scope+"-june.csv")
    latest = db.xrevrange(worker.prefix+"scores",count=1)[0]
    with path.open() as f:
        for key,ref,t,a,b,flag,digest in csv.reader(f):
            entry = next(source)
            assert entry[0][1:3]==(ref,int(t)) and digest==SHA256
            monitor.record(entry,float(a),float(b))
    assert latest[0]==key and latest[1]["transaction_ref"]==ref
    assert db.hlen(worker.prefix+"tx")==int(ref) and not db.exists(worker.prefix+"pending")
    topic = "detexa.synthetic.upi.recovery."+uuid4().hex
    broker = dict(bootstrap_servers=local.BROKER,api_version=(2,5,0))
    producer = KafkaProducer(**broker,acks="all",max_block_ms=60000,max_in_flight_requests_per_connection=1)
    consumer = KafkaConsumer(**broker,enable_auto_commit=False,group_id=None,consumer_timeout_ms=60000)
    try:
        assert producer.partitions_for(topic)=={0}
        partition = TopicPartition(topic,0)
        consumer.assign([partition])
        consumer.seek(partition,0)
        while batch:=list(islice(source,100)):
            futures = [producer.send(topic,value=json.dumps(local.envelope(row)).encode()) for row in batch]
            for row,future in zip(batch,futures):
                receipt = future.get(timeout=60)
                msg = next(consumer)
                assert msg.offset==receipt.offset
                result = worker.process(json.loads(msg.value))
                assert result["transaction_ref"]==row[0][1]
                monitor.record(row,result["baseline"],result["score"])
            monitor.publish("live")
            local.snapshot["june_only"] = True
            if monitor.count%5000<100:
                print(monitor.count,flush=True)
        worker.drain(2_000_000_000)
        monitor.advance(2_000_000_000)
        assert monitor.mature==monitor.count==104785 and monitor.confirmed==294
        assert db.zcard(worker.prefix+"feedback")==0 and db.scard(worker.prefix+"seen:confirmed")==1687
        with path.open("a",newline="") as f:
            writer = csv.writer(f)
            while rows:=db.xrange(worker.prefix+"scores",min="("+key,count=2000):
                for key,item in rows:
                    assert int(item["transaction_ref"])==int(ref)+1
                    ref=item["transaction_ref"]
                    writer.writerow([key,ref,item["event_time"],item["baseline"],item["score"],item["above_threshold"],item["model"]])
        assert int(ref)==600000
        monitor.publish("complete")
        local.snapshot.update(june_only=True,score_file=path.name,rows_captured=monitor.count,feedback_pending=0)
        (OUT/"june_final.json").write_text(json.dumps(local.snapshot,indent=2))
        print("Complete",monitor.count,flush=True)
    finally:
        consumer.close(autocommit=False)
        producer.close(timeout=5)


def run(scope):
    try:
        resume(scope)
    except Exception:
        logging.exception("Recovery failed")
        local.snapshot = dict(local.snapshot,phase="error")


if __name__=="__main__":
    import sys
    scope = token(sys.argv[1])
    assert scope.startswith("demo-")
    threading.Thread(target=run,args=(scope,),daemon=True).start()
    uvicorn.run(local.app,host="127.0.0.1",port=8771,access_log=False)
