"""Run separately from the authoritative Kafka worker. No primary writes."""
import json
import os
from time import monotonic
import redis
from kafka import KafkaConsumer
from .engine import State, Ensemble, parse, token, timestamp, vector, SHA256



def enqueue_feedback(state,kind,transaction_ref,available_at):
    """Trusted result/investigation service only. Never read these from payment metadata."""
    if kind not in {"failed","confirmed"}:
        raise ValueError("unsupported feedback")
    member = kind+":"+token(transaction_ref)
    return state.client.zadd(state.prefix+"feedback",{member:int(timestamp(available_at).timestamp())},nx=True)


class Shadow:
    def __init__(self,client,scope):
        self.state = State(client,scope)
        self.model = Ensemble()
        self.client = client
        self.prefix = self.state.prefix

    def observe(self,row):
        """Additional shadow-only measurements, never an authoritative verdict."""
        return {}

    def drain(self,t):
        inbox = self.prefix+"feedback"
        for member,available in self.client.zrangebyscore(inbox,"-inf","("+str(t),withscores=True):
            kind,ref = member.split(":",1)
            if kind not in {"failed","confirmed"}:
                raise ValueError("invalid feedback")
            status = self.state.apply((kind,token(ref),int(available)))
            if status not in {"recorded","duplicate"}:
                raise RuntimeError("shadow feedback requires ordered replay: "+status)
            self.client.zrem(inbox,member)

    def process(self,event):
        try:
            args,ctx = parse(event)
        except (ValueError,KeyError,ArithmeticError,AttributeError,TypeError,OverflowError):
            return "unsupported"
        self.drain(args[2])
        state = self.state.apply(args)
        if isinstance(state,str):
            return state
        row = vector(args,ctx,state)
        probability = float(self.model.score([row])[0])
        result = dict(transaction_ref=args[1],score=probability,model=SHA256,
                      event_time=args[2],above_threshold=int(probability>=self.model.b["threshold"]))
        result.update(self.observe(row))
        with self.client.pipeline() as pipe:
            pipe.xadd(self.prefix+"scores",result,maxlen=100000)
            pipe.delete(self.prefix+"pending",self.prefix+"vector")
            pipe.execute()
        return result


def consume(worker,bootstrap,topic,stop=None,ready=None,on_done=None):
    consumer = KafkaConsumer(topic,bootstrap_servers=bootstrap.split(","),
                             group_id=worker.prefix+"observer",enable_auto_commit=False,
                             auto_offset_reset="earliest",api_version=(2,5,0),
                             fetch_max_wait_ms=20,max_poll_records=50)
    last_commit = monotonic()
    dirty = False
    try:
        while stop is None or not stop.is_set():
            records = consumer.poll(timeout_ms=100)
            if not consumer.assignment():
                continue
            if len(consumer.partitions_for_topic(topic) or [])!=1:
                raise RuntimeError("Use an ordered single-partition mirror of the raw event topic")
            if ready is not None:
                ready.set()
            for batch in records.values():
                for msg in batch:
                    try:
                        event = json.loads(msg.value)
                    except (ValueError,TypeError):
                        event = None
                    result = worker.process(event)
                    if isinstance(result,str):
                        worker.client.hincrby(worker.prefix+"skips",result,1)
                    if on_done is not None:
                        on_done(result)
            dirty = dirty or bool(records)
            if dirty and monotonic()-last_commit>=1:
                consumer.commit()
                last_commit = monotonic()
                dirty = False
        if dirty:
            consumer.commit()
    finally:
        consumer.close(autocommit=False)


if __name__=="__main__":
    if os.getenv("UPI_SHADOW_ENABLED")!="1":
        raise SystemExit("UPI shadow disabled")
    client = redis.Redis.from_url(os.environ["UPI_SHADOW_REDIS_URL"],decode_responses=True,
                                  socket_timeout=3,socket_connect_timeout=3)
    consume(Shadow(client,os.environ["UPI_SHADOW_SCOPE"]),os.environ["UPI_SHADOW_BROKERS"],
            os.getenv("UPI_SHADOW_TOPIC","detexa.transactions.raw"))
