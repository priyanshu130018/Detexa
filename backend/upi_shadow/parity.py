"""Full V1 event replay against Redis. Use an isolated disposable Redis only."""
import argparse
import hashlib
import json
import time
import uuid
import pandas as pd
import numpy as np
import redis
from .engine import Ensemble, FIELDS, HERE, MODEL, State, vector


def replay(url,limit):
    root = MODEL.parents[2]
    cache = MODEL.parent/"rolling.pkl"
    with cache.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    if digest != "20d045bc5512bd79cf3704e75d11494409fb886ca9018ead004c3675cc4b7192":
        raise ValueError("unexpected V1 training cache")
    x = pd.read_pickle(cache)[FIELDS]
    model = Ensemble()
    state = State(redis.Redis.from_url(url,decode_responses=True),"test-"+uuid.uuid4().hex)
    e = pd.read_csv(root/"events.csv",index_col=0).iloc[:limit]
    assert x.index[:len(e)].equals(e.index)
    results = pd.read_csv(root/"results.csv",index_col=0).loc[e.index]
    labels = pd.read_csv(root/"labels.csv",index_col=0).loc[e.index]
    c = pd.read_csv(root/"customers.csv",index_col=0)
    r = pd.read_csv(root/"recipients.csv",index_col=0)
    dt = pd.to_datetime(e.event_time)
    opened = pd.to_datetime(e.customer_id.map(c.opened_date)).dt.tz_localize("Asia/Kolkata")
    def seconds(col):
        return pd.to_datetime(col).astype("int64").to_numpy()//10**9
    events = list(zip(e.index,seconds(e.event_time).tolist(),e.customer_id,e.recipient_id,e.device_id,
                      e.recipient_id.map(r.category),e.amount_paise,e.payment_type,e.initiation,
                      dt.dt.hour,dt.dt.weekday>=5,(dt-opened).dt.days))
    updates = []
    for kind,dates in [("failed",results.result_time[results.status=="failed"]),
                       ("confirmed",labels.label_available_at[labels.is_fraud==1])]:
        updates.extend(zip(seconds(dates).tolist(),[kind]*len(dates),dates.index))
    updates.sort(reverse=True)
    start = time.monotonic()
    worst = np.zeros(54)
    maxscore = 0
    disagree = 0
    maxraw = 0
    for offset in range(0,len(e),2000):
        batch = events[offset:offset+2000]
        pipe = state.client.pipeline(transaction=False)
        payments = []
        for row in batch:
            while updates and updates[-1][0]<row[1]:
                t,k,i = updates.pop()
                state.apply((k,i,t),pipe)
            args = ("payment",*row[:8])
            payments.append((len(pipe),args,row[8:]))
            state.apply(args,pipe)
        states = pipe.execute()
        assert all(isinstance(s,list) or s=="recorded" for s in states)
        actual = np.array([vector(a,c,states[i]) for i,a,c in payments],dtype=float)
        expected = x.iloc[offset:offset+len(batch)].to_numpy(dtype=float)
        worst = np.maximum(worst,np.abs(actual-expected).max(axis=0))
        if not np.allclose(actual,expected,rtol=1e-9,atol=1e-9):
            raise AssertionError((offset,dict(zip(FIELDS,worst))))
        p = model.score(actual)
        ref = model.score(expected)
        maxscore = max(maxscore,float(abs(p-ref).max()))
        disagree += int(((p>=model.b["threshold"])!=(ref>=model.b["threshold"])).sum())
        for member,idx in model.b["members"]:
            maxraw = max(maxraw,float(abs(member.predict_proba(actual[:,idx])-member.predict_proba(expected[:,idx])).max()))
        if offset%50000==0:
            print(offset+len(batch),round(time.monotonic()-start,1),maxscore,disagree)
    report = dict(rows=len(e),threshold_disagreements=disagree,max_probability_delta=maxscore,
                  max_member_delta=maxraw,absolute_error=dict(zip(FIELDS,worst)))
    print(len(e),maxscore,disagree,maxraw)
    if not limit:
        (HERE/"parity.json").write_text(json.dumps(report,indent=2)+"\n")
    assert disagree==0 and maxscore<1e-7 and maxraw<1e-7


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--redis",required=True)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    replay(args.redis,args.limit)
