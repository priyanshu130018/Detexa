"""Paired out-of-time comparison, with a customer-cluster bootstrap."""
from first_payment import first, scorecard, DEST, HERE, OUT, ROOT, load, predict, raw
import numpy as np
import pandas as pd
import json
import joblib
from time import perf_counter_ns
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score

import sys
from combine import risk
prefix = "combined" if "--combined" in sys.argv else "rolling" if "--rolling" in sys.argv else "first"
settings = json.loads((HERE/f"{prefix}_selection.json").read_text())
winner = settings["winner"]
f,e,l,m = load()
x = pd.read_pickle(DEST/("rolling.pkl" if prefix!="first" else "offline_features.pkl"))
pd.testing.assert_frame_equal(x[list(f)].astype(float),f.astype(float))
# Spot-check time visibility against raw recipient events, independently of feature generation.
r = pd.read_csv(ROOT/"events.csv",index_col=0,usecols=["transaction_id","recipient_id"]).recipient_id
groups = r.groupby(r).indices
times = e.event_time.to_numpy()
available = l.label_available_at.to_numpy()
payer = e.customer_id.to_numpy()
y = l.is_fraud.to_numpy()
rng = np.random.default_rng(42)
for i in rng.choice(len(x),2000,replace=False):
    j = groups[r.iat[i]]
    prior = j[times[j]<times[i]]
    visible = j[(available[j]<times[i]) & (y[j]==1)]
    assert len(np.unique(payer[prior]))==x.distinct_payers.iat[i]
    assert len(np.unique(payer[visible]))==x.prior_confirmed_payers.iat[i]
    if prefix!="first":
        since = (pd.Timestamp(times[i])-pd.Timedelta(days=30)).isoformat(sep=" ")
        recent = prior[times[prior]>=since]
        assert np.isclose(x.new_share_30d.iat[i],(1+f.new_recipient.iloc[recent].sum())/(2+len(recent)))
old = json.loads((HERE/"metrics.json").read_text())["D_XGBoost"]
test = m["June"]
z = l[test]
first_june = first(z).to_numpy()
results = {}
stats = []
for name,path in [("original",OUT/"D_XGBoost.joblib"),(winner,DEST/(winner+".joblib"))]:
    b = joblib.load(path)
    if "members" in b:
        predict = risk
    a = x[b["features"]].to_numpy(dtype=float)
    cut = b["threshold"]
    p = predict(b,a)
    if name=="original":
        np.testing.assert_allclose(p,np.load(OUT/"D_XGBoost.npy"),atol=1e-8)
    item = {k:scorecard(l[m[k]],p[m[k]],cut) for k in ["select","May","June"]}
    if name=="original":
        for k in ["AP","FP","TP","flagged_INR","first_hits"]:
            assert item["June"][k]==(10 if k=="first_hits" else old["June"][k])
    else:
        assert item["select"]==settings["validation"][winner]
    xt = np.ascontiguousarray(a[test])
    q = p[test]
    times_ms = []
    for row in xt[:350]:
        start = perf_counter_ns()
        predict(b,row[None,:])
        times_ms.append((perf_counter_ns()-start)/1e6)
    item.update(ms=np.percentile(times_ms[50:],[50,95,99]).tolist(),threshold=cut,
                raw_Brier=float(np.mean((raw(b["model"],xt)-y[test])**2)) if "model" in b else None,features=b["features"])
    results[name] = item
    hit = q>=cut
    print(name,item["June"],flush=True)
    stats.append(np.array([hit*first_june,hit*y[test],hit*(1-y[test]),hit*z.gross_fraud_paise.to_numpy()],dtype=float))
    np.save(DEST/(name+"_june.npy"),q)

ids = pd.factorize(payer[test])[0]
n = ids.max()+1
arr = np.stack([np.bincount(ids,weights=w) for w in [*(stats[1]-stats[0]),first_june,y[test],1-y[test],z.gross_fraud_paise.to_numpy()]])
samples = []
for _ in range(2000):
    v = arr@np.bincount(rng.integers(n,size=n),minlength=n)
    samples.append(100*v[:4]/v[4:])
ci = np.percentile(samples,[2.5,97.5],axis=0).T.tolist()
print(ci,flush=True)
importance = {}
for col in b["features"]:
    if prefix=="combined" and col not in ["prior_confirmed_payers","confirmed_share","prior_1h","new_payer_share","payer_acquisition_rate","device_share","pair_count","new_share_30d","amount_paise","same_last_recipient","recent_device_share","recipient_30d"]:
        continue
    idx = b["features"].index(col)
    tmp = xt.copy()
    tmp[:,idx] = rng.permutation(xt[:,idx])
    new = predict(b,tmp)
    importance[col] = dict(AP_loss=item["June"]["AP"]-average_precision_score(y[test],new),
                           first_hits_lost=item["June"]["first_hits"]-int(((new>=cut)&first_june).sum()))
(HERE/f"{prefix}_metrics.json").write_text(json.dumps(dict(results=results,paired_delta_pp=ci,shuffle=importance),indent=2,allow_nan=False)+"\n")
