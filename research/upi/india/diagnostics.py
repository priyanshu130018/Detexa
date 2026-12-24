"""Sensitivity analysis for the validation winner and incident-level uncertainty."""
from train import HERE, OUT, load, predict
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.metrics import average_precision_score as ap

runs = json.loads((HERE/"metrics.json").read_text())
key = max(runs,key=lambda k:runs[k]["select"]["AP"])
f,e,l,m = load()
mask = m["June"]
b = joblib.load(OUT/(key+".joblib"))
x = f.loc[mask,b["features"]].to_numpy(dtype=float)
y = l.is_fraud[mask].to_numpy()
p = np.load(OUT/(key+".npy"))[mask]
loss = {}
with threadpool_limits(limits=1):
    for i,col in enumerate(b["features"]):
        rng = np.random.default_rng(72)
        tmp = x.copy()
        changes = []
        for _ in range(5):
            tmp[:,i] = rng.permutation(x[:,i])
            changes.append(ap(y,p)-ap(y,predict(b,tmp)))
        loss[col] = float(np.mean(changes))
print(sorted(loss.items(),key=lambda a:-a[1])[:9],flush=True)
# Resample payers with replacement, preserving incident and within-payer dependence.
cid = pd.factorize(e.customer_id[mask])[0]
n = cid.max()+1
v = l.gross_fraud_paise[mask].to_numpy()
hit = p>=b["threshold"]
a = np.stack([np.bincount(cid,weights=w) for w in [y,y*hit,v,v*hit]])
samples = []
rng = np.random.default_rng(81)
for _ in range(1000):
    count,tp,value,flagged = a@np.bincount(rng.integers(n,size=n),minlength=n)
    samples.append([tp/count,flagged/value])
intervals = np.percentile(samples,[2.5,97.5],axis=0).T.tolist()
inc = l.loc[mask & l.is_fraud.eq(1),["incident_id","gross_fraud_paise"]].copy()
inc["hit"] = hit[y==1]
first = inc.drop_duplicates("incident_id")
diag = dict(model=key,AP_loss=loss,intervals=intervals,first_hits=int(first.hit.sum()),incidents=len(first))
print(intervals,diag["first_hits"],len(first))
(HERE/"diagnostics.json").write_text(json.dumps(diag,indent=2)+"\n")
