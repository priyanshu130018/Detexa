"""Score frozen policies. Rank by validation AP first, then INR captured."""
from train import HERE, OUT, SETS, MODELS, load, predict, raw
from time import perf_counter_ns
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score, precision_recall_curve, auc, roc_curve
from threadpoolctl import threadpool_limits


def evaluate(df,p,threshold):
    y = df.is_fraud.to_numpy()
    v = df.gross_fraud_paise.to_numpy()
    flag = p>=threshold
    tp = int(y[flag].sum())
    fp = int(flag.sum()-tp)
    pos = int(y.sum())
    neg = len(y)-pos
    prec,rec,_ = precision_recall_curve(y,p)
    fpr,tpr,_ = roc_curve(y,p,drop_intermediate=False)
    order = np.argsort(-p,kind="stable")
    top = order[:250]
    ece = sum(abs(y[i].sum()-p[i].sum()) for i in np.array_split(order,10))/len(y)
    ids = df.incident_id.to_numpy()
    incidents = np.unique(ids[y==1]).size
    caught = np.unique(ids[flag & (y==1)]).size
    categories = {}
    for k in df.scenario.unique():
        if k=="ordinary":
            continue
        mask = df.scenario.to_numpy()==k
        categories[k] = dict(total=int(mask.sum()),caught=int(flag[mask].sum()),recall=flag[mask].mean(),
                             gross=v[mask].sum()/100,captured=v[mask&flag].sum()/100)
    return dict(rows=len(y),fraud=pos,TP=tp,FP=fp,TN=neg-fp,FN=pos-tp,precision=tp/max(1,tp+fp),
                recall=tp/pos,F1=2*tp/(pos+tp+fp),FPR=fp/neg,FP100k=fp/neg*100000,
                AP=ap(y,p),PR_AUC=auc(rec,prec),ROC=roc_auc_score(y,p),Brier=np.mean((p-y)**2),ECE=ece,
                total_INR=v.sum()/100,flagged_INR=v[flag].sum()/100,value_recall=v[flag].sum()/v.sum(),
                incidents=incidents,detected=caught,incident_recall=caught/incidents,scenario=categories,
                P250=y[top].mean(),R250=y[top].sum()/pos,INR250=v[top].sum()/100,
                **{f"recall_{r}pct":tpr[fpr<=r/100].max() for r in [.1,.5,1]})


def run():
    f,e,l,m = load()
    results = {}
    for group,cols in SETS.items():
        xt = f.loc[m["June"],cols].to_numpy(dtype=float)
        for name in MODELS:
            key = group+"_"+name
            b = joblib.load(OUT/(key+".joblib"))
            p = np.load(OUT/(key+".npy"))
            assert cols==b["features"] and np.isfinite(p).all()
            np.testing.assert_allclose(p[m["June"]],predict(b,xt),rtol=1e-8)
            item = {k:evaluate(l[mask],p[mask],b["threshold"]) for k,mask in m.items() if k in ["select","May","June"]}
            times = []
            for row in xt[:350]:
                t = perf_counter_ns()
                predict(b,row[None,:])
                times.append((perf_counter_ns()-t)/1e6)
            item.update(features=cols,threshold=b["threshold"],ms=np.percentile(times[50:],[50,95,99]).tolist(),
                        raw_Brier=np.mean((raw(b["model"],xt)-l.is_fraud[m["June"]].to_numpy())**2))
            results[key] = item
            print(key,round(item["select"]["AP"],5),round(item["June"]["AP"],5),flush=True)
    (HERE/"metrics.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
