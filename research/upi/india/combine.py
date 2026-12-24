"""Combine three frozen XGBoost logits using the March calibration period."""
from first_payment import DEST, HERE, OUT, load, scorecard, raw, odds
import joblib
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

def inputs(b,x):
    z = [odds(raw(model,x[:,idx])).ravel() for model,idx in b["members"]]
    if b["feed"]:
        z.extend([np.log1p(x[:, -2]),np.log1p(100*x[:, -1])])
    return np.column_stack(z)


def risk(b,x):
    return b["calibrator"].predict_proba(inputs(b,x))[:,1]


def run():
    f,e,l,m = load()
    x = pd.read_pickle(DEST/"rolling.pkl")
    paths = [OUT/"D_XGBoost.joblib"]
    for prefix in ["first","rolling"]:
        paths.append(DEST/(json.loads((HERE/(prefix+"_selection.json")).read_text())["winner"]+".joblib"))
    parts = [joblib.load(path) for path in paths]
    features = list(dict.fromkeys(k for a in parts for k in a["features"]))
    members = [(a["model"],[features.index(k) for k in a["features"]]) for a in parts]
    rows = {}
    for feed in [False,True]:
        cols = features+(["prior_confirmed_payers","confirmed_share"] if feed else [])
        bundle = dict(features=cols,members=members,feed=feed)
        a = x[cols].to_numpy()
        z = inputs(bundle,a[m["cal"]])
        cal = LogisticRegression(C=1).fit(z,l.is_fraud[m["cal"]])
        bundle["calibrator"] = cal
        p = risk(bundle,a[m["select"]])
        neg = np.sort(p[l.is_fraud[m["select"]].to_numpy()==0])[::-1]
        cut = np.nextafter(neg[int(len(neg)*.0045)],np.inf)
        bundle["threshold"] = cut
        name = "combined_reports" if feed else "combined_history"
        joblib.dump(bundle,DEST/(name+".joblib"))
        row = scorecard(l[m["select"]],p,cut)
        rows[name] = row
        print(name,cal.coef_,row["first_hits"],row["TP"],row["FP"],row["AP"],flush=True)
    winner = max(rows,key=lambda k:(rows[k]["first_hits"]+rows[k]["TP"],rows[k]["AP"]))
    (HERE/"combined_selection.json").write_text(json.dumps(dict(winner=winner,validation=rows),indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
