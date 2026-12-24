"""Second pass: bounded buyer history, fit on the original training partition."""
from first_payment import DEST, ROOT, HERE, load, scorecard, first, raw, odds, predict, REPORTS
import joblib
import numpy as np
import pandas as pd
import json
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def rolling(x,e):
    r = pd.read_csv(ROOT/"events.csv",usecols=["recipient_id","transaction_id"],index_col=0).recipient_id
    t = pd.to_datetime(e.event_time).astype("int64")//10**9
    sec = (t-t.min()).to_numpy()
    # Padding between recipients exceeds stream span plus the largest history window.
    a = r.to_numpy(dtype=np.int64)*50000000+sec
    new = x.new_recipient.astype(bool).to_numpy()
    ordered = np.sort(a[new])
    for days in [30,60]:
        arrivals = np.searchsorted(ordered,a)-np.searchsorted(ordered,a-days*86400)
        exposure = np.minimum(days,sec/86400)
        x[f"acquisition_{days}d"] = arrivals/(exposure+2)
        if days==30:
            assert (arrivals<=x.recipient_30d).all()
            x["new_share_30d"] = (arrivals+1)/(x.recipient_30d+2)
            x["repeat_30d"] = x.recipient_30d-arrivals
    # Payer count independent of whether the same merchants have been seen before.
    u = e.customer_id
    pair_gap = x.pair_gap
    recent = (pair_gap<0)|(pair_gap>30*86400)
    s = np.sort(a[recent])
    x["infrequent_30d"] = (np.searchsorted(s,a)-np.searchsorted(s,a-30*86400))/(x.recipient_30d+1)
    # Device usage within 30 days
    device = pd.read_csv(ROOT/"events.csv",usecols=["device_id","transaction_id"],index_col=0).device_id
    axis = pd.factorize(pd.MultiIndex.from_arrays([u,device]))[0].astype(np.int64)*50000000+sec
    s = np.sort(axis)
    counts = np.searchsorted(s,axis)-np.searchsorted(s,axis-30*86400)
    assert (counts<=x.prior_30d).all()
    x["recent_device_share"] = (counts+.25)/(x.prior_30d+1)
    x["pair_recency"] = pair_gap.clip(upper=30*86400)
    x["outside_recent_pair"] = recent.astype(int)
    x["prior_report"] = (x.prior_confirmed_payers>0).astype(int)
    x["reports_per_exposure"] = x.prior_confirmed_payers/(x.distinct_payers+25)
    # Regularised recipient novelty, conditional on payer history.
    for k in [5,20]:
        mature = (x.prior_count>=k).to_numpy()
        keys = np.sort(a[mature & new])
        count = np.searchsorted(keys,a)-np.searchsorted(keys,a-30*86400)
        x[f"mature_new_{k}"] = count/(x.recipient_30d+2)
    return x


def run():
    f,e,l,m = load()
    x = rolling(pd.read_pickle(DEST/"offline_features.pkl"),e)
    x.to_pickle(DEST/"rolling.pkl")
    drop = ["device_count","prior_count","distinct_payers","repeat_history","pair_count","device_gap","pair_gap"]
    y = l.is_fraud.to_numpy()
    first_mask = first(l).to_numpy()
    rows = {}
    for feed in [False,True]:
        cols = list(x.drop(columns=drop+([] if feed else REPORTS+["prior_report","reports_per_exposure"])))
        a = np.ascontiguousarray(x[cols],dtype=np.float32)
        for depth,weight in [(3,1),(4,1.5),(3,2.5)]:
            name = f"rolling_{'reports' if feed else 'history'}_d{depth}_w{weight}"
            model = XGBClassifier(n_estimators=160,max_depth=depth,learning_rate=.07,min_child_weight=3,
                                  reg_lambda=2,subsample=.92,colsample_bytree=.85,n_jobs=2,random_state=42)
            fit = m["fit"]
            model.fit(a[fit],y[fit],sample_weight=np.where(first_mask[fit],weight,1))
            cal = LogisticRegression(C=10).fit(odds(raw(model,a[m["cal"]])),y[m["cal"]])
            bundle = dict(model=model,features=cols,calibrator=cal)
            p = predict(bundle,a[m["select"]])
            neg = np.sort(p[y[m["select"]]==0])[::-1]
            cut = np.nextafter(neg[int(len(neg)*.004)],np.inf)
            bundle["threshold"] = cut
            joblib.dump(bundle,DEST/(name+".joblib"))
            row = scorecard(l[m["select"]],p,cut)
            rows[name] = row
            print(name,row["first_hits"],row["TP"],row["FP"],round(row["value_recall"],3),flush=True)
    winner = max(rows,key=lambda k:(rows[k]["first_hits"]+rows[k]["TP"],rows[k]["AP"]))
    (HERE/"rolling_selection.json").write_text(json.dumps(dict(winner=winner,validation=rows),indent=2)+"\n")
    print(winner,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        run()
