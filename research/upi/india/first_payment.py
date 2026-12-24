"""Train first-payment XGBoost variants. No access to May/June scores for selection."""
from train import HERE, OUT, ROOT, D, load, predict, raw, odds
from evaluate import evaluate
import numpy as np
import pandas as pd
import joblib
import json
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits

DEST = OUT / "first_payment"
REPORTS = ["prior_confirmed_payers","confirmed_share"]


def first(l):
    return l.is_fraud.eq(1) & ~l.incident_id.duplicated()


def build():
    f,e,l,m = load()
    x = f[D].astype(float).copy()
    keys = pd.read_csv(ROOT/"events.csv",index_col=0,usecols=["transaction_id","recipient_id","device_id"])
    assert keys.index.equals(f.index)
    cat = pd.read_csv(ROOT/"recipients.csv",index_col=0).category
    r = keys.recipient_id
    u = e.customer_id
    time = pd.to_datetime(e.event_time).astype("int64")//10**9
    # Elapsed-time search within recipients. Left boundaries exclude simultaneous requests.
    axis = r.to_numpy(dtype=np.int64)*40000000 + (time-time.min()).to_numpy()
    assert time.max()-time.min()<40000000
    def earlier(times):
        ordered = np.sort(times)
        return np.searchsorted(ordered,axis)-np.searchsorted(ordered,r.to_numpy(dtype=np.int64)*40000000)
    fresh = f.new_recipient.to_numpy(dtype=bool)
    unique = earlier(axis[fresh])
    total = earlier(axis)
    exposure = ((time-time.min())/86400+7).to_numpy()
    x["distinct_payers"] = unique
    x["payer_acquisition_rate"] = unique/exposure
    x["new_payer_share"] = (unique+1)/(total+2)
    x["repeat_history"] = total-unique
    x["device_share"] = (f.device_count+0.1)/(f.prior_count+1)
    x["device_gap"] = time.groupby([u,keys.device_id]).diff().fillna(-1)
    x["pair_gap"] = time.groupby([u,r]).diff().fillna(-1)
    x["same_last_recipient"] = r.eq(r.groupby(u).shift()).astype(int)
    x["same_last_device"] = keys.device_id.eq(keys.device_id.groupby(u).shift()).astype(int)
    # Normalise amounts against prior payer/category and recipient distributions.
    logamt = np.log(f.amount_paise)
    category = r.map(cat)
    x = x.join(pd.get_dummies(category,prefix="cat",dtype=float))
    for name,by in [("category",category),("payer",u),("payer_type",[u,f.merchant]),("payee",r)]:
        # Aggregate preceding timestamps only, including tied requests as one batch.
        cols = by if isinstance(by,list) else [by]
        tmp = pd.DataFrame({str(i):k for i,k in enumerate(cols)})
        group = list(tmp.columns)
        tmp["t"] = time
        tmp["amount"] = logamt
        sums = tmp.groupby(group+["t"],sort=False).amount.agg(["sum","size"]).reset_index()
        prior = sums.groupby(group,sort=False)[["sum","size"]].cumsum()-sums[["sum","size"]]
        sums["avg"] = prior["sum"]/prior["size"].replace(0,np.nan)
        avg = tmp.merge(sums,on=group+["t"],how="left",validate="many_to_one").avg.to_numpy()
        x[name+"_deviation"] = (logamt-avg).fillna(0)
    # Event-driven report feed: each payer contributes only their earliest confirmed case
    # at this recipient. No current or future report can enter an earlier score.
    positive = l.is_fraud.eq(1)
    reports = (pd.to_datetime(l.label_available_at[positive]).astype("int64")//10**9)
    assert (reports>time[positive]).all()
    available = reports.groupby([r[positive],u[positive]]).min().reset_index()
    confirmed = earlier((available.recipient_id*40000000+available.label_available_at-time.min()).to_numpy())
    assert (confirmed<=unique).all() and (unique<=total).all()
    assert total.max()<10000 and confirmed.max()<=l.is_fraud.sum()
    groups = r.groupby(r).indices
    for i in np.random.default_rng(42).choice(len(x),300,replace=False):
        j = groups[r.iat[i]]
        assert unique[i]==u.iloc[j[time.to_numpy()[j]<time.iat[i]]].nunique()
        seen = j[(l.label_available_at.to_numpy()[j]<e.event_time.iat[i]) & positive.to_numpy()[j]]
        assert confirmed[i]==u.iloc[seen].nunique()
    x["prior_confirmed_payers"] = confirmed
    x["confirmed_share"] = confirmed/(unique+10)
    assert np.isfinite(x.to_numpy()).all()
    return x,e,l,m


def scorecard(l,p,cut):
    a = evaluate(l,p,cut)
    is_first = first(l).to_numpy()
    assert is_first.sum()==a["incidents"]
    a["first_hits"] = int((is_first & (p>=cut)).sum())
    a["first_recall"] = a["first_hits"]/a["incidents"]
    a["first_at_250"] = int(is_first[np.argsort(-p,kind="stable")[:250]].sum())
    a["first_gross_INR"] = l.gross_fraud_paise[is_first].sum()/100
    a["first_flagged_INR"] = l.gross_fraud_paise[is_first & (p>=cut)].sum()/100
    return a


def train():
    DEST.mkdir(exist_ok=True)
    x,e,l,m = build()
    x.to_pickle(DEST/"offline_features.pkl")
    y = l.is_fraud.to_numpy()
    first_mask = first(l).to_numpy()
    rows = {}
    for feed in [False,True]:
        cols = list(x) if feed else list(x.drop(columns=REPORTS))
        a = x[cols].to_numpy()
        for depth,weight in [(3,1),(4,2),(5,3),(4,5)]:
            name = f"{'reports' if feed else 'history'}_d{depth}_w{weight}"
            model = XGBClassifier(n_estimators=170,max_depth=depth,learning_rate=.05,min_child_weight=4,
                                  reg_lambda=3,subsample=.9,colsample_bytree=.85,n_jobs=2,random_state=42)
            fit = m["fit"]
            model.fit(a[fit],y[fit],sample_weight=np.where(first_mask[fit],weight,1))
            cal = LogisticRegression(C=10).fit(odds(raw(model,a[m["cal"]])),y[m["cal"]])
            bundle = dict(model=model,features=cols,calibrator=cal)
            p = predict(bundle,a[m["select"]])
            neg = np.sort(p[y[m["select"]]==0])[::-1]
            cut = np.nextafter(neg[int(len(neg)*.0035)],np.inf)
            bundle["threshold"] = cut
            joblib.dump(bundle,DEST/(name+".joblib"))
            check = joblib.load(DEST/(name+".joblib"))
            np.testing.assert_allclose(p,predict(check,a[m["select"]]))
            row = scorecard(l[m["select"]],p,cut)
            rows[name] = row
            print(name,row["first_hits"],row["TP"],row["FP"],round(row["value_recall"],3),flush=True)
    # Equal cost per caught attempt plus an extra credit for the first payment.
    winner = max(rows,key=lambda k:(rows[k]["first_hits"]+rows[k]["TP"],rows[k]["AP"]))
    (HERE/"first_selection.json").write_text(json.dumps(dict(winner=winner,validation=rows),indent=2)+"\n")
    print(winner,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        train()
