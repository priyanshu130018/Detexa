"""Run from project root with backend/.venv/Scripts/python.exe research/upi/compare.py."""
import os
import sys
import json
import warnings
from pathlib import Path
from time import perf_counter_ns
from importlib.metadata import version

here = Path(__file__).resolve().parent
data = here.parents[1] / "backend/data"
sys.path.insert(0, str(data / "upi_libs"))
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score as ap, roc_auc_score, brier_score_loss, precision_recall_curve, auc, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import expit, logit
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMClassifier")
out = data / "processed/upi_benchmark/comparison"
out.mkdir(parents=True, exist_ok=True)
packages = ["numpy","pandas","scikit-learn","xgboost","lightgbm","catboost","scipy","joblib"]
(here/"comparison-requirements.txt").write_text("".join(f"{p}=={version(p)}\n" for p in packages))
d = pd.concat([pd.read_csv(out.parent/f"upi_{s}.csv",parse_dates=["transaction_time"]) for s in ["train","test"]]).sort_values("transaction_time").reset_index(drop=True)
assert len(d)==100150 and d.transaction_time.is_unique and d.transaction_id.is_unique
assert d.payment_channel.eq("upi").all()
month = d.transaction_time.dt.month.to_numpy()
y = d.is_fraud.to_numpy()
test = month>=10
assert test.sum()==25042 and y[test].sum()==468
base = pd.get_dummies(d[["transaction_amount","is_international","device_type"]],dtype=float)
g = d.groupby("customer_id")
history = pd.DataFrame(index=d.index)
n = g.cumcount()
history["prior_count"] = n
history["prior_mean"] = (g.transaction_amount.cumsum()-d.transaction_amount).div(n.replace(0,np.nan)).fillna(0)
history["hours_since"] = g.transaction_time.diff().dt.total_seconds().div(3600).fillna(-1)
history["merchant_prior_count"] = d.groupby("merchant_id").cumcount()
history["pair_prior_count"] = d.groupby(["customer_id","merchant_id"]).cumcount()
for hours in [1,24,720]:
    roll = d.set_index("transaction_time").groupby("customer_id").transaction_amount.rolling(f"{hours}h", closed="left").count()
    history[f"prior_{hours}h"] = roll.droplevel(0).reindex(d.transaction_time).fillna(0).to_numpy()
assert (history.prior_24h>0).sum()==666 and (history.pair_prior_count>0).sum()==9
synthetic = d[["account_age_days","merchant_risk_score","ip_risk_score","txn_count_1h","txn_count_24h","failed_txn_count_24h","geo_distance_from_last_txn","amount_deviation_from_user_mean"]]
sets = {"A":base,"B":base.join(history),"C":base.join(synthetic)}
models = {
    "Logistic":lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
    "XGBoost":lambda:XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.06,min_child_weight=8,n_jobs=1,random_state=42),
    "LightGBM":lambda:LGBMClassifier(n_estimators=100,num_leaves=15,min_child_samples=100,learning_rate=.06,n_jobs=1,random_state=42,verbosity=-1),
    "CatBoost":lambda:CatBoostClassifier(iterations=100,depth=5,learning_rate=.06,thread_count=1,random_seed=42,verbose=False,allow_writing_files=False)
}


def scores(model, x):
    opts = {"thread_count":1} if isinstance(model,CatBoostClassifier) else {}
    return model.predict_proba(x,**opts)[:,1].astype(float)


def logits(p):
    return logit(np.clip(p,1e-8,1-1e-8)).reshape(-1,1)


def metrics(t,p,cut):
    flag = p>=cut
    tp = int(t[flag].sum())
    fp = int(flag.sum()-tp)
    precision = tp/max(1,tp+fp)
    recall = tp/t.sum()
    order = np.argsort(-p,kind="stable")
    k = len(t)//100
    fpr,tpr,_ = roc_curve(t,p)
    pr,re,_ = precision_recall_curve(t,p)
    ece = sum(abs(t[i].sum()-p[i].sum()) for i in np.array_split(order,10))/len(t)
    return dict(rows=len(t),frauds=int(t.sum()),AP=ap(t,p),PR_AUC=auc(re,pr),ROC=roc_auc_score(t,p),
                TP=tp,FP=fp,FN=int(t.sum()-tp),TN=int(len(t)-t.sum()-fp),precision=precision,recall=recall,
                F1=2*tp/(t.sum()+tp+fp),FPR=fp/(len(t)-t.sum()),top_k=k,precision_at_k=t[order[:k]].mean(),
                recall_at_k=t[order[:k]].sum()/t.sum(),Brier=brier_score_loss(t,p),ECE=ece,
                **{f"recall_at_{r}pct_FPR":tpr[fpr<=r/100].max() for r in [.1,.5,1]})


results = {}
predictions = d.loc[test,["transaction_id","customer_id","is_fraud"]].copy()
new = ~d.customer_id[test].isin(d.customer_id[~test]).to_numpy()
segments = {"new":new,"seen":~new,**{str(m):month[test]==m for m in [10,11,12]}}

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for group,frame in sets.items():
            assert not set(frame) & {"is_fraud","post_auth_risk_score","transaction_id","customer_id","merchant_id"}
            x = frame.to_numpy(dtype=float)
            for name,make in models.items():
                run = group+"_"+name
                valid = {}
                for m in [7,8,9]:
                    model = make().fit(x[month<m],y[month<m])
                    valid[str(m)] = ap(y[month==m],scores(model,x[month==m]))
                # Freeze August-end estimator. Use early September for calibration and late September for policy.
                cal = (month==9)&(d.transaction_time.dt.day.to_numpy()<=15)
                policy = (month==9)&~cal
                lr = LogisticRegression(C=10).fit(logits(scores(model,x[cal])),y[cal])
                slope,intercept = float(lr.coef_[0,0]),float(lr.intercept_[0])
                def predict(arr):
                    return expit(slope*logits(scores(model,arr)).ravel()+intercept)
                pv = predict(x[policy])
                negatives = np.sort(pv[y[policy]==0])[::-1]
                cut = np.nextafter(negatives[int(.005*len(negatives))],np.inf)
                xt = x[test]
                p = predict(xt)
                predictions[run] = p
                timings = []
                for row in xt[:350]:
                    start = perf_counter_ns()
                    predict(row[None,:])
                    timings.append((perf_counter_ns()-start)/1e6)
                record = dict(features=list(frame),validation_AP=valid,mean_validation_AP=np.mean(list(valid.values())),
                              threshold=cut,slope=slope,intercept=intercept,policy=metrics(y[policy],pv,cut),
                              test=metrics(y[test],p,cut),raw_Brier=brier_score_loss(y[test],scores(model,xt)),
                              latency_ms=np.percentile(timings[50:],[50,95,99]).tolist(),
                              segments={k:metrics(y[test][mask],p[mask],cut) for k,mask in segments.items()})
                joblib.dump(dict(model=model,calibrator=lr,threshold=cut,features=list(frame)),out/f"{run}.joblib")
                results[run] = record
                print(run,round(record["test"]["AP"],5),flush=True)
    predictions.to_csv(out/"scores.csv",index=False)
    (here/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
