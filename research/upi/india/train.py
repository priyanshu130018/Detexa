"""V1 research comparison. Never updates Detexa serving artifacts."""
import hashlib
import os
import sys
import warnings
import json
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "backend/data"
ROOT = DATA / "synthetic/india_upi_v1"
OUT = ROOT / "comparison"
sys.path.insert(0, str(DATA/"upi_libs"))
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import logit
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMClassifier")

A = "amount_paise merchant qr intent hour_ist weekend account_age_days".split()
B = A + "prior_count prior_1h prior_24h prior_30d known_failures_24h prior_mean_paise amount_to_prior_mean seconds_since_prior cold_start".split()
C = B + "pair_count new_recipient recipient_24h recipient_30d".split()
D = C + ["device_count","unfamiliar_device"]
E = [k for k in D if k not in {"prior_count","device_count","pair_count","recipient_30d"}]
SETS = dict(A=A,B=B,C=C,D=D,E=E)
MODELS = {
    "Logistic":lambda:make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)),
    "XGBoost":lambda:XGBClassifier(n_estimators=120,max_depth=4,learning_rate=.06,min_child_weight=6,n_jobs=2,random_state=42),
    "LightGBM":lambda:LGBMClassifier(n_estimators=120,num_leaves=15,min_child_samples=100,learning_rate=.06,n_jobs=2,random_state=42,verbosity=-1),
    "CatBoost":lambda:CatBoostClassifier(iterations=120,depth=5,learning_rate=.06,thread_count=2,random_seed=42,verbose=False,allow_writing_files=False)
}


def load():
    for file,digest in json.loads((HERE/"manifest.json").read_text())["sha256"].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest
    f = pd.read_csv(ROOT/"features.csv",index_col=0)
    e = pd.read_csv(ROOT/"events.csv",usecols=["transaction_id","event_time","customer_id"],index_col=0)
    l = pd.read_csv(ROOT/"labels.csv",index_col=0)
    assert e.index.equals(f.index) and e.index.equals(l.index) and e.index.is_unique
    assert set(f)==set(D) and len(f)==600000
    date = e.event_time.str[:10]
    masks = {"fit":date<"2025-03-01","cal":date.between("2025-03-01","2025-03-20"),
             "select":date.between("2025-03-21","2025-04-16"),"May":date.str.startswith("2025-05"),
             "June":date.str.startswith("2025-06")}
    used = masks["fit"]|masks["cal"]|masks["select"]
    assert l.label_available_at[used].max()<"2025-06-01"
    assert pd.Series(np.select(list(masks.values()),list(masks),default="gap"),index=l.index)[l.is_fraud==1].groupby(l.incident_id).nunique().max()==1
    print({k:(int(m.sum()),int(l.is_fraud[m].sum())) for k,m in masks.items()},flush=True)
    return f,e,l,masks


def raw(model,x):
    opts = {"thread_count":1} if isinstance(model,CatBoostClassifier) else {}
    return model.predict_proba(x,**opts)[:,1].astype(float)


def odds(p):
    return logit(np.clip(p,1e-10,1-1e-10)).reshape(-1,1)


def predict(bundle,x):
    return bundle["calibrator"].predict_proba(odds(raw(bundle["model"],x)))[:,1]


def train():
    OUT.mkdir(exist_ok=True)
    f,e,l,m = load()
    y = l.is_fraud.to_numpy()
    for group,cols in SETS.items():
        x = f[cols].to_numpy(dtype=float)
        for name,init in MODELS.items():
            run = group+"_"+name
            model = init().fit(x[m["fit"]],y[m["fit"]])
            cal = LogisticRegression(C=10).fit(odds(raw(model,x[m["cal"]])),y[m["cal"]])
            bundle = dict(model=model,calibrator=cal,features=cols)
            p = predict(bundle,x[m["select"]])
            neg = np.sort(p[y[m["select"]]==0])[::-1]
            bundle["threshold"] = np.nextafter(neg[int(len(neg)*.005)],np.inf)
            path = OUT/(run+".joblib")
            joblib.dump(bundle,path)
            loaded = joblib.load(path)
            np.testing.assert_allclose(p,predict(loaded,x[m["select"]]),rtol=1e-8)
            scores = predict(loaded,x)
            np.save(OUT/(run+".npy"),scores)
            print(run,round(float(bundle["threshold"]),6),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        train()
