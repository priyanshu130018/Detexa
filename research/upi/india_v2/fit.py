"""Train A-F. G combines the same algorithm's component scores."""
from generate import ROOT
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits

HERE = Path(__file__).parent
OUT = ROOT/'models'
OUT.mkdir(exist_ok=True)
ALG = ['LR','XGB','LGBM','Cat']
BASE = 'amount_paise payment_type initiation hour weekday'.split()
USER = 'recent_binding recent_sim_change payer_attempts_1h payer_attempts_24h payer_attempts_30d payer_mean_paise_30d payer_amount_ratio pair_attempts_30d payer_device_attempts_30d'.split()
REC = 'name_check account_age_days handle_age_days recipient_attempts_1h recipient_attempts_24h recipient_attempts_30d recipient_mean_paise_30d recipient_amount_ratio distinct_senders_24h recipient_acceleration recipient_confirmed_30d cluster_confirmed_30d'.split()
SHOP = ['category','verified_merchant']
GROUPS = dict(A=BASE,B=BASE+USER,C=BASE+REC,D=BASE+REC+SHOP,E=BASE+USER+REC+SHOP,F=BASE+USER+REC+SHOP)
MIX = dict(E=.45,F=.35,C=.10,D=.10)


def load(months):
    xs,ys = [],[]
    for m in months:
        folder = ROOT/f'{m:02}'
        x,y = [pd.read_parquet(folder/(k+'.parquet')) for k in ('features','labels')]
        assert x.transaction_id.equals(y.transaction_id)
        y['merchant'] = x.payment_type.eq('P2M')
        y['repeat'] = x.pair_attempts_30d.gt(0)
        y['cold'] = x.payer_attempts_30d.eq(0)
        y['month'] = m
        xs.append(x.drop(columns='transaction_id'))
        ys.append(y)
    return pd.concat(xs,ignore_index=True),pd.concat(ys,ignore_index=True)


def encode(x,group):
    return pd.get_dummies(x[GROUPS[group]],dtype=np.float32).astype('float32')


def estimator(a):
    if a=='LR':
        return make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,C=.25))
    if a=='XGB':
        return XGBClassifier(n_estimators=110,max_depth=5,min_child_weight=8,learning_rate=.08,
                             tree_method='hist',n_jobs=6,random_state=42)
    if a=='LGBM':
        return LGBMClassifier(n_estimators=110,num_leaves=20,min_child_samples=150,learning_rate=.065,
                              reg_lambda=3,n_jobs=6,random_state=42,verbosity=-1)
    return CatBoostClassifier(iterations=130,depth=6,learning_rate=.10,verbose=False,
                              thread_count=6,random_seed=42,allow_writing_files=False)


def raw(model,x,a):
    if a=='LR':
        return model.decision_function(np.log1p(x))
    if a=='XGB':
        return model.predict(x,output_margin=True)
    if a=='LGBM':
        return model.predict(x,raw_score=True)
    return model.predict(x,prediction_type='RawFormulaVal',thread_count=6)


def fit():
    x,y = load(range(1,7))
    print('Training',len(y),y.is_fraud.sum())
    assert set(x)==set(GROUPS['E'])
    for g in GROUPS:
        keep = ~(y.is_fraud & ~y.first_attempt) if g=='F' else np.ones(len(y),bool)
        data = encode(x.loc[keep],g)
        cols = list(data)
        a = data.to_numpy()
        target = y.is_fraud[keep].astype(int).to_numpy()
        del data
        for alg in ALG:
            path = OUT/f'{g}_{alg}.joblib'
            model = estimator(alg)
            model.fit(np.log1p(a) if alg=='LR' else a,target)
            joblib.dump((cols,model),path)
            print(path.stem)
        del a


if __name__=='__main__':
    with threadpool_limits(4,user_api='blas'):
        fit()
