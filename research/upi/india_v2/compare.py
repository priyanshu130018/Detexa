"""Calibrate on July, freeze on August, evaluate November and December once."""
from fit import (OUT,HERE,ALG,GROUPS,MIX,load,encode,raw,threadpool_limits,
                 np,pd,joblib,LogisticRegression)
from sklearn.metrics import precision_recall_curve,auc,roc_auc_score,average_precision_score
from scipy.special import expit
import json
import warnings
from time import perf_counter


def scores(x):
    pred = {}
    ms = {}
    for g in GROUPS:
        data = encode(x,g)
        for alg in ALG:
            key = g+'_'+alg
            cols,model = joblib.load(OUT/(key+'.joblib'))
            a = data.reindex(columns=cols,fill_value=0).to_numpy()
            t = perf_counter()
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='X does not have valid feature names')
                pred[key] = raw(model,a,alg).astype(float)
            ms[key] = (perf_counter()-t)*1000/len(x)
            assert np.isfinite(pred[key]).all()
    for alg in ALG:
        pred['G_'+alg] = sum(w*pred[g+'_'+alg] for g,w in MIX.items())
        ms['G_'+alg] = sum(ms[g+'_'+alg] for g in MIX)
    return pred,ms


def metrics(y,p,cut):
    bad,first,cash,ids = [y[k].to_numpy() for k in ['is_fraud','first_attempt','gross_fraud_paise','incident_id']]
    flag = p>=cut
    tp,fp = (flag&bad).sum(),(flag&~bad).sum()
    pos,neg = bad.sum(),(~bad).sum()
    rank = np.argsort(-p,kind='stable')
    top = rank[:250]
    prec,rec,_ = precision_recall_curve(bad,p)
    cumulative = bad[rank].cumsum()
    ends = np.flatnonzero(np.r_[np.diff(p[rank])!=0,True])
    rates = (ends+1-cumulative[ends])/neg
    single = (ids>0)&(np.bincount(ids)[ids]==1)
    hits = np.unique(ids[flag&bad]).size
    def ratio(mask):
        return flag[mask].mean() if mask.any() else None
    m = dict(N=len(y),fraud=pos,TP=tp,FP=fp,TN=neg-fp,FN=pos-tp,alerts=tp+fp,
             precision=tp/max(tp+fp,1),recall=tp/pos,F1=2*tp/(tp+fp+pos),FPR=fp/neg,
             FP100k=fp/neg*1e5,AP=average_precision_score(bad,p),PR_AUC=auc(rec,prec),
             ROC=roc_auc_score(bad,p),Brier=np.mean((bad-p)**2),
             ECE=sum(abs(bad[i].sum()-p[i].sum()) for i in np.array_split(rank,10))/len(y),
             incidents=first.sum(),incident_hits=hits,incident_recall=hits/first.sum(),
             first_hits=flag[first].sum(),first_recall=ratio(first),single_recall=ratio(single),
             total_INR=cash.sum()/100,flagged_INR=cash[flag].sum()/100,value_recall=cash[flag].sum()/cash.sum(),
             first_total_INR=cash[first].sum()/100,first_flagged_INR=cash[flag&first].sum()/100,
             first_value_recall=cash[flag&first].sum()/cash[first].sum(),
             P250=bad[top].mean(),R250=bad[top].sum()/pos,first250=first[top].sum(),INR250=cash[top].sum()/100,
             threshold=cut)
    for rate in [.1,.3,.5,1]:
        m[f'recall_at_{rate}pct_FPR'] = cumulative[ends[rates<=rate/100]].max(initial=0)/pos
    for name,mask in [('P2M',y.merchant),('P2P',~y.merchant),('repeat',y.repeat),('cold',y.cold)]:
        m[name+'_first_N'] = (mask&first).sum()
        m[name+'_first_recall'] = ratio(mask&first)
        m[name+'_recall'] = ratio(mask&bad)
        m[name+'_FPR'] = ratio(mask&~bad)
    m['utility'] = (m['recall']+m['first_recall']+m['value_recall'])/3
    return m


def select():
    x,y = load([7,8])
    s,_ = scores(x)
    cal = y.month.eq(7).to_numpy()
    valid = y[~cal]
    rows = {}
    policies = {}
    for k,z in s.items():
        model = LogisticRegression(C=100).fit(z[cal,None],y.is_fraud[cal])
        slope,offset = float(model.coef_[0,0]),float(model.intercept_[0])
        p = expit(z[~cal]*slope+offset)
        negatives = np.sort(p[~valid.is_fraud])
        cut = np.nextafter(negatives[-1-int(len(negatives)*.003)],np.inf)
        policies[k] = [slope,offset,cut]
        rows[k] = metrics(valid,p,cut)
        assert rows[k]['FPR']<=.003
    order = sorted(rows,key=lambda k:(rows[k]['utility'],rows[k]['AP']),reverse=True)
    pd.DataFrame(rows).T.loc[order].to_csv(HERE/'validation.csv')
    lock = dict(winner=order[0],ranking=order,policies=policies,blend=MIX,features=GROUPS)
    (HERE/'selection.json').write_text(json.dumps(lock,indent=2))
    print('Frozen',order[:5])


def test():
    lock = json.loads((HERE/'selection.json').read_text())
    x,y = load([11,12])
    s,ms = scores(x)
    rows,detail = {},[]
    for k in lock['ranking']:
        slope,offset,cut = lock['policies'][k]
        p = expit(s[k]*slope+offset)
        rows[k] = dict(**metrics(y,p,cut),batch_ms_per_row=ms[k])
        np.save(OUT/(k+'.npy'),p)
        flag = p>=cut
        for scenario,idx in y[y.is_fraud].groupby('scenario').groups.items():
            sub = y.loc[idx]
            detail.append(dict(model=k,scenario=scenario,N=len(idx),hits=flag[idx].sum(),
                               first=sub.first_attempt.sum(),first_hits=(sub.first_attempt&flag[idx]).sum(),
                               total_INR=sub.gross_fraud_paise.sum()/100,
                               flagged_INR=sub.gross_fraud_paise[flag[idx]].sum()/100))
        print(k,round(rows[k]['utility'],4))
    pd.DataFrame(rows).T.to_csv(HERE/'test.csv')
    pd.DataFrame(detail).to_csv(HERE/'scenarios.csv',index=False)


if __name__=='__main__':
    with threadpool_limits(4,user_api='blas'):
        select()
        test()
