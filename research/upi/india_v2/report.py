"""Report the frozen comparison and paired uncertainty, without tuning on test."""
from fit import OUT,HERE,ROOT,ALG,np,pd,joblib,load,encode,raw,threadpool_limits
import json
from time import perf_counter_ns
from scipy.special import expit
import warnings

lock = json.loads((HERE/'selection.json').read_text())
winner = lock['winner']
valid,test = [pd.read_csv(HERE/(name+'.csv'),index_col=0) for name in ['validation','test']]
assert winner==valid.utility.idxmax() and len(test)==len(valid)==28
assert (test.FP+test.TP+test.TN+test.FN==test.N).all()
assert np.allclose(test.threshold,valid.threshold,rtol=0,atol=1e-15)
lines = ['# Detexa India UPI V2 results','',
         f'**Validation choice — {winner}**. All 28 policies were frozen before scoring November–December 2025.',
         '', 'January–June supplied 1,448,150 training requests with 4,892 fraudulent attempts. F excludes follow-up fraud from fitting. '
         'July supplies Platt calibration for all-attempt fraud. August supplies selection and the lowest threshold below or at 0.30% legitimate false alerts, keeping ties together. '
         'September–October allow 60-day labels to mature and contribute historical inputs. This is retrospective fitting using pre-November labels. '
         'No November or December outcomes informed the policy. As time advances, previously confirmed reports are available to later predictions.',
         '', 'A uses amount, payment type, initiation, hour and weekday. B adds customer behaviour to A. C adds recipient intelligence to A. '
         'D adds category and verification to C, across both payment types. E uses all 28 fields. F uses E inputs for opening fraud versus legitimate requests. '
         'G averages raw margins within each family using 45% E, 35% F, 10% C and 10% D before calibration. '
         'Categories are one-hot encoded. LR uses log1p and standardization. The comparison uses fixed hyperparameters and a single seed.',
         '', 'The selection score is the mean of overall, first-attempt and settled-value recall. AP breaks ties. '
         'First means the earliest attempt per incident including failed attempts. INR counts only settled fraud. '
         'Rates below are percentages, AP and area metrics are fractions. FP counts legitimate requests flagged.','']


def table(head,rows):
    lines.append('| '+' | '.join(head)+' |')
    lines.append('|'+'---|'*len(head))
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
    lines.append('')


def pct(v):
    return f'{100*v:.2f}'


def intervals(y,runner):
    u = pd.concat([pd.read_parquet(ROOT/f'{m}/events.parquet',columns=['customer_id']) for m in (11,12)]).customer_id
    ix = np.unique(u,return_inverse=True)[1]
    first,bad,cash,ids = [y[c].to_numpy() for c in ['first_attempt','is_fraud','gross_fraud_paise','incident_id']]
    def flag(k):
        return np.load(OUT/(k+'.npy'))>=lock['policies'][k][2]
    selected = flag(winner)
    assert selected.sum()==test.loc[winner,'alerts']

    delta = selected.astype(int)-flag(runner).astype(int)
    rows = []
    for name,groups in [('customer',ix),('incident',ids)]:
        weights = [bad,first,cash]+([~bad] if name=='customer' else [])
        def aggregate(a):
            return np.stack([np.bincount(groups,weights=v*a) for v in weights],axis=1)[int(name=='incident'):]
        values = np.c_[aggregate(1),aggregate(selected),aggregate(delta)]
        rng = np.random.default_rng(714)
        samples = np.stack([values[rng.integers(len(values),size=len(values))].sum(axis=0) for _ in range(1000)])
        n,hit,diff = np.split(samples,3,axis=1)
        combined = (diff[:,:3]/n[:,:3]).mean(axis=1)*100
        low,high = np.percentile(combined,[2.5,97.5])
        rows.append([name,'Selection score','',f'{low:+.3f} to {high:+.3f}'])
        for j,label in enumerate(['Recall','First recall','INR recall','FPR'][:len(weights)]):
            bounds = np.percentile(hit[:,j]/n[:,j]*100,[2.5,97.5])
            change = np.percentile(diff[:,j]/n[:,j]*100,[2.5,97.5])
            rows.append([name,label,' to '.join(f'{v:.3f}' for v in bounds),' to '.join(f'{v:+.3f}' for v in change)])
    lines.extend(['## Sampling uncertainty','',f'1,000 paired bootstrap draws per grouping. Comparison against {runner}. '
                  'Intervals describe this simulation only and do not cover generator assumptions or selection uncertainty.',''])
    table(['Resample unit','Metric','Winner 95% interval (%)','Difference 95% interval (pp)'],rows)


def latency(x):
    inputs = {}
    times = {}
    for k in valid.index:
        g,a = k.split('_')
        if g=='G':
            continue
        cols,model = joblib.load(OUT/(k+'.joblib'))
        data = encode(x,g).reindex(columns=cols,fill_value=0).to_numpy()
        inputs[k] = model,data,a
    for k in valid.index:
        g,a = k.split('_')
        parts = {k:1} if g!='G' else {h+'_'+a:w for h,w in lock['blend'].items()}
        slope,offset,_ = lock['policies'][k]
        durations,probs = [],[]
        for i in range(len(x)):
            start = perf_counter_ns()
            margin = 0
            for key,w in parts.items():
                model,data,alg = inputs[key]
                margin += w*float(raw(model,data[i:i+1],alg)[0])
            probs.append(expit(slope*margin+offset))
            durations.append((perf_counter_ns()-start)/1e6)
        np.testing.assert_allclose(probs,np.load(OUT/(k+'.npy'))[:len(x)],atol=1e-5)
        times[k] = np.percentile(durations[20:],[50,95,99])
    return times


def run():
    x,y = load([11,12])
    times = latency(x.iloc[:120])
    lines.extend([f'{len(y):,} test requests, {y.is_fraud.sum():,} fraudulent attempts, {y.first_attempt.sum():,} incidents, '
                  f'₹{y.gross_fraud_paise.sum()/100:,.2f} settled fraud.','', '## All policies in validation order',''])
    table(['Model','Val score','Test score','Precision','Recall','First','FP','FPR %','Flagged INR','Value %','AP','PR AUC'],
          [[k,pct(valid.loc[k,'utility']),pct(v.utility),pct(v.precision),pct(v.recall),pct(v.first_recall),
            int(v.FP),f'{100*v.FPR:.3f}',f'{v.flagged_INR:,.2f}',pct(v.value_recall),round(v.AP,4),round(v.PR_AUC,4)] for k,v in test.iterrows()])
    intervals(y,valid.index[1])
    intervals(y,"E_Cat")
    lines.extend(['## Fixed alert budget and performance','',
                  'Top 250 over the whole test period with chronological tie breaking. Timings are local sequential predictions on encoded input including calibration, '
                  '100 measurements after 20 warmups. They exclude Redis, feature generation and transport. Batch and single-row probabilities checked to absolute tolerance 0.00001.',''])
    table(['Model','Precision@250','Recall@250','First hits@250','INR@250','p50 ms','p95 ms','p99 ms'],
          [[k,pct(v.P250),pct(v.R250),int(v.first250),f'{v.INR250:,.2f}',*[round(t,4) for t in times[k]]] for k,v in test.iterrows()])
    lines.extend(['See [test.csv](test.csv) for confusion counts, incident and segment recall, ROC AUC, Brier score, ten equal-count bin ECE, and recall at matched FPR. '
                  'Matched FPR metrics are retrospective curve summaries only. The frozen thresholds are used for the main comparison. '
                  'See [scenarios.csv](scenarios.csv) for each fraud type and [selection.json](selection.json) for the full feature lists and calibration parameters.',
                  '', 'Reproduce in order with fit.py, compare.py and report.py using Python 3.11, NumPy 1.26.4, pandas 2.2.2, PyArrow 19.0.1, '
                  'scikit-learn 1.7.2, XGBoost 2.0.3, LightGBM 4.7.0 and CatBoost 1.2.10. Local models and aligned score arrays are in the dataset models directory.'])
    (HERE/'comparison.md').write_text('\n'.join(lines),encoding='utf8')


if __name__=='__main__':
    with threadpool_limits(4,user_api='blas'),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='X does not have valid feature names')
        run()
