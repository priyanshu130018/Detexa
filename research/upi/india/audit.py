"""Offline integrity, point-in-time replay and descriptive diagnostics. No model fit."""
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from generate import HERE, OUT, SEED, N, START

def read(name, *dates):
    return pd.read_csv(OUT/(name+".csv"),parse_dates=list(dates))

e = read("events","event_time")
r = read("results","result_time")
l = read("labels","label_available_at")
c = read("customers").set_index("customer_id")
m = read("recipients").set_index("recipient_id")
v = read("devices").set_index("device_id")
assert len(e)==len(r)==len(l)==N
assert all(not df.isna().any().any() and df.index.is_unique for df in [e,r,l,c,m,v])
assert e.transaction_id.is_unique and e.transaction_id.equals(r.transaction_id) and e.transaction_id.equals(l.transaction_id)
assert e.currency.eq("INR").all() and e.amount_paise.dtype.kind=="i" and e.amount_paise.between(100,10_000_000).all()
assert e.customer_id.isin(c.index).all() and e.device_id.isin(v.index).all()
assert e.recipient_id.map(m.payment_type).equals(e.payment_type)
assert e.event_time.is_monotonic_increasing and not e.duplicated(["customer_id","event_time"]).any()
assert (e.event_time<r.result_time).all() and (r.result_time<l.label_available_at).all()
assert r.status.isin(["failed","settled"]).all()
y = l.is_fraud
assert (l.scenario.ne("ordinary")==y).all() and (l.incident_id.gt(0)==y).all()
assert e.amount_paise.where(y.eq(1)&r.status.eq("settled"),0).equals(l.gross_fraud_paise)
assert e.customer_id[y.eq(1)].groupby(l.incident_id).nunique().max()==1
t = ((e.event_time-START).dt.total_seconds()).astype("int64").to_numpy()
assert t.min()>=0 and t.max()<181*86400
opened = pd.to_datetime(e.customer_id.map(c.opened_date)).dt.tz_localize("Asia/Kolkata")
age = (e.event_time-opened).dt.days
assert age.min()>=0
month = e.event_time.dt.month
train = month<=4
phase = np.select([train,month==5],["development","validation"],default="test")
# Integer time axis per key. Equal timestamps never see each other.
def counts(key,windows,visible=None):
    offset = key.to_numpy(dtype="int64")*40000000
    now = offset+t
    observed = np.sort(now if visible is None else visible(offset))
    end = np.searchsorted(observed,now)
    return [end-np.searchsorted(observed,now-w) for w in windows]

hour,day,month_count = counts(e.customer_id,[3600,86400,30*86400])
result_seconds = (r.result_time-START).dt.total_seconds().to_numpy(dtype=int)
failed = r.status.eq("failed").to_numpy()
fail_day, = counts(e.customer_id,[86400],lambda off:(off+result_seconds)[failed])
rec_day,rec_month = counts(e.recipient_id,[86400,30*86400])
g = e.groupby("customer_id")
n = g.cumcount()
prior = (g.amount_paise.cumsum()-e.amount_paise)/n.replace(0,np.nan)
gap = g.event_time.diff().dt.total_seconds()
pairs = e.groupby(["customer_id","recipient_id"]).cumcount()
dev = e.groupby(["customer_id","device_id"]).cumcount()
f = pd.DataFrame(dict(amount_paise=e.amount_paise,merchant=e.payment_type.eq("P2M"),qr=e.initiation.eq("qr"),
                      intent=e.initiation.eq("intent"),hour_ist=e.event_time.dt.hour,weekend=e.event_time.dt.dayofweek>=5,
                      account_age_days=age,prior_count=n,prior_1h=hour,prior_24h=day,prior_30d=month_count,
                      known_failures_24h=fail_day,prior_mean_paise=prior.fillna(0),amount_to_prior_mean=(e.amount_paise/prior).fillna(0),
                      seconds_since_prior=gap.fillna(-1),cold_start=n.eq(0),pair_count=pairs,new_recipient=pairs.eq(0),
                      device_count=dev,unfamiliar_device=dev.eq(0)&n.gt(0),recipient_24h=rec_day,recipient_30d=rec_month))
assert np.isfinite(f.to_numpy(dtype=float)).all()
assert ((hour<=day)&(day<=month_count)&(month_count<=n)&(fail_day<=n)&(rec_day<=rec_month)).all()
assert (pairs<=n).all() and (dev<=n).all()
# Independent spot checks against raw timestamps for both event and delayed result windows.
byuser = g.indices
byrec = e.groupby("recipient_id").indices
for i in np.random.default_rng(SEED).choice(N,1000,replace=False):
    u = byuser[e.customer_id.iat[i]]
    dt = t[i]-t[u]
    dr = t[i]-result_seconds[u]
    rr = t[i]-t[byrec[e.recipient_id.iat[i]]]
    assert day[i]==((dt>0)&(dt<=86400)).sum()
    assert fail_day[i]==((dr>0)&(dr<=86400)&failed[u]).sum()
    assert rec_day[i]==((rr>0)&(rr<=86400)).sum()
    if n.iat[i]:
        assert np.isclose(prior.iat[i],e.amount_paise.to_numpy()[u[dt>0]].mean())
f.insert(0,"transaction_id",e.transaction_id)
f.to_csv(OUT/"features.csv",index=False,float_format="%.8g")
f.pop("transaction_id")
lines = ["# India UPI V1 | Pre-training audit","","Payment and scenario summaries use rupees. Feature names ending in _paise retain paise. All shares are percentages unless stated. No model was trained.",""]
def table(title,cols,rows):
    lines.extend(["## "+title,"","| "+" | ".join(cols.split())+" |","|"+"---|"*len(cols.split())])
    for row in rows:
        lines.append("| "+" | ".join(f"{x:.5g}" if isinstance(x,float) else str(x) for x in row)+" |")
    lines.append("")

def describe(keys):
    for k,ix in e.groupby(keys).indices.items():
        a = e.amount_paise.iloc[ix]/100
        yield [k,len(ix),round(len(ix)*100/N,3),a.mean(),a.median(),a.quantile(.95),100*a.sum()/(e.amount_paise.sum()/100),
               100*failed[ix].mean(),y.iloc[ix].sum(),100*y.iloc[ix].mean()]
for title,key in [("Payment mix",e.payment_type),("Months",month),("Chronological partitions",phase),("Initiation",e.initiation)]:
    table(title,"Group Rows Volume% Mean Median P95 Value% Failed% Fraud Fraud%",describe(key))
rows = []
for k,ix in l.groupby("scenario").indices.items():
    rows.append([k,len(ix),l.incident_id.iloc[ix].nunique() if k!="ordinary" else 0,e.customer_id.iloc[ix].nunique(),
                 e.amount_paise.iloc[ix].median()/100,100*failed[ix].mean(),100*f.new_recipient.iloc[ix].mean(),
                 100*f.unfamiliar_device.iloc[ix].mean(),l.gross_fraud_paise.iloc[ix].sum()/100])
table("Scenario outcomes","Scenario Attempts Incidents Payers Median Failed% NewPayee% UnfamiliarDevice% GrossINR",rows)
rows=[]
for name,keys in [("Payers","customer_id"),("Recipients","recipient_id"),("Devices","device_id"),("Pairs",["customer_id","recipient_id"])]:
    sizes = e.groupby(keys).size()
    rows.append([name,len(sizes),(sizes>1).sum(),sizes.median(),sizes.quantile(.95),sizes.max(),100*(1-len(sizes)/N)])
table("Recurrence","Entity Active Recurring Median P95 Max RepeatEvents%",rows)

rows=[]
for k,col in f.items():
    a = col[train].astype(float)
    b = col[month==5].astype(float)
    target = y[train]
    cuts = np.unique(a.quantile(np.linspace(0,1,11)))[:-1] if a.nunique()>10 else np.sort(a.unique())[:-1]
    bins = np.r_[-np.inf,cuts,np.inf]
    p,q = [pd.cut(x,bins).value_counts(sort=False,normalize=True).clip(lower=1e-6) for x in (a,b)]
    rows.append([k,a.nunique(),a[target==0].median(),a[target==1].median(),a.quantile(.99),roc_auc_score(target,a),
                 average_precision_score(target,a),average_precision_score(target,-a),((p-q)*np.log(p/q)).sum()])
table("Development only ranking, May distribution shift","Feature Unique LegitMedian FraudMedian P99 ROC AP_high AP_low PSI",sorted(rows,key=lambda row:-max(row[6:8])))
lines += [f"Random ranking reference AP {y[train].mean():.6f}. AP_high ranks larger values first, AP_low smaller values. ROC ranks larger first. PSI compares Jan–Apr with May using development quantile cuts or discrete bins and a frequency floor of 0.000001. Scores describe single fields, including overlapping signals.",""]
rows = []
for k in ["cold_start","new_recipient","unfamiliar_device","merchant","qr","intent","prior_1h","known_failures_24h"]:
    mask = train & f[k].gt(0)
    rows.append([k,mask.sum(),y[mask].sum(),100*y[mask].mean(),100*y[train & ~mask].mean()])
table("Development exposure","Field PositiveRows Fraud RateWhenPositive% Otherwise%",rows)
corr = f[train].astype(float).corr()
table("Absolute Pearson correlation above 0.75","Field Other Correlation",[[a,b,corr.loc[a,b]] for i,a in enumerate(f) for b in f.columns[:i] if abs(corr.loc[a,b])>.75])
rows=[]
for cutoff in [START+pd.Timedelta(days=i) for i in [120,151,181,226]]:
    past = e.event_time<cutoff
    mature = past & (e.event_time<=cutoff-pd.Timedelta(days=45))
    rows.append([str(cutoff.date()),past.sum(),(l.label_available_at<cutoff).sum(),mature.sum(),y[mature].sum()])
table("Delayed outcomes at midnight IST","Date Events KnownLabels MatureCohort MatureFraud",rows)
lines += ["## Integrity and time ordering","",
          f"Passed {N:,} event/result/label joins, uniqueness, key references, INR range, account dates, outcome timing, incident ownership and gross amount reconciliation. No missing cells or nonfinite features. Checked 1,000 seeded events independently against payer and recipient daily activity, prior mean when available and visible failed results.",
          "",f"Across split boundaries, {l.loc[y.eq(1)].groupby('incident_id').transaction_id.apply(lambda ids: len(set(phase[ids.to_numpy()-1]))>1).sum()} incidents overlap. June contains {(~e.loc[month==6,'customer_id'].isin(e.loc[month<6,'customer_id'])).sum()} events from payers unseen through May. June outcomes have been profiled, so reserve another simulation or partner sample for external evaluation.",""]
(HERE/"audit.md").write_text("\n".join(lines),encoding="utf-8")
manifest = {"seed":SEED,"rows":N,"sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*.csv"))}}
(HERE/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("Passed",N,"rows",len(f.columns),"features")
