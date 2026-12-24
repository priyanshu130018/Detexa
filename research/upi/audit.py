"""Offline, descriptive only. Run from Detexa with backend/.venv/Scripts/python.exe research/upi/audit.py."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

here = Path(__file__).resolve().parent
root = here.parents[1] / "backend/data"
out = root / "processed/upi_benchmark"
out.mkdir(parents=True, exist_ok=True)
manifest = json.loads((here / "sources.json").read_text())
for folder, record in manifest.items():
    for item in record["files"]:
        path = root / "raw/upi_research" / folder / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(path)

parts = []
for split in ["train", "test"]:
    raw = root / "raw/upi_research/benchmark" / f"transactions_{split}.csv"
    df = pd.read_csv(raw, parse_dates=["transaction_time"])
    assert df.transaction_time.notna().all()
    assert ((df.transaction_time < pd.Timestamp("2023-10-01")) == (split == "train")).all()
    subset = df[df.payment_channel == "upi"]
    subset.to_csv(out / f"upi_{split}.csv", index=False)
    # Explicit allowlist. Keep keys, timestamps and labels separate from predictors.
    subset[["transaction_amount", "device_type", "is_international"]].to_csv(
        out / f"features_{split}.csv", index=False)
    subset[["transaction_id", "transaction_time", "customer_id", "merchant_id", "is_fraud"]].to_csv(
        out / f"context_{split}.csv", index=False)
    parts.append(df)
full = pd.concat(parts).sort_values("transaction_time").reset_index(drop=True)
assert full.transaction_id.is_unique and full.transaction_time.is_unique
assert set(full.is_fraud) == {0, 1}
d = full[full.payment_channel == "upi"].copy()
a, b = (x[x.payment_channel == "upi"] for x in parts)
assert len(d) == len(a) + len(b) == 100150
lines = ["# UPI benchmark audit", "", "Source amounts have no verified currency. Dates use source time. All signal metrics below are descriptive, with no fitted model.", ""]


def table(title, frame):
    def fmt(v):
        return f"{v:.6g}" if isinstance(v, float) else str(v)
    lines.extend(["## " + title, "", "| " + " | ".join(frame.columns) + " |",
                  "|" + "---|" * len(frame.columns)])
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(map(fmt, row)) + " |")
    lines.append("")


def summary(x):
    return [len(x), x.is_fraud.sum(), x.is_fraud.mean(), x.customer_id.nunique(),
            x.merchant_id.nunique(), x.transaction_amount.median(), x.transaction_amount.quantile(.99)]


rows = [["All", *summary(d)], ["Train", *summary(a)], ["Test", *summary(b)]]
for key, group in d.groupby(d.transaction_time.dt.strftime("%Y-%m")):
    rows.append([key, *summary(group)])
table("Time profile", pd.DataFrame(rows, columns=["Period", "Rows", "Frauds", "Rate", "Customers", "Merchants", "Median amount", "P99 amount"]))

counts = d.customer_id.value_counts()
checks = {
    "Train max distinct account ages per customer": a.groupby("customer_id").account_age_days.nunique().max(),
    "Train amount and deviation correlation": a.transaction_amount.corr(a.amount_deviation_from_user_mean),
    "Train maximum absolute error for amount minus monthly spend / 30 vs deviation": (a.transaction_amount-a.avg_monthly_spend/30-a.amount_deviation_from_user_mean).abs().max(),
    "Exact duplicates": d.duplicated().sum(),
    "Duplicate events ignoring transaction ID": d.drop(columns="transaction_id").duplicated().sum(),
    "Missing cells": d.isna().sum().sum(),
    "Nonfinite numeric cells": (~np.isfinite(d.select_dtypes("number"))).sum().sum(),
    "Nonpositive amounts": (d.transaction_amount <= 0).sum(),
    "Amounts with sub-paise precision if INR": (abs(d.transaction_amount.round(2)-d.transaction_amount)>1e-8).sum(),
    "Risk scores outside unit interval": sum((~d[k].between(0,1)).sum() for k in ["ip_risk_score","merchant_risk_score","post_auth_risk_score"]),
    "Negative ages, distances or counts (rows)": (d[["account_age_days","geo_distance_from_last_txn","txn_count_1h","txn_count_24h","failed_txn_count_24h"]]<0).any(axis=1).sum(),
    "One hour exceeds daily count": (d.txn_count_1h > d.txn_count_24h).sum(),
    "Failed exceeds total daily count": (d.failed_txn_count_24h > d.txn_count_24h).sum(),
    "Customers with one UPI event": (counts==1).sum(),
    "Customers with at least ten UPI events": (counts>=10).sum(),
    "Repeat payer-merchant events after first": d.duplicated(["customer_id","merchant_id"]).sum(),
    "Test rows with unseen customer": (~b.customer_id.isin(a.customer_id)).sum(),
    "Test rows with unseen merchant": (~b.merchant_id.isin(a.merchant_id)).sum(),
    "Customers with decreasing account age": d.loc[d.groupby("customer_id").account_age_days.diff()<0,"customer_id"].nunique(),
}
for label, data in [("UPI only", d), ("All channels", full)]:
    for h in [1,24]:
        times = data.transaction_time.astype("int64")
        # Search within customer using a sorted time axis separated by more than one year.
        axis = data.customer_id.astype("int64") * 400 * 86400 + (times-times.min()) / 1e9
        ordered = np.sort(axis.to_numpy())
        prev = np.searchsorted(ordered,axis) - np.searchsorted(ordered,axis-h*3600)
        prior = pd.Series(prev,index=data.index).loc[d.index]
        supplied = d[f"txn_count_{h}h"]
        checks[f"{label} {h}h prior count mismatch"] = (prior!=supplied).sum()
        checks[f"{label} {h}h mismatch including current"] = (prior+1!=supplied).sum()
        checks[f"{label} {h}h events with prior activity"] = (prior>0).sum()
table("Quality checks and history replay",pd.DataFrame(checks.items(),columns=["Check","Result"]))

profile = []
for k, s in d.items():
    profile.append([k,s.dtype,s.nunique(),s.isna().sum(),s.min(),s.median() if s.dtype.kind in "if" else "-",s.max()])
table("All source columns",pd.DataFrame(profile,columns=["Field","Type","Unique","Missing","Min","Median","Max"]))

signals = []
for k in a.select_dtypes("number"):
    if k in ["is_fraud","customer_id","merchant_id","transaction_id"]:
        continue
    x, y = a[k], a.is_fraud
    edges = np.unique(x.quantile(np.linspace(0,1,11)))
    bins = [-np.inf,*edges[1:-1],np.inf] if x.nunique()>10 else [-np.inf,*np.sort(x.unique())[:-1],np.inf]
    p,q = [pd.cut(z[k],bins).value_counts(normalize=True,sort=False).clip(lower=1e-6) for z in (a,b)]
    signals.append([k,x[y==0].median(),x[y==1].median(),roc_auc_score(y,x),average_precision_score(y,x),((p-q)*np.log(p/q)).sum()])
table("Train-only single-feature ranking and train-to-test shift",pd.DataFrame(signals,columns=["Feature","Median legit","Median fraud","AUC","AP","PSI"]))
lines.append("Higher values rank first for AUC and average precision. PSI uses training quantiles or discrete bins with a 0.000001 frequency floor. Post-authorisation risk is a leakage diagnostic only.\n")
segments = []
for k in ["device_type","kyc_level","credit_score_band","is_international"]:
    for key, g in a.groupby(k):
        segments.append([k,key,len(g),g.is_fraud.sum(),g.is_fraud.mean(),len(g)/len(a),(b[k]==key).mean()])
table("Training segments and share shift",pd.DataFrame(segments,columns=["Field","Value","Rows","Fraud","Rate","Train share","Test share"]))
(here/"audit.md").write_text("\n".join(lines),encoding="utf-8")
print(len(d), "UPI records audited")
