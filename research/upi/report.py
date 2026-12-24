"""Summarise compare.py results with paired customer bootstrap intervals."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

here = Path(__file__).resolve().parent
runs = json.loads((here/"results.json").read_text())
scores = pd.read_csv(here.parents[1]/"backend/data/processed/upi_benchmark/comparison/scores.csv",float_precision="round_trip")
cid = pd.factorize(scores.customer_id)[0]
y = scores.is_fraud.to_numpy()
assert len(runs)==12 and len(y)==25042 and y.sum()==468
lines = ["# UPI model comparison", "", "All rates are fractions. AP is average precision. PR_AUC uses trapezoids. Val is mean July–September expanding-window AP. Brackets show 95% customer bootstrap intervals (500 shared resamples, fixed fitted models).", ""]


def table(title,header,rows):
    lines.extend(["## "+title,"","| Model | "+" | ".join(header)+" |","|---|"+"---|"*len(header)])
    for name,vals in rows:
        lines.append("| "+name+" | "+" | ".join(f"{v:.5f}" if isinstance(v,float) else str(v) for v in vals)+" |")
    lines.append("")


def bootstrap(p):
    order = np.argsort(-p)
    ends = np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
    rng = np.random.default_rng(42)
    n = cid.max()+1
    idx = cid[order]
    labels = y[order]
    for _ in range(500):
        w = np.bincount(rng.integers(n,size=n),minlength=n)[idx]
        tp = (labels*w).cumsum()[ends]
        total = w.cumsum()[ends]
        yield np.diff(np.r_[0,tp]) @ (tp/np.maximum(total,1))/tp[-1]


def interval(v):
    return "[%.4f, %.4f]" % tuple(np.percentile(v,[2.5,97.5]))


samples = {}
ranking = []
for name,r in runs.items():
    t = r["test"]
    assert t["TP"]+t["FN"]==468 and t["TN"]+t["FP"]==24574
    samples[name] = np.array(list(bootstrap(scores[name].to_numpy())))
    ranking.append((name,[r["mean_validation_AP"],t["AP"],interval(samples[name]),t["PR_AUC"],t["ROC"],t["precision_at_k"],t["recall_at_k"]]))
table("Ranking",["Val","AP","AP interval","PR_AUC","ROC","P@250","R@250"],ranking)
for title,cols in [
    ("Frozen threshold decisions",["TP","FP","FN","TN","precision","recall","F1","FPR"]),
    ("Diagnostic recall at test FPR ceilings",["recall_at_0.1pct_FPR","recall_at_0.5pct_FPR","recall_at_1pct_FPR"])]:
    table(title,cols,[(n,[r["test"][c] for c in cols]) for n,r in runs.items()])
table("Calibration and single-row latency in ms",["Raw Brier","Brier","ECE","p50","p95","p99"],[(n,[r["raw_Brier"],r["test"]["Brier"],r["test"]["ECE"],*r["latency_ms"]]) for n,r in runs.items()])
table("Monthly and customer AP",["July","Aug","Sep","Oct","Nov","Dec","New","Seen"],[(n,[*r["validation_AP"].values(),*[r["segments"][s]["AP"] for s in ["10","11","12","new","seen"]]]) for n,r in runs.items()])
winners = [max((n for n in runs if n.startswith(g)),key=lambda n:runs[n]["mean_validation_AP"]) for g in "ABC"]
lines.append("Highest mean validation AP per set is held by "+", ".join(winners)+". Paired test AP difference B minus A for those choices "+interval(samples[winners[1]]-samples[winners[0]])+".")
(here/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
