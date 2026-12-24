"""Final June report from captured live scores. Refuse incomplete or mismatched runs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from first_payment import scorecard,first

here = Path(__file__).resolve().parent
root = here.parents[2]/"backend/data/synthetic/india_upi_v1"
out = root/"comparison"
end = json.loads((out/"june_final.json").read_text())
assert end["phase"]=="complete" and end["mature"]==end["count"]==(104785 if end.get("june_only") else 600000) and end["feedback_pending"]==0
scores = pd.read_csv(out/end["score_file"],index_col="id",float_precision="round_trip",
                     names=["redis","id","ts","original","improved","flag","digest"])
events = pd.read_csv(root/"events.csv",index_col=0,parse_dates=["event_time"])
labels = pd.read_csv(root/"labels.csv",index_col=0,parse_dates=["label_available_at"])
outcomes = pd.read_csv(root/"results.csv",index_col=0,parse_dates=["result_time"])
assert all(frame.index.is_unique for frame in [events,labels,outcomes,scores])
assert labels.index.equals(events.index) and outcomes.index.equals(events.index)
june = events[events.event_time.dt.strftime("%Y-%m")=="2025-06"]
assert len(june)==len(scores)==end.get("rows_captured",end["rows"])==104785 and scores.index.equals(june.index)
assert scores.redis.is_unique and (scores.ts==june.event_time.astype("int64")//10**9).all()
assert scores.digest.eq("ade5fd7f9c7624501ceaf9176247706d3d83d68f28e47d6359f5bc5e2f218489").all()
z = labels.loc[june.index]
o = outcomes.loc[june.index]
assert (z.label_available_at>o.result_time).all() and (o.result_time>june.event_time).all()
assert (z.label_available_at<=june.event_time+pd.Timedelta(days=45)).all()
assert z.is_fraud.isin([0,1]).all() and o.status.isin(["failed","settled"]).all()
assert z.gross_fraud_paise.equals(june.amount_paise.where((z.is_fraud==1)&(o.status=="settled"),0))
assert first(z).equals(first(labels).loc[z.index])
report = dict(rows=len(z),last_outcome=str(z.label_available_at.max()),failed_fraud_attempts=int(((o.status=="failed")&(z.is_fraud==1)).sum()))
flags = []
for k,cut in zip(["original","improved"],end["limits"]):
    p = scores[k]
    assert p.between(0,1).all()
    flags.append(p>=cut)
    report[k] = scorecard(z,p.to_numpy(),cut)
    if end.get("june_only"):
        stats = end["metrics"][len(flags)-1]
        assert [stats["tp"],stats["fp"],stats["first"],stats["value"]/100]==[report[k][col] for col in ("TP","FP","first_hits","flagged_INR")]
    report[k]["threshold"] = cut
assert scores.flag.eq(flags[1]).all()
for k,mask in [("original_only",flags[0]&~flags[1]),("improved_only",flags[1]&~flags[0]),("both",flags[0]&flags[1])]:
    report[k] = dict(frauds=int(z.is_fraud[mask].sum()),legitimate=int((1-z.is_fraud[mask]).sum()),first=int(first(z)[mask].sum()),value_INR=z.gross_fraud_paise[mask].sum()/100)
a,b = report["original"],report["improved"]
lines = ["# Completed June UPI replay", "",
    f"Source: {end['score_file']}. All {len(z):,} June 2025 IST requests matched one score pair and a mature outcome. Last label available {report['last_outcome']}. No training history is counted in these metrics.",
    "", "Attempt recall includes failed fraud attempts. The first payment is the first fraudulent attempt in a simulated incident. Fraud value includes settled fraudulent payments only. Rates are fractions. Values are INR. No money was actually blocked or recovered.", "",
    "| Measure | Original D | Improved |","|---|---:|---:|"]
def fmt(v):
    return f"{v:,.8f}".rstrip('0').rstrip('.') if isinstance(v,float) else str(v)
for k,v in a.items():
    if k!="scenario":
        lines.append(f"| {k} | {fmt(v)} | {fmt(b[k])} |")
lines.extend(["","## By scenario","","| Scenario | Attempts | Original caught | Improved caught | Original INR | Improved INR |","|---|---:|---:|---:|---:|---:|"])
for k,s in a["scenario"].items():
    t = b["scenario"][k]
    lines.append(f"| {k} | {s['total']} | {s['caught']} | {t['caught']} | {s['captured']:,.2f} | {t['captured']:,.2f} |")
lines.extend(["","## Alert overlap","","| Flagged by | Fraud attempts | First attempts | Legitimate | Fraud INR |","|---|---:|---:|---:|---:|"])
for k in ["both","original_only","improved_only"]:
    t=report[k]
    lines.append(f"| {k} | {t['frauds']} | {t['first']} | {t['legitimate']} | {t['value_INR']:,.2f} |")
lines.extend(["","## June false alerts and opening attempts by segment","","| Segment | Legitimate | Original FP | Improved FP | Opening attempts | Original first hits | Improved first hits |","|---|---:|---:|---:|---:|---:|---:|"])
f = pd.read_csv(root/"features.csv",index_col=0,usecols=["transaction_id","new_recipient","prior_1h","unfamiliar_device"]).loc[z.index]
for key,mask in {"P2P":june.payment_type.eq("P2P"),"P2M":june.payment_type.eq("P2M"),
                 "New recipient":f.new_recipient,"Repeat recipient":~f.new_recipient,
                 "Active within 1h":f.prior_1h.gt(0),"No prior activity within 1h":f.prior_1h.eq(0),
                 "Unfamiliar device":f.unfamiliar_device}.items():
    good = mask & z.is_fraud.eq(0)
    opening = mask & first(z)
    lines.append(f"| {key} | {good.sum()} | {(good&flags[0]).sum()} | {(good&flags[1]).sum()} | {opening.sum()} | {(opening&flags[0]).sum()} | {(opening&flags[1]).sum()} |")
lines.extend(["","June V1 was previously inspected during model development. This checks live replay behaviour on synthetic data and is not an independent validation."])
(here/"june_replay.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print("\n".join(lines))
