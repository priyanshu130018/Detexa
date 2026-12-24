"""Render comparison only from measured results."""
from pathlib import Path
import json

here = Path(__file__).resolve().parent
import sys
prefix = "combined" if "--combined" in sys.argv else "rolling" if "--rolling" in sys.argv else "first"
data = json.loads((here/f"{prefix}_metrics.json").read_text())
sel = json.loads((here/f"{prefix}_selection.json").read_text())
base,new = data["results"].values()
assert sel["winner"] in data["results"]
lines = ["# First-payment detection | India UPI V1", "",
         "Selected XGBoost bundle **"+sel["winner"]+"**. The incumbent is the unchanged D_XGBoost.joblib. Values in INR represent flagged simulated settled fraud, not savings. All rates below are fractions unless marked %.",""]


def table(heading,header,rows):
    lines.extend(["## "+heading,"","| "+" | ".join(header.split())+" |","|"+"---|"*len(header.split())])
    for row in rows:
        lines.append("| "+" | ".join(f"{x:.7g}" if isinstance(x,float) else str(x) for x in row)+" |")
    lines.append("")


table("Validation candidates","Setting First_hits TP FP AP Value_recall",
      [[k,v["first_hits"],v["TP"],v["FP"],v["AP"],v["value_recall"]] for k,v in sel["validation"].items()])
table("Stability at frozen thresholds","Period Model AP First_recall Recall FPR INR_recall",
      [[part,name,*[r[part][k] for k in ["AP","first_recall","recall","FPR","value_recall"]]] for part in ["select","May","June"] for name,r in data["results"].items()])
table("June detailed comparison","Metric Original Selected",[[k,v,new["June"][k]] for k,v in base["June"].items() if k!="scenario"])
table("June by scenario","Scenario Attempts Original_TP New_TP Original_recall New_recall Original_INR New_INR",
      [[k,v["total"],v["caught"],w["caught"],v["recall"],w["recall"],v["captured"],w["captured"]] for k,v in base["June"]["scenario"].items() for w in [new["June"]["scenario"][k]]])
table("Prediction latency in ms and calibration","Model Threshold Raw_Brier P50 P95 P99",
      [[name,r["threshold"],r["raw_Brier"],*r["ms"]] for name,r in data["results"].items()])
table("95% paired change intervals in percentage points","Measure Low High",[[k,*v] for k,v in zip(["First_recall","Attempt_recall","FPR","Value_recall"],data["paired_delta_pp"])])
table("June single-shuffle sensitivity","Field AP_drop First_hits_lost",[[k,v["AP_loss"],v["first_hits_lost"]] for k,v in sorted(data["shuffle"].items(),key=lambda kv:-kv[1]["AP_loss"])])
lines += ["## Interpretation and reproduction","",
"First means the earliest attempt of a labelled incident. Incident IDs identify training weights and evaluation groups only. They never enter the prediction matrix. The comparison includes all 600,000 V1 events. January–February fits, March 1–20 calibrates log odds and March 21–April 16 selects. All labels used for fitting and selection had matured by June 1. May is retrospective. June was previously examined. Use fresh data to judge transfer.",
"",
"Each variant uses 170 boosting rounds. d is depth and w is the weight on first fraudulent attempts (all other weights 1). History uses the D inputs plus historical payer, category, device, pair and recipient context. Reports adds distinct previously confirmed payers at this recipient and a smoothed ratio. Reports must be available strictly before scoring. No current status or label is used. Every candidate sets a 0.35% validation false-positive ceiling versus the original 0.5%. Select by first hits plus all true positives, breaking ties by AP.",
"",
"Threshold metrics include the policy change. Compare P250, R250, first_at_250 and INR250 for equal review volume. Recall at fixed FPR is retrospective. PR_AUC is trapezoidal. ECE uses ten equal-frequency bins. Bootstrap intervals resample June payers in pairs 2,000 times conditional on fixed models. Permutation is diagnostic only as related features may become inconsistent. Latency includes calibrated prediction on prepared single rows, 50 warmups then 300 timings, excluding feature retrieval and network.",
"",
"Run first_payment.py, first_compare.py, then first_report.py with the backend interpreter. The local comparison/first_payment folder contains research artifacts and a derived offline feature cache. The bundle expects its exact feature order and train.predict for calibration. No online feature integration or production promotion is included."]
if prefix=="rolling":
    lines[-5] = ("Round two follows inspection of the first revision on June. Treat June as exploratory. Six variants use 160 rounds, d indicates tree depth and w is the training weight for incident-opening fraud. Each candidate limits validation FPR to 0.40%. Select by first hits plus all detected attempts, breaking ties with AP. Features include rolling recipient acquisition, repeat activity, payer maturity and device share. Reports variants also use counts of previously confirmed payers strictly before the event. See rolling_metrics.json for exact fields.")
    lines[-1] = ("Run first_payment.py, rolling_payment.py, first_compare.py --rolling, then first_report.py --rolling. Saved bundles are in comparison/first_payment. They need features in the saved order and train.predict for calibration. No live changes.")
if prefix=="combined":
    lines[-5] = ("This third experiment follows inspection of June for two earlier revisions. June is exploratory. Logistic calibration on March 1–20 combines logits from the original XGBoost and the two validation winners with either zero or two time-visible report signals. Choose first hits plus detected attempts, then AP, at a 0.45% validation FPR ceiling. No separate raw probability exists for the combined score. Shuffles cover selected fields only.")
    lines[-1] = ("Run first_payment.py, rolling_payment.py, combine.py, first_compare.py --combined and first_report.py --combined. Use combine.risk with the saved feature order and threshold. The reports variant requires confirmed payer counts strictly before scoring. Never substitute future dispositions. Only offline artifacts were produced.")
if prefix=="combined" and (here/"replication.json").exists():
    replica = json.loads((here/"replication.json").read_text())
    old,updated = replica["results"].values()
    lines.extend(["","Both models and thresholds were frozen before generating another V1 cohort with seed "+str(replica["seed"])+". This tests repeatability under the same simulator. Run replication.py and regenerate this report to repeat the check.",""])
    table("Fresh synthetic cohort, June","Metric Original Selected",
          [[k,v,updated[k]] for k,v in old.items() if k!="scenario"])
    table("Fresh cohort by scenario","Scenario Attempts Original_TP New_TP Original_recall New_recall Original_INR New_INR",
          [[k,v["total"],v["caught"],w["caught"],v["recall"],w["recall"],v["captured"],w["captured"]] for k,v in old["scenario"].items() for w in [updated["scenario"][k]]])
(here/f"{prefix}_comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
