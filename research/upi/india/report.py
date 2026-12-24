from pathlib import Path
import json

here = Path(__file__).resolve().parent
runs = json.loads((here/"metrics.json").read_text())
diag = json.loads((here/"diagnostics.json").read_text())
assert len(runs)==20 and diag["model"]==max(runs,key=lambda k:runs[k]["select"]["AP"])
lines = ["# Detexa India UPI V1 | 20-model evaluation", "",
"**Shadow candidate: D XGBoost.** It led validation average precision (AP). On June replay it flagged 59 of 294 attempts and 38.19% of settled simulated fraud value. Of 212 incidents, 46 had a flagged payment but only 10 were flagged on the first attempt. Its 0.583% false-positive rate exceeded the validation budget. Do not automate declines from this evidence.",
"",
"**Value challenger: C LightGBM.** At the same retrospective 250-alert capacity it flagged ₹247,127 versus ₹233,187 for D XGBoost. At frozen thresholds it generated 1,033 false positives versus 609. D CatBoost had higher frozen precision with 492 false positives. June comparisons are descriptive, not policy selection.",
"",
"## Design", "",
"All seven input CSVs matched the V1 manifest. January–February fit (184,220 rows, 534 positives), March 1–20 logistic calibration of log odds (65,168 / 171), March 21–April 16 model selection and policy (89,819 / 216). All labels used were available by June 1 IST after the 45-day delay. April 17–30 supplies history only. May is a retrospective stability check because some selection labels matured during May. June is later synthetic replay, previously profiled. No incident crosses periods. No retraining after selection.",
"",
"Fixed settings, seed 42, no resampling or tuning. Choose highest selection AP. Each threshold admits at most 0.5% of selection negatives, excluding boundary ties. Gross INR covers settled fraudulent payments only. Attempt recall includes failures. A flagged incident needs one flagged fraud attempt. Shares are fractions unless marked %. No amount is a measured saving.",
"",
"A uses seven context fields. B adds nine payer features. C adds four recipient fields. D adds two device fields. E removes prior_count, device_count, pair_count and recipient_30d from D to test drift and redundancy. See metrics.json for exact order, thresholds, confusion matrices and categories for every period.",
""]


def table(title,cols,rows):
    lines.extend(["## "+title,"","| Model | "+" | ".join(cols.split())+" |","|---|"+"---|"*len(cols.split())])
    for key,values in rows:
        lines.append("| "+key+" | "+" | ".join(f"{x:.6g}" if isinstance(x,float) else str(x) for x in values)+" |")
    lines.append("")


table("Ranking over time","SelectionAP MayAP JuneAP JunePR_AUC JuneROC MayValue% JuneValue%",
      [(k,[r["select"]["AP"],r["May"]["AP"],r["June"]["AP"],r["June"]["PR_AUC"],r["June"]["ROC"],100*r["May"]["value_recall"],100*r["June"]["value_recall"]]) for k,r in runs.items()])
for title,cols in [
    ("June frozen decisions","TP FP FN TN precision recall F1 FPR FP100k"),
    ("June value and incident detection","flagged_INR value_recall detected incident_recall P250 R250 INR250"),
    ("June retrospective recall at FPR ceilings","recall_0.1pct recall_0.5pct recall_1pct")]:
    table(title,cols,[(k,[r["June"][c] for c in cols.split()]) for k,r in runs.items()])
lines.append("June includes 104,785 attempts and ₹782,073.47 in settled fraud. Top 250 uses descending scores with chronological tie breaking. FPR ceilings use retrospective ROC points, not deployed thresholds. PR_AUC uses trapezoidal integration.\n")
table("Calibration and latency in milliseconds","RawBrier Brier ECE P50 P95 P99",
      [(k,[r["raw_Brier"],r["June"]["Brier"],r["June"]["ECE"],*r["ms"]]) for k,r in runs.items()])
lines.append("ECE uses ten equal-count bins. Single prepared rows on local CPU, 50 warmups and 300 measured calls including calibration. Excludes feature retrieval and API overhead.\n")
winner = runs[diag["model"]]["June"]
table("D XGBoost by scenario","Attempts Found Recall GrossINR FlaggedINR",
      [(k,list(v.values())) for k,v in winner["scenario"].items()])
table("D XGBoost feature sensitivity","AP_drop",[(k,[v]) for k,v in sorted(diag["AP_loss"].items(),key=lambda x:-x[1])])
lines += ["Each field was shuffled five times on June rows. Drops are not additive. Shuffling breaks correlations and can create impossible combinations. Treat this as reliance on simulated patterns. Pair counts drift with observation length. Benchmark bounded history variants separately.",
"", "95% payer bootstrap intervals for D XGBoost (1,000 draws, fixed model) span 15.0–24.9% for attempt recall and 22.8–51.9% for value recall. Only four June events involve previously unseen payers. This cannot establish bank performance or generalisation to new accounts.",
"", "## Reproduce", "", "Run train.py, evaluate.py, diagnostics.py and report.py in order from this directory with the backend Python environment and research libraries. The local comparison directory under backend/data/synthetic/india_upi_v1 contains joblib bundles and aligned scores. Each bundle expects its ordered numeric features. Apply predict from train.py and compare with the saved threshold. No serving models were changed."]
(here/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
