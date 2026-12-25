# Feedback-driven retraining

Run from the backend directory in the backend Python environment. Use a separate
training host so XGBoost and Isolation Forest do not compete with live scoring.
Use the same trusted model directory as serving, the original IEEE-CIS CSV files,
and a read-only database connection configured through DATABASE_URL. The feedback
table comes from Alembic migration 0003_alert_feedback_table.

```sh
python ../scripts/retrain.py --dry-run
python ../scripts/retrain.py --replay
```

The default run evaluates and discards the challenger. Replay simulates reviews
of all training payments flagged at the current validation F1 threshold. It adds
ten trees to a copy of the champion using those alerts plus a seeded 8% background
sample and tunes the new cutoff on late validation. Real analyst runs refit the
full model. The replay outcomes are already
known to the champion, so replay demonstrates the workflow and cannot establish
the value of new analyst labels. Replay cannot promote a model.

Only alerts linked to transactions contribute feedback. The last verdict for
each reference wins. Numeric references and IEEE-prefixed IDs are matched to
IEEE-CIS IDs. Reserve this namespace for that dataset. Validation and test IDs
are excluded. Other payments enter training with available fields and cold-start
history. Missing IEEE-CIS timestamps stay missing. The reported time ranges
cover only dated rows. Reviewed rows have twice the usual XGBoost sample weight.
The original causal windows and both evaluation partitions stay fixed.

## Release and recovery

Both serialized pipelines are scored on the same chronological test rows using
their own validation F1 thresholds. Review the two metric dictionaries, the
feedback mix and the configured INR error costs. An improvement in ROC-AUC or
average precision must occur without regression in either ranking metric, recall,
false positive rate or estimated cost. Both analyst verdict classes are required.
The IEEE-CIS comparison does not validate live UPI performance. For recent
feedback, check a subsequent independent window of confirmed outcomes before
requesting deployment. Repeated decisions on one test set risk overfitting.

```sh
python ../scripts/retrain.py --promote
python ../scripts/retrain.py --rollback
```

Promotion retrains and checks a fresh candidate. A successful publication writes
a complete bundle inside the saved directory under .releases and atomically
switches active.json. The original files remain in place. Rollback switches to
the previous bundle. Restart all API and stream worker processes after either
change. They resolve the pointer only at startup. Use persistent shared storage
for these releases. Never load a pickle from an untrusted source.
