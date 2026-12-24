# Detexa India UPI V2

Synthetic research data only. [Measured quality and feature distributions](audit.md) • [SHA-256 checksums](sha256.txt)

From the repository root, use the backend Python environment with NumPy 1.26.4, pandas and PyArrow 19.0.1. Run these commands in sequence to overwrite **only V2** files. Keep Python assertions enabled for the audit.

```powershell
backend/.venv/Scripts/python.exe research/upi/india_v2/generate.py
backend/.venv/Scripts/python.exe research/upi/india_v2/features.py
backend/.venv/Scripts/python.exe research/upi/india_v2/audit.py
```

The local Parquet files under `backend/data/synthetic/india_upi_v2` are ignored by Git. The seed is 20251219. This is a new cohort, separate from V1 and the live dashboard. There is no bank data or calibrated estimate of Indian fraud prevalence.

## Data contract

Each directory 01–12 represents one calendar month of 2025 in Asia/Kolkata. Join its four tables one-to-one on transaction_id. IDs are synthetic keys. Amounts are integer paise, with 100 paise per rupee. Requests range from ₹1 to ₹1,00,000 under a simulation cap. Do not infer a regulatory limit.

- events contains the timestamp, amount, currency, customer, recipient and device IDs, P2P or P2M, initiation, name check and recent device or SIM signals. Unavailable name checks are explicit. Collect is a simulated request channel and does not model date-specific network policies.
- customers, devices and recipients at the root contain static profiles. Day zero is January 1. Negative days precede observation. A recipient maps to one handle. The settlement cluster is a synthetic proxy for a shared account or network link. It is fixed before transactions are sampled. Verification is static.
- results contains a delayed settled flag. Failed fraud attempts count for attempt recall but carry zero settled exposure.
- labels contains private incident IDs, scenarios, opening flags, gross fraud paise and label availability. All legitimate labels mature after 60 days. Every simulated fraud attempt eventually gets confirmed after 1–60 days. This optimistic reporting assumption can exaggerate complaint usefulness. Reports count attempts, including multiple attempts per incident.
- features contains 28 candidate inputs plus the join key. Drop transaction_id. Never supply the private labels, result status, raw IDs or later outcomes as predictors. V1's 54-feature model cannot directly score this schema.

## Feature timing

All windows include the left boundary and exclude the current second. Historical counts include failed attempts. The first observed month starts without prior usage. Treat January as warm-up for a steady-state comparison and report cold-start performance separately.

Payer and recipient volume use 1 hour, 24 hours and 30 days. Pair and payer-device counts use 30 days. Amount ratios divide current paise by the corresponding prior 30-day mean, with neutral ratio 1 for no history. Distinct senders count unique observed customers per recipient in 24 hours. Acceleration divides the last hour's count plus one by the hourly mean over the preceding 23 hours plus one. Confirmations use the trailing 30 days of label availability, including reports on older transactions. Production would require an authorized report feed and access to comparable recipient, cluster, SIM, binding and name verification data.

## Evaluation plan

Use January–August for exploration, September–October for validation and November–December for a locked chronological test. Process history continuously. At any simulated fitting or threshold-selection date use only matured labels. Use complete cohorts ending at least 60 days earlier to prevent early-positive bias. For example, fit through June at September 1, tune on September–October only after December 30, and treat November–December as a retrospective holdout. For a strict prospective November deployment, fit through April at July 1 and tune on mature July–August cohorts by November 1 and keep September–October as history only. Wait for all December labels to mature before final reporting.

Compare payer-only, recipient, complaint/network and merchant/context feature groups at matched false-positive rates and alert budgets. Report opening recall across incidents and separately for single-attempt fraud, P2M, repeat pairs and cold starts. Include PR-AUC, precision, recall, false positives per 100,000 legitimate requests, calibration and settled fraud value recall. Resample incidents and customer groups for uncertainty. Do not use flagged value as realized savings.

## Simulation limits

Campaigns rotate monthly and incident sizes are capped at four attempts within an hour. Each incident stays within a month. Shared devices, verified merchant compromise, rent-like transfers, tuition, medical and retail extremes overlap with ordinary traffic. Payment purpose is latent. SIM and binding signals are noisy request observations, not complete lifecycle logs. No fund forwarding graph, missing complaints, chargebacks or true customer losses are modeled. The distribution shifts by construction. Feature separation may reflect generator rules. Validate against a separately governed real cohort before any operational use.
