# Detexa India UPI V1

A synthetic domestic outgoing-payment cohort for replay, feature engineering and offline experiments. No real customer records, credentials or bank identifiers. [Audit](audit.md) · [Checksums](manifest.json)

## Reproduction

From the repository root with the backend environment, run the following in order. These scripts regenerate the V1 files in backend/data/synthetic/india_upi_v1. Keep a copy before changing the seed. CSVs stay local under the existing Git ignore rules.

```powershell
backend/.venv/Scripts/python.exe research/upi/india/generate.py
backend/.venv/Scripts/python.exe research/upi/india/audit.py
```

## Scope and assumptions

The [Government of India summary of NPCI data, section IV](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2257087&lang=1&reg=1) reports a 63% merchant share by volume and 71% person-to-person share by value for H1 2025. These are broad design targets. This cohort includes failed attempts and compares requested amounts, so the denominators can differ. All other distributions, fraud incidence and label lags are simulation assumptions. No source microdata was used.

Over six months customers have different payment intensity, spending scale, favourite contacts and shops, usage hours and handset changes. The payment mix includes merchant categories, round amounts, a long right tail and a modest early-month spending effect. Some users enrol later, others already banked before observation. The initial history is left-censored. Banks and accounts are anonymous integer keys. Payees use a separate namespace, so transfers cannot be followed through subsequent cash-outs. The sample includes neither a full ledger nor reversals, recoveries or verified net losses.

Incident types are assigned before transaction context is drawn. Impersonation and investment scams shift transfers toward unfamiliar recipients and larger amounts. Account takeover raises secondary-device use and failed attempts. Merchant scams and misdirected QR payments favour their corresponding payment contexts. Other fraud intentionally has weak observable signals. Ordinary traffic also includes bursts, shared devices and payments into overlapping recipient pools. These simplified scenarios do not model conversations, authentication evidence, or genuine adjudication. Generated features may reveal the simulator's assumptions. A new random seed tests repeatability within this generator only.

## Data contract

- **events.csv** is the authorisation request stream, ordered by IST (+05:30). Divide amount_paise by 100 for rupees. The ₹1–₹100,000 range is a simulation choice. Never treat IDs as numeric predictors.
- **customers.csv**, **recipients.csv** and **devices.csv** are stable dimension tables. Join by the corresponding ID. A device can be shared.
- **results.csv** contains delayed settlement or failure status. Only earlier visible outcomes may enter history.
- **labels.csv** holds private simulation truth. The target is attempted fraud, including failed attempts. Gross fraud sums only settled fraudulent payments. Exclude incident ID, scenario, result, label timing and gross amount from predictors. Use the 45-day mature cohort for fitting to avoid preferentially including fast positive labels.
- **features.csv** uses transaction_id as its join key. Windows cover [event time minus duration, event time). Counts refer to attempts except known_failures_24h, which uses result time. Recipient counts span all payers. Cold starts have gap −1 and mean and ratio zero. Unfamiliar device requires prior payer history. A new recipient includes cold starts. Account age is elapsed days since simulated opening.

## Before modelling

Split by event time. January–April development, May validation and June descriptive comparison are retrospective cohorts. For walk-forward evaluation at any date, restrict supervised fitting to fully matured labels and continue replaying intervening unlabelled events. Do not treat all January–April labels as available on May 1. Use a warm-up period and report new accounts separately. Compare context-only, historical, and recipient/device feature sets on identical rows. Evaluate by incident and scenario as well as transaction, with false-alert budgets and gross value recall. Independent labelled partner data is required to estimate real-world performance.
