"""Leakage-safe adapter and compatibility auditor for IEEE-CIS Fraud Detection (Vesta).

CRITICAL DESIGN PRINCIPLES:
1. Do NOT invent or silently fabricate unavailable Detexa features (balances,
   credit scores, EMI, biometrics, IP telemetry, or failed authentication counts).
   Unavailable features remain explicit `NaN` or are excluded from adapter feature sets.
2. All causal historical features at timestamp `t` use strictly earlier events `< t`.
   Same-second and future events are never leaked into prior history.
3. Chronological splits enforce strict timestamp separation (`train < val < test`)
   and audit entity-proxy overlap across split boundaries.
4. PaySim v3 zero-shot cross-dataset inference is explicitly audited and rejected
   when semantic compatibility (payment rails, receiver accounts, currency) fails.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REQUIRED_IEEE_TX_COLUMNS = (
    "TransactionID",
    "TransactionDT",
    "TransactionAmt",
    "ProductCD",
    "isFraud",
)

UNAVAILABLE_DETEXA_FEATURES: Tuple[str, ...] = (
    "account_balance",
    "log_account_balance",
    "amount_to_balance_ratio",
    "credit_score",
    "has_loan",
    "emi_amount",
    "log_emi_amount",
    "emi_to_balance_ratio",
    "amount_to_emi_ratio",
    "typing_speed",
    "mouse_velocity",
    "failed_logins",
    "is_vpn",
    "is_tor",
    "risk_combo",
    "distinct_ips_15m",
    "failed_auth_5m",
    "failed_auth_1h",
    "consecutive_failures",
    "high_risk_flags_24h",
    "graph_shared_ip_users",
    "graph_shared_device_frauds",
    "graph_shared_ip_frauds",
    "graph_fraud_ring_size",
    "graph_is_ip_shared",
    "graph_risk_score",
)

MAPPED_DETEXA_FEATURES: Tuple[str, ...] = (
    "transaction_amount",
    "log_transaction_amount",
    "transaction_amount_sq",
    "transaction_hour",
    "hour_sin",
    "hour_cos",
    "is_night_txn",
    "cust_txn_count_prior",
    "cust_avg_amount_prior",
    "cust_amount_diff_from_avg",
    "cust_amount_ratio_to_avg",
    "cust_time_since_last_txn_hours",
    "cust_channel_change",
    "cust_type_change",
    "device_change",
    "velocity_1m",
    "velocity_5m",
    "velocity_15m",
    "velocity_1h",
    "velocity_24h",
    "rolling_amount_1h",
    "avg_amount_1h",
    "max_amount_1h",
    "rolling_amount_24h",
    "avg_amount_24h",
    "amount_deviation_ratio",
    "distinct_merchants_1h",
    "distinct_categories_1h",
    "distinct_devices_15m",
    "is_foreign_transaction",
    "graph_shared_device_users",
    "graph_is_device_shared",
)


def validate_ieee_cis_tables(
    tx_df: pd.DataFrame,
    id_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Validate IEEE-CIS transaction & optional identity tables and return a quality summary."""
    missing_req = [c for c in REQUIRED_IEEE_TX_COLUMNS if c not in tx_df.columns]
    if missing_req:
        raise ValueError(f"Missing required IEEE-CIS transaction columns: {missing_req}")
    if len(tx_df) == 0:
        raise ValueError("Transaction DataFrame is empty.")
    if not tx_df["TransactionID"].is_unique:
        raise ValueError("TransactionID must be unique in transaction table.")
    if tx_df["TransactionDT"].isna().any():
        raise ValueError("TransactionDT contains missing values.")
    if (tx_df["TransactionAmt"] < 0).any():
        raise ValueError("TransactionAmt contains negative values.")

    valid_labels = set(tx_df["isFraud"].dropna().unique())
    if not valid_labels.issubset({0, 1}):
        raise ValueError(f"isFraud must be binary {{0, 1}}, found {sorted(valid_labels)}")

    id_coverage = 0.0
    if id_df is not None:
        if "TransactionID" not in id_df.columns:
            raise ValueError("Identity table missing required join column 'TransactionID'.")
        if not id_df["TransactionID"].is_unique:
            raise ValueError("TransactionID must be unique in identity table.")
        matched = tx_df["TransactionID"].isin(set(id_df["TransactionID"]))
        id_coverage = float(matched.mean())

    n_rows = int(len(tx_df))
    n_fraud = int(tx_df["isFraud"].sum())
    dt_min = float(tx_df["TransactionDT"].min())
    dt_max = float(tx_df["TransactionDT"].max())
    return {
        "row_count": n_rows,
        "fraud_count": n_fraud,
        "legit_count": n_rows - n_fraud,
        "fraud_prevalence": float(n_fraud / n_rows),
        "dt_min_seconds": dt_min,
        "dt_max_seconds": dt_max,
        "time_span_days": float((dt_max - dt_min) / 86400.0),
        "identity_coverage": id_coverage,
        "duplicate_dt_rate": float(1.0 - tx_df["TransactionDT"].nunique() / n_rows),
    }


def merge_ieee_cis_tables(
    tx_df: pd.DataFrame,
    id_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Left-join transaction and identity tables on TransactionID and sort chronologically."""
    validate_ieee_cis_tables(tx_df, id_df)
    if id_df is not None:
        merged = tx_df.merge(id_df, on="TransactionID", how="left", validate="one_to_one")
    else:
        merged = tx_df.copy()
    return merged.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)


def build_entity_proxy(df: pd.DataFrame) -> pd.Series:
    """Construct a conservative card-address-email entity proxy without fabricating missing IDs.

    Rows where all proxy attributes (`card1`, `card2`, `addr1`, `P_emaildomain`) are missing
    receive an isolated per-row key (`__UNLINKED__<TransactionID>`) so cold-start rows are
    never falsely merged into one synthetic customer.
    """
    card1 = df["card1"].astype("string").fillna("") if "card1" in df.columns else pd.Series("", index=df.index, dtype="string")
    card2 = df["card2"].astype("string").fillna("") if "card2" in df.columns else pd.Series("", index=df.index, dtype="string")
    addr1 = df["addr1"].astype("string").fillna("") if "addr1" in df.columns else pd.Series("", index=df.index, dtype="string")
    p_email = df["P_emaildomain"].astype("string").fillna("") if "P_emaildomain" in df.columns else pd.Series("", index=df.index, dtype="string")

    all_empty = (card1 == "") & (card2 == "") & (addr1 == "") & (p_email == "")
    composite = card1 + "|" + card2 + "|" + addr1 + "|" + p_email
    unlinked = "__UNLINKED__" + df["TransactionID"].astype("string")
    return composite.where(~all_empty, unlinked)


def split_chronological_with_entity_audit(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Split sorted transactions chronologically with exact timestamp boundaries (no same-second leakage)."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.0.")

    df_s = df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)
    n = len(df_s)
    if n < 10:
        raise ValueError(f"Need at least 10 rows for 3-way chronological split, got {n}.")

    dt_vals = df_s["TransactionDT"].to_numpy(dtype=np.float64)
    raw_cut1 = dt_vals[int(n * train_frac)]
    raw_cut2 = dt_vals[int(n * (train_frac + val_frac))]

    train_df = df_s[df_s["TransactionDT"] < raw_cut1].copy().reset_index(drop=True)
    val_df = df_s[(df_s["TransactionDT"] >= raw_cut1) & (df_s["TransactionDT"] < raw_cut2)].copy().reset_index(drop=True)
    test_df = df_s[df_s["TransactionDT"] >= raw_cut2].copy().reset_index(drop=True)

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError("Chronological timestamp cutoffs produced an empty split; check TransactionDT distribution.")

    assert float(train_df["TransactionDT"].max()) < float(val_df["TransactionDT"].min())
    assert float(val_df["TransactionDT"].max()) < float(test_df["TransactionDT"].min())

    tr_ent = set(build_entity_proxy(train_df))
    va_ent = set(build_entity_proxy(val_df))
    te_ent = set(build_entity_proxy(test_df))

    audit = {
        "train_rows": int(len(train_df)),
        "train_fraud": int(train_df["isFraud"].sum()),
        "train_prevalence": float(train_df["isFraud"].mean()),
        "val_rows": int(len(val_df)),
        "val_fraud": int(val_df["isFraud"].sum()),
        "val_prevalence": float(val_df["isFraud"].mean()),
        "test_rows": int(len(test_df)),
        "test_fraud": int(test_df["isFraud"].sum()),
        "test_prevalence": float(test_df["isFraud"].mean()),
        "train_max_dt": float(train_df["TransactionDT"].max()),
        "val_min_dt": float(val_df["TransactionDT"].min()),
        "val_max_dt": float(val_df["TransactionDT"].max()),
        "test_min_dt": float(test_df["TransactionDT"].min()),
        "val_entity_overlap_with_train_rate": float(len(va_ent & tr_ent) / max(len(va_ent), 1)),
        "test_entity_overlap_with_train_val_rate": float(len(te_ent & (tr_ent | va_ent)) / max(len(te_ent), 1)),
        "entity_leakage_warning": (
            "Vesta chargeback aggregation can mark sequential transactions of a compromised entity proxy "
            "as fraud; evaluate both standard chronological test and entity-disjoint holdout sensitivity."
        ),
    }
    return train_df, val_df, test_df, audit


def build_causal_detexa_mapped_features(
    df: pd.DataFrame,
    train_max_dt: Optional[float] = None,
) -> pd.DataFrame:
    """Compute strictly causal (< TransactionDT) Detexa-mapped features for IEEE-CIS.

    Unavailable Detexa features (balances, credit score, EMI, biometrics, IP, failed auth)
    are explicitly preserved as `NaN` (never fabricated).
    """
    df_s = df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)
    n = len(df_s)

    dts = df_s["TransactionDT"].to_numpy(dtype=np.float64)
    amts = np.maximum(df_s["TransactionAmt"].to_numpy(dtype=np.float64), 0.0)
    prods = df_s["ProductCD"].astype("string").fillna("MISSING").to_numpy()
    entities = build_entity_proxy(df_s).to_numpy()

    dev_type = (
        df_s["DeviceType"].astype("string").to_numpy()
        if "DeviceType" in df_s.columns
        else np.array([pd.NA] * n, dtype=object)
    )
    dev_info = (
        df_s["DeviceInfo"].astype("string").str.strip().str.lower().to_numpy()
        if "DeviceInfo" in df_s.columns
        else np.array([pd.NA] * n, dtype=object)
    )
    r_email = (
        df_s["R_emaildomain"].astype("string").str.strip().str.lower().to_numpy()
        if "R_emaildomain" in df_s.columns
        else np.array([pd.NA] * n, dtype=object)
    )

    # Fit majority billing country (addr2) strictly on training rows if provided
    if "addr2" in df_s.columns:
        addr2_series = df_s["addr2"]
        fit_mask = (dts <= train_max_dt) if train_max_dt is not None else np.ones(n, dtype=bool)
        valid_train_addr2 = addr2_series.loc[fit_mask].dropna()
        mode_addr2 = valid_train_addr2.mode().iloc[0] if len(valid_train_addr2) > 0 else np.nan
        is_foreign = np.where(
            addr2_series.isna() | pd.isna(mode_addr2),
            np.nan,
            (addr2_series != mode_addr2).astype(np.float32),
        ).astype(np.float32)
    else:
        is_foreign = np.full(n, np.nan, dtype=np.float32)

    rel_hour = ((dts % 86400.0) / 3600.0).astype(np.float32)
    hour_sin = np.sin(2.0 * np.pi * rel_hour / 24.0).astype(np.float32)
    hour_cos = np.cos(2.0 * np.pi * rel_hour / 24.0).astype(np.float32)
    is_night = np.where((rel_hour < 6.0) | (rel_hour >= 22.0), 1.0, 0.0).astype(np.float32)

    out: Dict[str, np.ndarray] = {
        "transaction_amount": amts.astype(np.float32),
        "log_transaction_amount": np.log1p(amts).astype(np.float32),
        "transaction_amount_sq": (amts ** 2).astype(np.float32),
        "transaction_hour": rel_hour,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "is_night_txn": is_night,
        "is_foreign_transaction": is_foreign,
    }
    for col in MAPPED_DETEXA_FEATURES:
        if col not in out:
            out[col] = np.full(n, np.nan, dtype=np.float32)
    for col in UNAVAILABLE_DETEXA_FEATURES:
        out[col] = np.full(n, np.nan, dtype=np.float32)

    # Strictly-prior (< TransactionDT) grouping by exact TransactionDT batch so same-second rows never leak
    entity_state: Dict[str, Dict[str, Any]] = {}
    device_users: Dict[str, set] = {}

    i = 0
    while i < n:
        cur_dt = dts[i]
        j = i + 1
        while j < n and dts[j] == cur_dt:
            j += 1

        # 1. Read prior state ONLY (< cur_dt) for all rows in [i, j)
        for idx in range(i, j):
            ent = str(entities[idx])
            amt = float(amts[idx])
            prod = str(prods[idx])
            dt_v = None if pd.isna(dev_type[idx]) else str(dev_type[idx])
            di_v = None if pd.isna(dev_info[idx]) else str(dev_info[idx])

            st = entity_state.get(ent)
            if st is None:
                out["cust_txn_count_prior"][idx] = 0.0
                out["cust_type_change"][idx] = 0.0
                out["velocity_1m"][idx] = 0.0
                out["velocity_5m"][idx] = 0.0
                out["velocity_15m"][idx] = 0.0
                out["velocity_1h"][idx] = 0.0
                out["velocity_24h"][idx] = 0.0
                out["rolling_amount_1h"][idx] = 0.0
                out["rolling_amount_24h"][idx] = 0.0
                out["distinct_categories_1h"][idx] = 0.0
            else:
                cnt = st["count"]
                avg_amt = st["sum_amt"] / cnt
                out["cust_txn_count_prior"][idx] = float(cnt)
                out["cust_avg_amount_prior"][idx] = float(avg_amt)
                out["cust_amount_diff_from_avg"][idx] = float(amt - avg_amt)
                out["cust_amount_ratio_to_avg"][idx] = float(amt / (avg_amt + 1e-6))
                out["cust_time_since_last_txn_hours"][idx] = float((cur_dt - st["last_dt"]) / 3600.0)
                out["cust_type_change"][idx] = 1.0 if prod != st["last_prod"] else 0.0

                if dt_v is not None and st["last_dev_type"] is not None:
                    out["cust_channel_change"][idx] = 1.0 if dt_v != st["last_dev_type"] else 0.0
                if di_v is not None and st["last_dev_info"] is not None:
                    out["device_change"][idx] = 1.0 if di_v != st["last_dev_info"] else 0.0

                # Prune 24h deque strictly to [cur_dt - 86400, cur_dt)
                dq: deque = st["dq_24h"]
                cutoff_24h = cur_dt - 86400.0
                while dq and dq[0][0] < cutoff_24h:
                    dq.popleft()

                v1m = v5m = v15m = v1h = v24h = 0
                sum1h = sum24h = 0.0
                max1h = np.nan
                cats1h = set()
                merchs1h = set()
                devs15m = set()

                for ev_dt, ev_amt, ev_prod, ev_rem, ev_di in dq:
                    age = cur_dt - ev_dt
                    v24h += 1
                    sum24h += ev_amt
                    if age <= 3600.0:
                        v1h += 1
                        sum1h += ev_amt
                        max1h = ev_amt if np.isnan(max1h) else max(max1h, ev_amt)
                        cats1h.add(ev_prod)
                        if ev_rem is not None:
                            merchs1h.add(ev_rem)
                    if age <= 900.0:
                        v15m += 1
                        if ev_di is not None:
                            devs15m.add(ev_di)
                    if age <= 300.0:
                        v5m += 1
                    if age <= 60.0:
                        v1m += 1

                out["velocity_1m"][idx] = float(v1m)
                out["velocity_5m"][idx] = float(v5m)
                out["velocity_15m"][idx] = float(v15m)
                out["velocity_1h"][idx] = float(v1h)
                out["velocity_24h"][idx] = float(v24h)
                out["rolling_amount_1h"][idx] = float(sum1h)
                out["rolling_amount_24h"][idx] = float(sum24h)
                out["distinct_categories_1h"][idx] = float(len(cats1h))

                if v1h > 0:
                    avg1h = sum1h / v1h
                    out["avg_amount_1h"][idx] = float(avg1h)
                    out["max_amount_1h"][idx] = float(max1h)
                    out["amount_deviation_ratio"][idx] = float(amt / (avg1h + 1e-6))
                if v24h > 0:
                    out["avg_amount_24h"][idx] = float(sum24h / v24h)
                if not pd.isna(r_email[idx]):
                    out["distinct_merchants_1h"][idx] = float(len(merchs1h))
                if di_v is not None:
                    out["distinct_devices_15m"][idx] = float(len(devs15m))

            if di_v is not None:
                prior_users = device_users.get(di_v, set())
                out["graph_shared_device_users"][idx] = float(len(prior_users))
                out["graph_is_device_shared"][idx] = 1.0 if len(prior_users) > 1 else 0.0

        # 2. Commit all rows in [i, j) AFTER reading features for step cur_dt
        for idx in range(i, j):
            ent = str(entities[idx])
            amt = float(amts[idx])
            prod = str(prods[idx])
            dt_v = None if pd.isna(dev_type[idx]) else str(dev_type[idx])
            di_v = None if pd.isna(dev_info[idx]) else str(dev_info[idx])
            rem_v = None if pd.isna(r_email[idx]) else str(r_email[idx])

            st = entity_state.get(ent)
            if st is None:
                st = {
                    "count": 0,
                    "sum_amt": 0.0,
                    "last_dt": cur_dt,
                    "last_prod": prod,
                    "last_dev_type": dt_v,
                    "last_dev_info": di_v,
                    "dq_24h": deque(),
                }
                entity_state[ent] = st
            st["count"] += 1
            st["sum_amt"] += amt
            st["last_dt"] = cur_dt
            st["last_prod"] = prod
            if dt_v is not None:
                st["last_dev_type"] = dt_v
            if di_v is not None:
                st["last_dev_info"] = di_v
                device_users.setdefault(di_v, set()).add(ent)
            st["dq_24h"].append((cur_dt, amt, prod, rem_v, di_v))

        i = j

    ordered_cols = list(MAPPED_DETEXA_FEATURES) + list(UNAVAILABLE_DETEXA_FEATURES)
    return pd.DataFrame(out, columns=ordered_cols, index=df_s.index)


def assess_paysim_v3_compatibility(df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Formally assess whether frozen PaySim v3 (27 features) can score IEEE-CIS zero-shot.

    Result is structurally `compatible = False`: PaySim v3 depends on mobile-money
    `type_{CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER}` and recipient-account `nameDest`
    (`M*` merchant vs `C*` customer account) history, none of which exist with equivalent
    semantics in IEEE-CIS e-commerce card-not-present transactions.
    """
    issues: List[str] = [
        "Transaction taxonomy mismatch: PaySim v3 requires {CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER}; "
        "IEEE-CIS uses e-commerce ProductCD {W, H, C, S, R} without cash-in/cash-out/P2P-transfer semantics.",
        "Missing destination/recipient account entity: PaySim v3 relies on `dest_prev_tx_count`, "
        "`dest_prev_total_amount`, `dest_prev_unique_orig_count`, `dest_prev_*_share`, and `dest_is_merchant` "
        "(14 of 27 features). IEEE-CIS has no unique recipient bank/merchant account identifier (`R_emaildomain` "
        "is an email provider missing on ~76.8% of transactions, not a payee account).",
        "Currency and monetary scale mismatch: PaySim amounts represent simulated mobile-money units "
        "(median ~74,872; fraud cap 10,000,000); IEEE-CIS `TransactionAmt` is real USD e-commerce card spend.",
    ]
    if df is not None:
        present_cols = set(df.columns)
        missing_paysim_raw = sorted({"step", "type", "amount", "nameOrig", "nameDest"} - present_cols)
    else:
        missing_paysim_raw = ["amount", "nameDest", "nameOrig", "step", "type"]

    return {
        "source_model": "paysim_xgboost_v3 (F_stable_engineered, 27 features)",
        "target_dataset": "IEEE-CIS Fraud Detection (Vesta)",
        "zero_shot_inference_valid": False,
        "recommended_action": (
            "REJECT zero-shot PaySim v3 evaluation on IEEE-CIS; train and validate an independent "
            "IEEE-CIS adapter model strictly on chronological IEEE-CIS splits without forcing invalid mappings."
        ),
        "missing_paysim_raw_columns": missing_paysim_raw,
        "semantic_incompatibilities": issues,
    }
