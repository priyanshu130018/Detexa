"""
app/features/shared_features.py
─────────────────────────────────────────────────────────────────────────────
Single authoritative IEEE-CIS + streaming feature definition & computation module.
Used by BOTH:
  - Training & offline batch preprocessing (data_preprocessor.py / train_banking_fraud_model.py)
  - Online & streaming feature construction (UnifiedFraudFeatureBuilder / FraudScoringOperator / FraudInferenceService)

Zero duplicated feature formulas and unified cold-start defaults:
  - prior transaction count  = 0.0
  - prior average amount     = 0.0
  - time since last txn      = 168.0 hours (604800.0 seconds)
  - rolling window stats     = 0.0 (deviation ratio = 1.0)
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import zlib

import numpy as np
import pandas as pd

# ── Single Authoritative USD -> INR Conversion Constant ──────────────────────
USD_TO_INR_RATE: float = 83.5

_SYNTHETIC_INDIAN_CITIES: Tuple[Tuple[str, str], ...] = (
    ("Mumbai", "Maharashtra"),
    ("Bengaluru", "Karnataka"),
    ("New Delhi", "Delhi"),
    ("Hyderabad", "Telangana"),
    ("Pune", "Maharashtra"),
    ("Chennai", "Tamil Nadu"),
    ("Kolkata", "West Bengal"),
    ("Ahmedabad", "Gujarat"),
    ("Jaipur", "Rajasthan"),
)
_SYNTHETIC_STATE_TO_CITY: Dict[str, str] = {}
for _city_name, _state_name in _SYNTHETIC_INDIAN_CITIES:
    _SYNTHETIC_STATE_TO_CITY.setdefault(_state_name.lower(), _city_name)

_SYNTHETIC_UPI_HANDLES: Tuple[str, ...] = ("okicici", "ybl", "oksbi", "okhdfcbank", "paytm")
_SYNTHETIC_PAYMENT_MODES: Tuple[str, ...] = ("UPI", "IMPS", "NEFT", "UPI", "Credit_Card")
_PRODUCT_CD_TO_PAYMENT_MODE: Dict[str, str] = {
    "W": "UPI",
    "S": "UPI",
    "H": "IMPS",
    "R": "Net_Banking",
    "C": "Credit_Card",
}

# ── Unified Cold-Start Defaults ───────────────────────────────────────────────
COLD_START_COUNT: float = 0.0
COLD_START_AVG_AMOUNT: float = 0.0
COLD_START_TIME_SINCE_LAST_HOURS: float = 168.0
COLD_START_SECONDS_SINCE_LAST: float = COLD_START_TIME_SINCE_LAST_HOURS * 3600.0  # 604800.0
COLD_START_ROLLING_AMOUNT: float = 0.0
COLD_START_MAX_AMOUNT: float = 0.0
COLD_START_DEVIATION_RATIO: float = 1.0
COLD_START_AMOUNT_DIFF: float = 0.0

# ── Target & Identifier Columns Excluded from Model Features ──────────────────
EXCLUDED_COLUMNS: Tuple[str, ...] = (
    "isFraud",
    "TransactionID",
    "TransactionDT",
    "is_fraud",
    "transaction_id",
    "transaction_status",
    "label",
    "fraud_score",
    "risk_level",
    "decision",
)
EXCLUDED_COLUMN_SET = frozenset(EXCLUDED_COLUMNS)

# ── Raw IEEE-CIS Column Schema ────────────────────────────────────────────────
RAW_IEEE_CARD_COLUMNS: Tuple[str, ...] = tuple(f"card{i}" for i in range(1, 7))
RAW_IEEE_ADDR_COLUMNS: Tuple[str, ...] = ("addr1", "addr2")
RAW_IEEE_EMAIL_COLUMNS: Tuple[str, ...] = ("P_emaildomain", "R_emaildomain")
RAW_IEEE_C_COLUMNS: Tuple[str, ...] = tuple(f"C{i}" for i in range(1, 15))
RAW_IEEE_D_COLUMNS: Tuple[str, ...] = tuple(f"D{i}" for i in range(1, 16))
RAW_IEEE_M_COLUMNS: Tuple[str, ...] = tuple(f"M{i}" for i in range(1, 10))
RAW_IEEE_V_COLUMNS: Tuple[str, ...] = tuple(f"V{i}" for i in range(1, 340))
RAW_IEEE_DEVICE_COLUMNS: Tuple[str, ...] = ("DeviceType", "DeviceInfo")

REQUIRED_IEEE_FEATURE_COLUMNS: Tuple[str, ...] = (
    ("TransactionAmt", "ProductCD")
    + RAW_IEEE_CARD_COLUMNS
    + RAW_IEEE_ADDR_COLUMNS
    + RAW_IEEE_EMAIL_COLUMNS
    + RAW_IEEE_C_COLUMNS
    + RAW_IEEE_D_COLUMNS
    + RAW_IEEE_M_COLUMNS
    + RAW_IEEE_V_COLUMNS
    + RAW_IEEE_DEVICE_COLUMNS
)
REQUIRED_IEEE_FEATURE_SET = frozenset(REQUIRED_IEEE_FEATURE_COLUMNS)

IEEE_CATEGORICAL_COLUMNS: Tuple[str, ...] = (
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
) + RAW_IEEE_M_COLUMNS
IEEE_CATEGORICAL_SET = frozenset(IEEE_CATEGORICAL_COLUMNS)

HIGH_CARDINALITY_COLUMNS: Tuple[str, ...] = (
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceInfo",
)

CAUSAL_VELOCITY_COLUMNS: Tuple[str, ...] = (
    "log_transaction_amount",
    "amt_cents",
    "transaction_hour",
    "hour_sin",
    "hour_cos",
    "is_night_txn",
    "cust_txn_count_prior",
    "cust_avg_amount_prior",
    "cust_amount_diff_from_avg",
    "cust_amount_ratio_to_avg",
    "cust_time_since_last_txn_hours",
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
)
CAUSAL_VELOCITY_SET = frozenset(CAUSAL_VELOCITY_COLUMNS)


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if _is_missing(val):
        return default
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def convert_usd_to_inr(amount_usd: float) -> float:
    """Convert IEEE-CIS USD TransactionAmt to INR using the single USD_TO_INR_RATE constant."""
    return round(float(max(float(amount_usd), 0.0)) * USD_TO_INR_RATE, 2)


def convert_inr_to_usd(amount_inr: float) -> float:
    """Convert INR display/form amount to IEEE-CIS USD TransactionAmt scale using USD_TO_INR_RATE."""
    return round(float(max(float(amount_inr), 0.0)) / USD_TO_INR_RATE, 4)


def _deterministic_seed_int(seed_text: str) -> int:
    return int(zlib.crc32(seed_text.encode("utf-8")) & 0xFFFFFFFF)


def derive_synthetic_city_for_state(state: Optional[str], seed_text: str) -> Tuple[str, str]:
    """Deterministically resolve synthetic Indian (city, state) display pair."""
    if state and str(state).strip():
        state_clean = str(state).strip()
        matched_city = _SYNTHETIC_STATE_TO_CITY.get(state_clean.lower())
        if matched_city:
            return matched_city, state_clean
    idx = _deterministic_seed_int(seed_text or "detexa") % len(_SYNTHETIC_INDIAN_CITIES)
    city_name, default_state = _SYNTHETIC_INDIAN_CITIES[idx]
    return city_name, (str(state).strip() if state and str(state).strip() else default_state)


def derive_synthetic_vpa(seed_text: str) -> str:
    """Deterministically generate a synthetic UPI VPA handle for Indian display layers."""
    clean = "".join(ch.lower() for ch in (seed_text or "custdetexa") if ch.isalnum())[:12] or "custdetexa"
    bank = _SYNTHETIC_UPI_HANDLES[_deterministic_seed_int(seed_text or clean) % len(_SYNTHETIC_UPI_HANDLES)]
    return f"{clean}@{bank}"


def enrich_indian_display_fields(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Synthetic Indian ingest enrichment layer:
    1. Converts raw IEEE-CIS USD `TransactionAmt` -> INR display/storage `amount` using `USD_TO_INR_RATE`
       (and inversely populates USD-scale `TransactionAmt` when given INR input without `TransactionAmt`).
    2. Adds synthetic Indian display fields (`payment_mode`, `city`, `state`, `vpa`) without mutating
       model-trained IEEE-CIS categorical semantics beyond fallback mapping.
    """
    enriched = dict(payload)

    raw_txn_amt = _safe_float(enriched.get("TransactionAmt"))
    raw_inr_amt = _safe_float(enriched.get("transaction_amount"))
    if raw_inr_amt is None:
        raw_inr_amt = _safe_float(enriched.get("amount"))
    if raw_inr_amt is None:
        raw_inr_amt = _safe_float(enriched.get("Amount"))

    cur = str(enriched.get("currency") or "").strip().upper()

    if raw_txn_amt is not None and raw_txn_amt > 0.0:
        if cur == "USD" or raw_inr_amt is None:
            inr_val = convert_usd_to_inr(raw_txn_amt)
            enriched["amount"] = inr_val
            enriched["transaction_amount"] = inr_val
            enriched["TransactionAmt"] = float(raw_txn_amt)
            enriched["currency"] = "INR"
        else:
            enriched["amount"] = float(raw_inr_amt)
            enriched["transaction_amount"] = float(raw_inr_amt)
            enriched["TransactionAmt"] = float(raw_txn_amt)
            enriched["currency"] = cur or "INR"
    elif raw_inr_amt is not None and raw_inr_amt > 0.0:
        if cur == "USD":
            inr_val = convert_usd_to_inr(raw_inr_amt)
            enriched["amount"] = inr_val
            enriched["transaction_amount"] = inr_val
            enriched["currency"] = "INR"
        else:
            enriched["amount"] = float(raw_inr_amt)
            enriched["transaction_amount"] = float(raw_inr_amt)
            enriched["currency"] = "INR"

    seed_parts = (
        str(enriched.get("transaction_ref") or enriched.get("transaction_id") or enriched.get("TransactionID") or ""),
        str(enriched.get("customer_id") or enriched.get("user_id") or enriched.get("card1") or ""),
        str(enriched.get("addr1") or enriched.get("P_emaildomain") or ""),
    )
    seed_text = "|".join(p for p in seed_parts if p) or "detexa-default"
    seed_int = _deterministic_seed_int(seed_text)

    explicit_mode = enriched.get("payment_mode") or enriched.get("transaction_type")
    if explicit_mode and str(explicit_mode).strip():
        mode = str(explicit_mode).strip()
    else:
        product_cd = str(enriched.get("ProductCD") or "").strip().upper()
        mode = _PRODUCT_CD_TO_PAYMENT_MODE.get(
            product_cd,
            _SYNTHETIC_PAYMENT_MODES[seed_int % len(_SYNTHETIC_PAYMENT_MODES)],
        )
    enriched["payment_mode"] = mode

    explicit_city = enriched.get("city") or enriched.get("geo_city")
    resolved_city, _resolved_state = derive_synthetic_city_for_state(
        enriched.get("state"),
        seed_text,
    )
    enriched["city"] = str(explicit_city).strip() if explicit_city and str(explicit_city).strip() else resolved_city

    explicit_vpa = enriched.get("vpa")
    if explicit_vpa and str(explicit_vpa).strip():
        enriched["vpa"] = str(explicit_vpa).strip()
    else:
        vpa_seed = str(
            enriched.get("customer_id")
            or enriched.get("user_id")
            or enriched.get("card1")
            or enriched.get("transaction_ref")
            or seed_text
        )
        enriched["vpa"] = derive_synthetic_vpa(vpa_seed)

    enriched["synthetic_indian_enrichment"] = True
    return enriched


def extract_amount(payload: Mapping[str, Any]) -> float:
    """Extract non-negative TransactionAmt consistently across training and serving."""
    for key in ("TransactionAmt", "transaction_amount", "amount", "Amount"):
        if key in payload:
            parsed = _safe_float(payload[key])
            if parsed is not None:
                return float(max(parsed, 0.0))
    return 0.0


def extract_hour_of_day(payload: Mapping[str, Any], timestamp: Optional[float] = None) -> float:
    """
    Compute fractional hour-of-day [0.0, 24.0) matching training's (TransactionDT % 86400) / 3600.
    """
    dt_val = _safe_float(payload.get("TransactionDT"))
    if dt_val is not None:
        return float((dt_val % 86400.0) / 3600.0)

    for key in ("transaction_hour", "hour_of_day"):
        hr = _safe_float(payload.get(key))
        if hr is not None:
            return float(hr % 24.0)

    ts = timestamp if timestamp is not None else _safe_float(payload.get("timestamp"))
    if ts is not None:
        return float((float(ts) % 86400.0) / 3600.0)

    return 12.0


def resolve_entity_key(payload: Mapping[str, Any], fallback_key: str = "anonymous") -> str:
    """
    Resolve stateful entity key for causal sliding windows.
    Uses `card1|card2` whenever IEEE-CIS card keys exist (exact parity with offline card grouping),
    otherwise falls back to customer_id / user_id / transaction_ref.
    """
    c1_val = payload.get("card1")
    c2_val = payload.get("card2")
    if not _is_missing(c1_val) or not _is_missing(c2_val):
        c1_str = "" if _is_missing(c1_val) else str(c1_val)
        c2_str = "" if _is_missing(c2_val) else str(c2_val)
        if c1_str or c2_str:
            return f"{c1_str}|{c2_str}"

    for key in ("customer_id", "user_id", "user_key", "transaction_ref"):
        v = payload.get(key)
        if not _is_missing(v) and str(v) != "":
            return str(v)
    return fallback_key


def compute_monetary_temporal_features(amount: float, rel_hour: float) -> Dict[str, float]:
    """Single-row monetary and cyclical temporal features (float32-aligned with training)."""
    amt = float(max(amount, 0.0))
    hr = float(rel_hour)
    return {
        "TransactionAmt": amt,
        "log_transaction_amount": float(np.float32(np.log1p(amt))),
        "amt_cents": float(np.float32(amt - np.floor(amt))),
        "transaction_hour": float(np.float32(hr)),
        "hour_sin": float(np.float32(np.sin(2.0 * np.pi * hr / 24.0))),
        "hour_cos": float(np.float32(np.cos(2.0 * np.pi * hr / 24.0))),
        "is_night_txn": float(np.float32(1.0 if (hr < 6.0 or hr >= 22.0) else 0.0)),
    }


def compute_monetary_temporal_arrays(amts: np.ndarray, rel_hours: np.ndarray) -> Dict[str, np.ndarray]:
    """Vectorized monetary and cyclical temporal features matching single-row math identically."""
    amts_clean = np.maximum(np.asarray(amts, dtype=np.float64), 0.0)
    hrs_f32 = np.asarray(rel_hours, dtype=np.float32)
    return {
        "log_transaction_amount": np.log1p(amts_clean).astype(np.float32),
        "amt_cents": (amts_clean - np.floor(amts_clean)).astype(np.float32),
        "transaction_hour": hrs_f32,
        "hour_sin": np.sin(2.0 * np.pi * hrs_f32 / np.float32(24.0)).astype(np.float32),
        "hour_cos": np.cos(2.0 * np.pi * hrs_f32 / np.float32(24.0)).astype(np.float32),
        "is_night_txn": np.where((hrs_f32 < 6.0) | (hrs_f32 >= 22.0), 1.0, 0.0).astype(np.float32),
    }


def compute_causal_prior_history_features(
    amount: float,
    prior_count: float = COLD_START_COUNT,
    prior_avg_amount: float = COLD_START_AVG_AMOUNT,
    seconds_since_last_txn: Optional[float] = COLD_START_SECONDS_SINCE_LAST,
    velocity_1m: float = COLD_START_COUNT,
    velocity_5m: float = COLD_START_COUNT,
    velocity_15m: float = COLD_START_COUNT,
    velocity_1h: float = COLD_START_COUNT,
    velocity_24h: float = COLD_START_COUNT,
    rolling_amount_1h: float = COLD_START_ROLLING_AMOUNT,
    avg_amount_1h: float = COLD_START_AVG_AMOUNT,
    max_amount_1h: float = COLD_START_MAX_AMOUNT,
    rolling_amount_24h: float = COLD_START_ROLLING_AMOUNT,
    avg_amount_24h: float = COLD_START_AVG_AMOUNT,
    explicit_amount_deviation_ratio: Optional[float] = None,
    explicit_cust_amount_ratio_to_avg: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute all causal prior history & sliding-window features with unified cold-start defaults.
    First transaction (prior_count == 0): count=0, avg=0, time_since_last=168h (604800s).
    """
    amt = float(max(amount, 0.0))
    cnt = float(max(prior_count, 0.0))

    if cnt <= 0.0:
        avg_prior = COLD_START_AVG_AMOUNT
        time_hours = COLD_START_TIME_SINCE_LAST_HOURS
        v1m = v5m = v15m = v1h = v24h = COLD_START_COUNT
        s1h = avg1h = m1h = s24h = avg24h = 0.0
    else:
        avg_prior = float(max(prior_avg_amount, 0.0))
        sec = _safe_float(seconds_since_last_txn)
        time_hours = float(sec / 3600.0) if (sec is not None and sec >= 0.0) else COLD_START_TIME_SINCE_LAST_HOURS
        v1m = float(max(velocity_1m, 0.0))
        v5m = float(max(velocity_5m, 0.0))
        v15m = float(max(velocity_15m, 0.0))
        v1h = float(max(velocity_1h, 0.0))
        v24h = float(max(velocity_24h, 0.0))
        s1h = float(max(rolling_amount_1h, 0.0))
        s24h = float(max(rolling_amount_24h, 0.0))
        avg1h = float(s1h / v1h) if v1h > 0.0 else (float(max(avg_amount_1h, 0.0)) if avg_amount_1h > 0.0 else COLD_START_AVG_AMOUNT)
        m1h = float(max(max_amount_1h, 0.0)) if v1h > 0.0 else COLD_START_MAX_AMOUNT
        avg24h = float(s24h / v24h) if v24h > 0.0 else (float(max(avg_amount_24h, 0.0)) if avg_amount_24h > 0.0 else COLD_START_AVG_AMOUNT)

    diff_from_avg = float(amt - avg_prior)
    if explicit_cust_amount_ratio_to_avg is not None:
        ratio_to_avg = float(explicit_cust_amount_ratio_to_avg)
    else:
        ratio_to_avg = float(amt / (avg_prior + 1.0))

    if explicit_amount_deviation_ratio is not None:
        deviation_ratio = float(explicit_amount_deviation_ratio)
    elif v1h > 0.0:
        deviation_ratio = float(amt / (avg1h + 1.0))
    else:
        deviation_ratio = COLD_START_DEVIATION_RATIO

    return {
        "cust_txn_count_prior": float(cnt),
        "cust_avg_amount_prior": float(avg_prior),
        "cust_amount_diff_from_avg": float(diff_from_avg),
        "cust_amount_ratio_to_avg": float(ratio_to_avg),
        "cust_time_since_last_txn_hours": float(time_hours),
        "velocity_1m": float(v1m),
        "velocity_5m": float(v5m),
        "velocity_15m": float(v15m),
        "velocity_1h": float(v1h),
        "velocity_24h": float(v24h),
        "rolling_amount_1h": float(s1h),
        "avg_amount_1h": float(avg1h),
        "max_amount_1h": float(m1h),
        "rolling_amount_24h": float(s24h),
        "avg_amount_24h": float(avg24h),
        "amount_deviation_ratio": float(deviation_ratio),
    }


def compute_causal_card_velocity_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly causal (< TransactionDT) per-card sliding-window velocity & monetary
    features for offline training/evaluation using unified cold-start defaults:
      count=0.0, avg=0.0, time_since_last=168.0h.
    """
    n = len(df)
    if "TransactionDT" not in df.columns:
        return pd.DataFrame(index=df.index)

    dts = df["TransactionDT"].to_numpy(dtype=np.float64)
    if "TransactionAmt" in df.columns:
        amts = np.maximum(
            pd.to_numeric(df["TransactionAmt"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
            0.0,
        )
    elif "transaction_amount" in df.columns:
        amts = np.maximum(
            pd.to_numeric(df["transaction_amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
            0.0,
        )
    else:
        amts = np.zeros(n, dtype=np.float64)

    tx_ids = df["TransactionID"].to_numpy() if "TransactionID" in df.columns else np.arange(n)
    needs_sort = n > 1 and not bool(
        np.all(dts[:-1] <= dts[1:]) and np.all((dts[:-1] < dts[1:]) | (tx_ids[:-1] <= tx_ids[1:]))
    )
    if needs_sort:
        order = np.lexsort((tx_ids, dts))
        inv_order = np.empty(n, dtype=np.int64)
        inv_order[order] = np.arange(n)
        df_s = df.iloc[order]
        dts = dts[order]
        amts = amts[order]
    else:
        df_s = df

    card1_s = (
        df_s["card1"].astype("string").fillna("")
        if "card1" in df_s.columns
        else pd.Series("", index=df_s.index, dtype="string")
    )
    card2_s = (
        df_s["card2"].astype("string").fillna("")
        if "card2" in df_s.columns
        else pd.Series("", index=df_s.index, dtype="string")
    )
    all_missing = (card1_s == "") & (card2_s == "")
    card_keys = (card1_s + "|" + card2_s).where(
        ~all_missing,
        "__UNLINKED__" + pd.Series(np.arange(n), index=df_s.index).astype("string"),
    ).to_numpy()

    rel_hour = ((dts % 86400.0) / 3600.0).astype(np.float32)
    out: Dict[str, np.ndarray] = compute_monetary_temporal_arrays(amts, rel_hour)
    out.update({
        "cust_txn_count_prior": np.full(n, COLD_START_COUNT, dtype=np.float32),
        "cust_avg_amount_prior": np.full(n, COLD_START_AVG_AMOUNT, dtype=np.float32),
        "cust_amount_diff_from_avg": (amts - COLD_START_AVG_AMOUNT).astype(np.float32),
        "cust_amount_ratio_to_avg": (amts / (COLD_START_AVG_AMOUNT + 1.0)).astype(np.float32),
        "cust_time_since_last_txn_hours": np.full(n, COLD_START_TIME_SINCE_LAST_HOURS, dtype=np.float32),
        "velocity_1m": np.full(n, COLD_START_COUNT, dtype=np.float32),
        "velocity_5m": np.full(n, COLD_START_COUNT, dtype=np.float32),
        "velocity_15m": np.full(n, COLD_START_COUNT, dtype=np.float32),
        "velocity_1h": np.full(n, COLD_START_COUNT, dtype=np.float32),
        "velocity_24h": np.full(n, COLD_START_COUNT, dtype=np.float32),
        "rolling_amount_1h": np.full(n, COLD_START_ROLLING_AMOUNT, dtype=np.float32),
        "avg_amount_1h": np.full(n, COLD_START_AVG_AMOUNT, dtype=np.float32),
        "max_amount_1h": np.full(n, COLD_START_MAX_AMOUNT, dtype=np.float32),
        "rolling_amount_24h": np.full(n, COLD_START_ROLLING_AMOUNT, dtype=np.float32),
        "avg_amount_24h": np.full(n, COLD_START_AVG_AMOUNT, dtype=np.float32),
        "amount_deviation_ratio": np.full(n, COLD_START_DEVIATION_RATIO, dtype=np.float32),
    })

    card_state: Dict[str, Tuple[int, float, float, deque]] = {}
    i = 0
    while i < n:
        cur_dt = dts[i]
        j = i + 1
        while j < n and dts[j] == cur_dt:
            j += 1

        # 1. Read strictly prior (< cur_dt) state for all rows at cur_dt
        for idx in range(i, j):
            ck = str(card_keys[idx])
            amt = float(amts[idx])
            st = card_state.get(ck)
            if st is None:
                continue

            cnt, sum_amt, last_dt, dq = st
            avg_prior = sum_amt / cnt
            out["cust_txn_count_prior"][idx] = np.float32(cnt)
            out["cust_avg_amount_prior"][idx] = np.float32(avg_prior)
            out["cust_amount_diff_from_avg"][idx] = np.float32(amt - avg_prior)
            out["cust_amount_ratio_to_avg"][idx] = np.float32(amt / (avg_prior + 1.0))
            out["cust_time_since_last_txn_hours"][idx] = np.float32((cur_dt - last_dt) / 3600.0)

            cutoff_24h = cur_dt - 86400.0
            while dq and dq[0][0] < cutoff_24h:
                dq.popleft()

            v1m = v5m = v15m = v1h = v24h = 0
            s1h = s24h = m1h = 0.0
            c1m = cur_dt - 60.0
            c5m = cur_dt - 300.0
            c15m = cur_dt - 900.0
            c1h = cur_dt - 3600.0

            for p_dt, p_amt in dq:
                v24h += 1
                s24h += p_amt
                if p_dt >= c1h:
                    v1h += 1
                    s1h += p_amt
                    if p_amt > m1h:
                        m1h = p_amt
                    if p_dt >= c15m:
                        v15m += 1
                        if p_dt >= c5m:
                            v5m += 1
                            if p_dt >= c1m:
                                v1m += 1

            out["velocity_1m"][idx] = np.float32(v1m)
            out["velocity_5m"][idx] = np.float32(v5m)
            out["velocity_15m"][idx] = np.float32(v15m)
            out["velocity_1h"][idx] = np.float32(v1h)
            out["velocity_24h"][idx] = np.float32(v24h)
            out["rolling_amount_1h"][idx] = np.float32(s1h)
            out["rolling_amount_24h"][idx] = np.float32(s24h)
            if v1h > 0:
                avg1h = s1h / v1h
                out["avg_amount_1h"][idx] = np.float32(avg1h)
                out["max_amount_1h"][idx] = np.float32(m1h)
                out["amount_deviation_ratio"][idx] = np.float32(amt / (avg1h + 1.0))
            if v24h > 0:
                out["avg_amount_24h"][idx] = np.float32(s24h / v24h)

        # 2. Commit all cur_dt rows after scoring cur_dt
        for idx in range(i, j):
            ck = str(card_keys[idx])
            amt = float(amts[idx])
            st = card_state.get(ck)
            if st is None:
                dq = deque()
                dq.append((cur_dt, amt))
                card_state[ck] = (1, amt, cur_dt, dq)
            else:
                cnt, sum_amt, _, dq = st
                dq.append((cur_dt, amt))
                card_state[ck] = (cnt + 1, sum_amt + amt, cur_dt, dq)

        i = j

    res = pd.DataFrame(out, index=df_s.index)
    if needs_sort:
        res = res.iloc[inv_order]
        res.index = df.index
    return res


def extract_ieee_cis_raw_fields(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Extract all IEEE-CIS raw model columns present in a payload dict (excluding target/IDs),
    bridging API/stream-worker payloads and offline IEEE-CIS DataFrames with zero column loss.
    """
    extracted: Dict[str, Any] = {}
    nested = payload.get("ieee_features")
    if isinstance(nested, Mapping):
        for col, val in nested.items():
            if col in REQUIRED_IEEE_FEATURE_SET and col not in EXCLUDED_COLUMN_SET:
                extracted[col] = val

    for col in REQUIRED_IEEE_FEATURE_COLUMNS:
        if col in payload and col not in EXCLUDED_COLUMN_SET:
            extracted[col] = payload[col]

    # Map runtime aliases onto IEEE-CIS canonical names only when missing
    if "TransactionAmt" not in extracted or _is_missing(extracted.get("TransactionAmt")):
        extracted["TransactionAmt"] = extract_amount(payload)
    if "ProductCD" not in extracted and not _is_missing(payload.get("transaction_type")):
        extracted["ProductCD"] = str(payload["transaction_type"])
    if "DeviceType" not in extracted and not _is_missing(payload.get("channel")):
        extracted["DeviceType"] = str(payload["channel"])
    return extracted


def build_runtime_causal_features(
    payload: Mapping[str, Any],
    redis_features: Optional[Mapping[str, Any]] = None,
    timestamp: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute runtime derived + causal sliding-window features using the exact shared
    cold-start defaults and formulas used in training.
    """
    amt = extract_amount(payload)
    rel_hour = extract_hour_of_day(payload, timestamp=timestamp)
    mt = compute_monetary_temporal_features(amt, rel_hour)

    src = redis_features if redis_features is not None else payload

    # Explicit pre-computed customer history (e.g. offline-enriched test dicts or overrides)
    has_explicit_cust_history = "cust_txn_count_prior" in payload and not _is_missing(payload["cust_txn_count_prior"])

    if "prior_txn_count" in src and not _is_missing(src["prior_txn_count"]):
        prior_count = float(src["prior_txn_count"])
        prior_avg = float(_safe_float(src.get("prior_avg_amount"), 0.0) or 0.0)
        sec_last = _safe_float(src.get("seconds_since_last_txn"), COLD_START_SECONDS_SINCE_LAST)
        v1m = float(_safe_float(src.get("prior_v1m"), _safe_float(src.get("velocity_1m"), 0.0)) or 0.0)
        v5m = float(_safe_float(src.get("prior_v5m"), _safe_float(src.get("velocity_5m"), 0.0)) or 0.0)
        v15m = float(_safe_float(src.get("prior_v15m"), _safe_float(src.get("velocity_15m"), 0.0)) or 0.0)
        v1h = float(_safe_float(src.get("prior_v1h"), _safe_float(src.get("velocity_1h"), 0.0)) or 0.0)
        v24h = float(_safe_float(src.get("prior_v24h"), _safe_float(src.get("velocity_24h"), 0.0)) or 0.0)
        r1h = float(_safe_float(src.get("rolling_amount_1h"), 0.0) or 0.0)
        avg1h = float(_safe_float(src.get("avg_amount_1h"), 0.0) or 0.0)
        max1h = float(_safe_float(src.get("max_amount_1h"), 0.0) or 0.0)
        r24h = float(_safe_float(src.get("rolling_amount_24h"), 0.0) or 0.0)
        avg24h = float(_safe_float(src.get("avg_amount_24h"), 0.0) or 0.0)
        explicit_dev = None
        explicit_ratio = None
    elif has_explicit_cust_history:
        prior_count = float(_safe_float(payload.get("cust_txn_count_prior"), COLD_START_COUNT) or 0.0)
        prior_avg = float(_safe_float(payload.get("cust_avg_amount_prior"), COLD_START_AVG_AMOUNT) or 0.0)
        hr_last = _safe_float(payload.get("cust_time_since_last_txn_hours"))
        sec_last = (hr_last * 3600.0) if hr_last is not None else _safe_float(payload.get("seconds_since_last_txn"), COLD_START_SECONDS_SINCE_LAST)
        v1m = float(_safe_float(payload.get("velocity_1m"), _safe_float(src.get("velocity_1m"), 0.0)) or 0.0)
        v5m = float(_safe_float(payload.get("velocity_5m"), _safe_float(src.get("velocity_5m"), 0.0)) or 0.0)
        v15m = float(_safe_float(payload.get("velocity_15m"), _safe_float(src.get("velocity_15m"), 0.0)) or 0.0)
        v1h = float(_safe_float(payload.get("velocity_1h"), _safe_float(src.get("velocity_1h"), 0.0)) or 0.0)
        v24h = float(_safe_float(payload.get("velocity_24h"), _safe_float(src.get("velocity_24h"), 0.0)) or 0.0)
        r1h = float(_safe_float(payload.get("rolling_amount_1h"), _safe_float(src.get("rolling_amount_1h"), 0.0)) or 0.0)
        avg1h = float(_safe_float(payload.get("avg_amount_1h"), _safe_float(src.get("avg_amount_1h"), 0.0)) or 0.0)
        max1h = float(_safe_float(payload.get("max_amount_1h"), _safe_float(src.get("max_amount_1h"), 0.0)) or 0.0)
        r24h = float(_safe_float(payload.get("rolling_amount_24h"), _safe_float(src.get("rolling_amount_24h"), 0.0)) or 0.0)
        avg24h = float(_safe_float(payload.get("avg_amount_24h"), _safe_float(src.get("avg_amount_24h"), 0.0)) or 0.0)
        explicit_dev = _safe_float(payload.get("amount_deviation_ratio"))
        explicit_ratio = _safe_float(payload.get("cust_amount_ratio_to_avg"))
    else:
        # Generic HotFeatureVector / manual dict path
        r1h = float(_safe_float(src.get("rolling_amount_1h"), 0.0) or 0.0)
        r24h = float(_safe_float(src.get("rolling_amount_24h"), 0.0) or 0.0)
        raw_v1h = _safe_float(src.get("velocity_1h"), 0.0) or 0.0
        raw_v24h = _safe_float(src.get("velocity_24h"), 0.0) or 0.0
        # Detect legacy clamped cold start (v <= 1 with zero prior rolling volume)
        sec_val = _safe_float(src.get("seconds_since_last_txn"))
        if raw_v1h <= 0.0 and raw_v24h <= 0.0 and r1h == 0.0 and r24h == 0.0:
            prior_count = COLD_START_COUNT
        elif r1h == 0.0 and r24h == 0.0 and raw_v24h <= 1.0 and (sec_val is None or sec_val == COLD_START_SECONDS_SINCE_LAST):
            prior_count = COLD_START_COUNT
        else:
            prior_count = float(max(raw_v24h, raw_v1h))

        avg1h = float(_safe_float(src.get("avg_amount_1h"), 0.0) or 0.0)
        avg24h = float(_safe_float(src.get("avg_amount_24h"), 0.0) or 0.0)
        prior_avg = (
            float(avg24h)
            if avg24h > 0.0
            else (float(avg1h) if avg1h > 0.0 else (float(r1h / prior_count) if prior_count > 0 else COLD_START_AVG_AMOUNT))
        )
        sec_last = sec_val if sec_val is not None else _safe_float(payload.get("seconds_since_last_txn"), COLD_START_SECONDS_SINCE_LAST)
        v1m = float(_safe_float(src.get("velocity_1m"), 0.0) or 0.0)
        v5m = float(_safe_float(src.get("velocity_5m"), 0.0) or 0.0)
        v15m = float(_safe_float(src.get("velocity_15m"), 0.0) or 0.0)
        v1h = float(raw_v1h)
        v24h = float(raw_v24h)
        max1h = float(_safe_float(src.get("max_amount_1h"), 0.0) or 0.0)
        explicit_dev = _safe_float(src.get("amount_deviation_ratio"))
        explicit_ratio = None

    hist = compute_causal_prior_history_features(
        amount=amt,
        prior_count=prior_count,
        prior_avg_amount=prior_avg,
        seconds_since_last_txn=sec_last,
        velocity_1m=v1m,
        velocity_5m=v5m,
        velocity_15m=v15m,
        velocity_1h=v1h,
        velocity_24h=v24h,
        rolling_amount_1h=r1h,
        avg_amount_1h=avg1h,
        max_amount_1h=max1h,
        rolling_amount_24h=r24h,
        avg_amount_24h=avg24h,
        explicit_amount_deviation_ratio=explicit_dev,
        explicit_cust_amount_ratio_to_avg=explicit_ratio,
    )
    out = dict(mt)
    out.update(hist)
    return out


def build_streaming_payload_from_event(event: Any) -> Dict[str, Any]:
    """
    Build unified inference payload from StreamEnrichedEvent + WindowMetrics without duplicating
    feature logic or leaking bogus seconds_since_last_txn=0.0 cold-start defaults.
    """
    wm = getattr(event, "window_metrics", None)
    sec_last = getattr(wm, "seconds_since_last_txn", None) if wm is not None else None
    if sec_last is None:
        sec_last = COLD_START_SECONDS_SINCE_LAST

    payload: Dict[str, Any] = {}
    ieee_map = getattr(event, "ieee_features", None)
    if isinstance(ieee_map, Mapping):
        payload.update(ieee_map)

    payload.update({
        "transaction_amount": (
            event.transaction_amount
            if getattr(event, "transaction_amount", None) is not None
            else event.amount
        ),
        "amount": event.amount,
        "TransactionAmt": (
            payload.get("TransactionAmt")
            if payload.get("TransactionAmt") is not None
            else (
                event.transaction_amount
                if getattr(event, "transaction_amount", None) is not None
                else event.amount
            )
        ),
        "account_balance": event.account_balance,
        "credit_score": event.credit_score,
        "has_loan": event.has_loan,
        "loan_type": event.loan_type,
        "emi_amount": event.emi_amount,
        "account_type": event.account_type,
        "transaction_type": event.transaction_type,
        "transaction_direction": event.transaction_direction,
        "merchant_category": getattr(event, "merchant_category", None) or event.category,
        "state": event.state,
        "channel": event.channel,
        "kyc_status": event.kyc_status,
        "transaction_hour": (
            event.transaction_hour
            if event.transaction_hour is not None
            else getattr(wm, "hour_of_day", 12.0)
        ),
        "transaction_date": event.transaction_date,
        "transaction_time": event.transaction_time,
        "customer_id": event.customer_id or event.user_id,
        "transaction_id": event.transaction_ref,
        "timestamp": getattr(event, "ingestion_ts", None),
        "velocity_1m": getattr(wm, "prior_v1m", None) if getattr(wm, "prior_v1m", None) is not None else getattr(wm, "velocity_1m", COLD_START_COUNT),
        "velocity_5m": getattr(wm, "prior_v5m", None) if getattr(wm, "prior_v5m", None) is not None else getattr(wm, "velocity_5m", COLD_START_COUNT),
        "velocity_15m": getattr(wm, "prior_v15m", None) if getattr(wm, "prior_v15m", None) is not None else getattr(wm, "velocity_15m", COLD_START_COUNT),
        "velocity_1h": getattr(wm, "prior_v1h", None) if getattr(wm, "prior_v1h", None) is not None else getattr(wm, "velocity_1h", COLD_START_COUNT),
        "velocity_24h": getattr(wm, "prior_v24h", None) if getattr(wm, "prior_v24h", None) is not None else getattr(wm, "velocity_24h", COLD_START_COUNT),
        "prior_txn_count": getattr(wm, "prior_txn_count", COLD_START_COUNT) if wm is not None else COLD_START_COUNT,
        "prior_avg_amount": getattr(wm, "prior_avg_amount", COLD_START_AVG_AMOUNT) if wm is not None else COLD_START_AVG_AMOUNT,
        "rolling_amount_1h": getattr(wm, "rolling_amount_1h", COLD_START_ROLLING_AMOUNT),
        "avg_amount_1h": getattr(wm, "prior_avg_1h", None) if getattr(wm, "prior_avg_1h", None) is not None else getattr(wm, "avg_amount_1h", COLD_START_AVG_AMOUNT),
        "max_amount_1h": getattr(wm, "max_amount_1h", COLD_START_MAX_AMOUNT),
        "rolling_amount_24h": getattr(wm, "rolling_amount_24h", COLD_START_ROLLING_AMOUNT),
        "avg_amount_24h": getattr(wm, "prior_avg_24h", None) if getattr(wm, "prior_avg_24h", None) is not None else getattr(wm, "avg_amount_24h", COLD_START_AVG_AMOUNT),
        "seconds_since_last_txn": sec_last,
        "device_changed": getattr(wm, "device_changed", False),
        "ip_changed": getattr(wm, "ip_changed", False),
    })
    return payload


def normalize_runtime_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize runtime DataFrames to match training column names & derived features
    using the exact shared equations and cold-start defaults.
    """
    need_copy = False
    if "TransactionAmt" not in df.columns and ("transaction_amount" in df.columns or "amount" in df.columns):
        need_copy = True
    if "ProductCD" not in df.columns and "transaction_type" in df.columns:
        need_copy = True
    if "DeviceType" not in df.columns and "channel" in df.columns:
        need_copy = True
    if "log_transaction_amount" not in df.columns and (
        "TransactionAmt" in df.columns or "transaction_amount" in df.columns or "amount" in df.columns
    ):
        need_copy = True
    if "cust_txn_count_prior" not in df.columns or "cust_time_since_last_txn_hours" not in df.columns:
        need_copy = True

    if not need_copy:
        return df

    out = df.copy()
    if "TransactionAmt" not in out.columns:
        if "transaction_amount" in out.columns:
            out["TransactionAmt"] = pd.to_numeric(out["transaction_amount"], errors="coerce").fillna(0.0)
        elif "amount" in out.columns:
            out["TransactionAmt"] = pd.to_numeric(out["amount"], errors="coerce").fillna(0.0)

    if "TransactionAmt" in out.columns:
        amts = np.maximum(pd.to_numeric(out["TransactionAmt"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0)
        if "transaction_hour" in out.columns:
            hrs = pd.to_numeric(out["transaction_hour"], errors="coerce").fillna(12.0).to_numpy(dtype=np.float32)
        elif "TransactionDT" in out.columns:
            dts = pd.to_numeric(out["TransactionDT"], errors="coerce").fillna(43200.0).to_numpy(dtype=np.float64)
            hrs = ((dts % 86400.0) / 3600.0).astype(np.float32)
        else:
            hrs = np.full(len(out), 12.0, dtype=np.float32)
        mt = compute_monetary_temporal_arrays(amts, hrs)
        for k, arr in mt.items():
            if k not in out.columns:
                out[k] = arr

    if "ProductCD" not in out.columns and "transaction_type" in out.columns:
        out["ProductCD"] = out["transaction_type"].astype(str)
    if "DeviceType" not in out.columns and "channel" in out.columns:
        out["DeviceType"] = out["channel"].astype(str)

    # Apply unified cold-start defaults where missing
    cold_map = {
        "cust_txn_count_prior": COLD_START_COUNT,
        "cust_avg_amount_prior": COLD_START_AVG_AMOUNT,
        "cust_time_since_last_txn_hours": COLD_START_TIME_SINCE_LAST_HOURS,
        "velocity_1m": COLD_START_COUNT,
        "velocity_5m": COLD_START_COUNT,
        "velocity_15m": COLD_START_COUNT,
        "velocity_1h": COLD_START_COUNT,
        "velocity_24h": COLD_START_COUNT,
        "rolling_amount_1h": COLD_START_ROLLING_AMOUNT,
        "avg_amount_1h": COLD_START_AVG_AMOUNT,
        "max_amount_1h": COLD_START_MAX_AMOUNT,
        "rolling_amount_24h": COLD_START_ROLLING_AMOUNT,
        "avg_amount_24h": COLD_START_AVG_AMOUNT,
        "amount_deviation_ratio": COLD_START_DEVIATION_RATIO,
    }
    for col, val in cold_map.items():
        if col not in out.columns:
            out[col] = np.float32(val)

    return out


def validate_feature_alignment(
    actual_feature_names: Sequence[str],
    expected_feature_names: Sequence[str],
    matrix_width: Optional[int] = None,
) -> None:
    """
    Strictly validate that inference features match the exact feature list and order
    the model was trained on. Raises ValueError on any mismatch.
    """
    actual = list(actual_feature_names)
    expected = list(expected_feature_names)
    if not expected:
        raise ValueError("Model expected feature list is empty; cannot validate feature alignment.")
    if len(actual) != len(expected):
        raise ValueError(
            f"Feature schema count mismatch: inference produced {len(actual)} features, "
            f"expected {len(expected)}."
        )
    if actual != expected:
        diffs = [
            f"pos {i}: got '{a}' expected '{e}'"
            for i, (a, e) in enumerate(zip(actual, expected))
            if a != e
        ][:5]
        raise ValueError(
            f"Feature schema order/name mismatch against trained model: {diffs}"
        )
    if matrix_width is not None and matrix_width != len(expected):
        raise ValueError(
            f"Transformed feature matrix width {matrix_width} != expected {len(expected)}."
        )
