"""Drift-resistant, leakage-free feature engineering for PaySim v3 research.

CRITICAL TEMPORAL & LEAKAGE GUARANTEES:
1. Post-authorization balance columns (`oldbalanceOrg`, `newbalanceOrig`,
   `oldbalanceDest`, `newbalanceDest`), rule flags (`isFlaggedFraud`), and the
   target (`isFraud`) are NEVER used as model inputs.
2. Raw account identifiers (`nameOrig`, `nameDest`) are NEVER passed to the model;
   they are used only to compute causal destination-side statistics and the
   merchant prefix indicator (`dest_is_merchant`).
3. PaySim provides only integer hourly `step` values with no intra-step order.
   Therefore, all historical destination statistics for a transaction at step `s`
   are computed STRICTLY from completed steps `< s`. Transactions in the same
   step `s` are never leaked into each other's history.
4. No future transactions and no fraud labels are used when computing any feature.
5. Unstable simulator-specific features identified by the v2 robustness audit
   (`dest_hours_since_last_tx`, origin-history features with 99.85% cold-start,
   macro step-volume confounders, and unbounded/windowed recency in Configs D-F)
   are isolated and systematically ablated.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TRANSACTION_TYPES: Tuple[str, ...] = (
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER",
)

EXCLUDED_LEAKAGE_COLUMNS: Tuple[str, ...] = (
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFlaggedFraud",
    "isFraud",
    "nameOrig",
    "nameDest",
)

EXCLUDED_UNSTABLE_COLUMNS: Tuple[str, ...] = (
    "step",
    "day",
    "prev_step_tx_count",
    "prev_24h_mean_tx_per_step",
    "dest_hours_since_last_tx",
    "dest_prev_outgoing_count",
)

# Controlled Feature Configurations A-F
CONFIG_A_STABLE_TX: List[str] = [
    "amount",
    "amount_log",
    "is_zero_amount",
    "dest_is_merchant",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]

HOUR_FEATURES: List[str] = [
    "hour",
    "hour_sin",
    "hour_cos",
]

DEST_CORE_HISTORY_FEATURES: List[str] = [
    "dest_prev_tx_count",
    "dest_prev_total_amount",
    "dest_prev_avg_amount",
    "dest_prev_max_amount",
    "dest_prev_unique_orig_count",
    "amount_diff_dest_avg",
    "amount_ratio_dest_avg",
]

DEST_RECENCY_FEATURES: List[str] = [
    "dest_tx_velocity",
    "dest_prev_24h_count",
    "dest_burst_ratio",
]

DEST_ENGINEERED_STABLE_FEATURES: List[str] = [
    "dest_is_unseen",
    "dest_prev_cashin_share",
    "dest_prev_cashout_share",
    "dest_prev_transfer_share",
    "dest_prev_avg_amount_log",
    "dest_prev_total_amount_log",
    "dest_prev_max_amount_log",
    "amount_log_diff_dest_avg",
    "amount_ratio_dest_max",
    "dest_orig_concentration",
    "is_risky_type",
]

CONFIG_B_TX_HOUR_DEST: List[str] = (
    CONFIG_A_STABLE_TX
    + HOUR_FEATURES
    + DEST_CORE_HISTORY_FEATURES
    + DEST_RECENCY_FEATURES
)

CONFIG_C_NO_HOUR: List[str] = (
    CONFIG_A_STABLE_TX
    + DEST_CORE_HISTORY_FEATURES
    + DEST_RECENCY_FEATURES
)

CONFIG_D_NO_DEST_RECENCY: List[str] = (
    CONFIG_A_STABLE_TX
    + HOUR_FEATURES
    + DEST_CORE_HISTORY_FEATURES
)

CONFIG_E_DRIFT_RESISTANT_BASE: List[str] = (
    CONFIG_A_STABLE_TX
    + DEST_CORE_HISTORY_FEATURES
)

CONFIG_F_STABLE_ENGINEERED: List[str] = (
    CONFIG_E_DRIFT_RESISTANT_BASE
    + DEST_ENGINEERED_STABLE_FEATURES
)

V3_FEATURE_CONFIGS: Dict[str, List[str]] = {
    "A_stable_tx": CONFIG_A_STABLE_TX,
    "B_tx_hour_dest": CONFIG_B_TX_HOUR_DEST,
    "C_no_hour": CONFIG_C_NO_HOUR,
    "D_no_dest_recency": CONFIG_D_NO_DEST_RECENCY,
    "E_no_hour_no_dest_recency": CONFIG_E_DRIFT_RESISTANT_BASE,
    "F_stable_engineered": CONFIG_F_STABLE_ENGINEERED,
}

ALL_V3_COMPUTED_COLUMNS: List[str] = (
    CONFIG_A_STABLE_TX
    + HOUR_FEATURES
    + DEST_CORE_HISTORY_FEATURES
    + DEST_RECENCY_FEATURES
    + DEST_ENGINEERED_STABLE_FEATURES
)


def _segmented_prior_cumsum(arr: np.ndarray, new_seg: np.ndarray, seg_starts: np.ndarray) -> np.ndarray:
    """Compute strictly-prior within-segment cumulative sum for non-negative `arr`."""
    g = len(arr)
    if g == 0:
        return np.zeros(0, dtype=arr.dtype)
    global_cum = np.cumsum(arr)
    base = np.zeros(g, dtype=global_cum.dtype)
    if len(seg_starts) > 1:
        base[seg_starts[1:]] = global_cum[seg_starts[1:] - 1]
    base = np.maximum.accumulate(base)
    in_seg_cum = global_cum - base
    prior = np.zeros(g, dtype=global_cum.dtype)
    if g > 1:
        prior[1:] = in_seg_cum[:-1]
    prior[new_seg] = 0
    return prior


def _compute_dest_causal_stats(
    dest_codes: np.ndarray,
    orig_codes: np.ndarray,
    steps: np.ndarray,
    amounts: np.ndarray,
    type_codes: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute strictly prior-step (< step) destination statistics."""
    n = len(dest_codes)
    if n == 0:
        empty_f = np.zeros(0, dtype=np.float32)
        return {
            "prev_cnt": empty_f,
            "prev_sum": empty_f,
            "prev_max": empty_f,
            "prev_uniq": empty_f,
            "vel": empty_f,
            "prev_24h": empty_f,
            "tshares": np.zeros((0, 5), dtype=np.float32),
        }

    perm = np.lexsort((steps, dest_codes))
    c_s = dest_codes[perm]
    s_s = steps[perm]
    a_s = amounts[perm]
    cp_s = orig_codes[perm]
    t_s = type_codes[perm]

    new_cs = np.empty(n, dtype=bool)
    new_cs[0] = True
    if n > 1:
        new_cs[1:] = (c_s[1:] != c_s[:-1]) | (s_s[1:] != s_s[:-1])

    grp_starts = np.flatnonzero(new_cs)
    g = len(grp_starts)
    grp_ends = np.empty(g, dtype=np.int64)
    grp_ends[:-1] = grp_starts[1:]
    grp_ends[-1] = n

    grp_codes = c_s[grp_starts]
    grp_steps = s_s[grp_starts]
    grp_cnt = (grp_ends - grp_starts).astype(np.int32)
    grp_sum = np.add.reduceat(a_s, grp_starts)
    grp_max = np.maximum.reduceat(a_s, grp_starts)

    new_c = np.empty(g, dtype=bool)
    new_c[0] = True
    if g > 1:
        new_c[1:] = grp_codes[1:] != grp_codes[:-1]
    c_starts = np.flatnonzero(new_c)
    c_ends = np.empty(len(c_starts), dtype=np.int64)
    c_ends[:-1] = c_starts[1:]
    c_ends[-1] = g
    c_len = c_ends - c_starts

    prior_cnt_g = _segmented_prior_cumsum(grp_cnt, new_c, c_starts).astype(np.float32)
    first_step_g = np.repeat(grp_steps[c_starts], c_len)
    elapsed_g = np.maximum(1, grp_steps - first_step_g).astype(np.float32)
    vel_g = np.where(prior_cnt_g > 0, prior_cnt_g / elapsed_g, 0.0).astype(np.float32)

    prior_sum_g = np.zeros(g, dtype=np.float32)
    prior_max_g = np.zeros(g, dtype=np.float32)
    prior_24h_g = np.zeros(g, dtype=np.float32)
    prior_uniq_g = np.zeros(g, dtype=np.float32)

    multi_indices = np.flatnonzero(c_len > 1)
    for k in multi_indices:
        gs = int(c_starts[k])
        ge = int(c_ends[k])
        cur_sum = 0.0
        cur_max = 0.0
        seen_cp = set()
        win_start = gs
        win_cnt = 0
        for gi in range(gs, ge):
            s_cur = int(grp_steps[gi])
            cutoff = s_cur - 24
            while win_start < gi and grp_steps[win_start] < cutoff:
                win_cnt -= int(grp_cnt[win_start])
                win_start += 1
            prior_sum_g[gi] = cur_sum
            prior_max_g[gi] = cur_max
            prior_24h_g[gi] = win_cnt
            prior_uniq_g[gi] = len(seen_cp)

            cur_sum += float(grp_sum[gi])
            gm = float(grp_max[gi])
            if gm > cur_max:
                cur_max = gm
            win_cnt += int(grp_cnt[gi])
            rs = int(grp_starts[gi])
            re = int(grp_ends[gi])
            for r in range(rs, re):
                seen_cp.add(int(cp_s[r]))

    def _unsort_from_grp(arr_g: np.ndarray) -> np.ndarray:
        sorted_vals = np.repeat(arr_g, grp_cnt)
        out_arr = np.empty(n, dtype=arr_g.dtype)
        out_arr[perm] = sorted_vals
        return out_arr

    tshares_g = np.zeros((g, 5), dtype=np.float32)
    denom = np.maximum(prior_cnt_g, 1.0)
    for t_idx in range(5):
        grp_tc = np.add.reduceat((t_s == t_idx).astype(np.int32), grp_starts)
        prior_tc = _segmented_prior_cumsum(grp_tc, new_c, c_starts).astype(np.float32)
        tshares_g[:, t_idx] = np.where(prior_cnt_g > 0, prior_tc / denom, 0.0)
    tshares_sorted = np.repeat(tshares_g, grp_cnt, axis=0)
    tshares_out = np.empty((n, 5), dtype=np.float32)
    tshares_out[perm] = tshares_sorted

    return {
        "prev_cnt": _unsort_from_grp(prior_cnt_g),
        "prev_sum": _unsort_from_grp(prior_sum_g),
        "prev_max": _unsort_from_grp(prior_max_g),
        "prev_uniq": _unsort_from_grp(prior_uniq_g),
        "vel": _unsort_from_grp(vel_g),
        "prev_24h": _unsort_from_grp(prior_24h_g),
        "tshares": tshares_out,
    }


def build_v3_features_batch(
    df: pd.DataFrame,
    feature_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compute strictly causal PaySim v3 features for a DataFrame.

    All historical destination features at step `s` strictly use completed
    steps `< s`. Same-step and future rows are never leaked.
    """
    required = {"step", "type", "amount", "nameOrig", "nameDest"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    n = len(df)
    steps = df["step"].to_numpy(dtype=np.int32)
    amounts = np.maximum(df["amount"].to_numpy(dtype=np.float64), 0.0)

    type_map = {t: idx for idx, t in enumerate(TRANSACTION_TYPES)}
    tx_type_str = df["type"].astype(str).str.upper().str.strip().to_numpy()
    unknown_types = set(tx_type_str) - set(TRANSACTION_TYPES)
    if unknown_types:
        raise ValueError(f"Unsupported transaction types: {sorted(unknown_types)}")
    type_codes = np.array([type_map[t] for t in tx_type_str], dtype=np.int8)

    orig_names = df["nameOrig"].astype(str).to_numpy()
    dest_names = df["nameDest"].astype(str).to_numpy()
    dest_is_merchant = np.fromiter(
        (1 if s.startswith("M") else 0 for s in dest_names),
        dtype=np.uint8,
        count=n,
    )

    orig_codes, _ = pd.factorize(orig_names, sort=False)
    dest_codes, _ = pd.factorize(dest_names, sort=False)
    orig_codes = orig_codes.astype(np.int32)
    dest_codes = dest_codes.astype(np.int32)

    dest_stats = _compute_dest_causal_stats(
        dest_codes=dest_codes,
        orig_codes=orig_codes,
        steps=steps,
        amounts=amounts,
        type_codes=type_codes,
    )

    d_cnt = dest_stats["prev_cnt"]
    d_sum = dest_stats["prev_sum"]
    d_max = dest_stats["prev_max"]
    d_uniq = dest_stats["prev_uniq"]
    d_vel = dest_stats["vel"]
    d_24h = dest_stats["prev_24h"]
    d_tshares = dest_stats["tshares"]

    d_avg = np.where(d_cnt > 0, d_sum / np.maximum(d_cnt, 1.0), 0.0).astype(np.float32)
    d_burst = np.where(d_cnt > 0, d_24h / (d_vel * 24.0 + 1e-3), 0.0).astype(np.float32)

    amt_f32 = amounts.astype(np.float32)
    amt_log = np.log1p(amt_f32).astype(np.float32)
    is_zero = (amt_f32 == 0.0).astype(np.float32)

    hour = ((steps - 1) % 24).astype(np.float32)
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        amt_diff_dest = np.where(d_cnt > 0, amt_f32 - d_avg, np.nan).astype(np.float32)
        amt_ratio_dest = np.where(d_cnt > 0, amt_f32 / (d_avg + 1.0), np.nan).astype(np.float32)
        d_avg_log = np.log1p(d_avg).astype(np.float32)
        d_sum_log = np.log1p(d_sum).astype(np.float32)
        d_max_log = np.log1p(d_max).astype(np.float32)
        amt_log_diff_dest = np.where(d_cnt > 0, amt_log - d_avg_log, np.nan).astype(np.float32)
        amt_ratio_dest_max = np.where(d_cnt > 0, amt_f32 / (d_max + 1.0), np.nan).astype(np.float32)
        dest_conc = np.where(d_uniq > 0, d_cnt / np.maximum(d_uniq, 1.0), np.nan).astype(np.float32)

    data_dict: Dict[str, Any] = {
        "amount": amt_f32,
        "amount_log": amt_log,
        "is_zero_amount": is_zero,
        "dest_is_merchant": dest_is_merchant.astype(np.float32),
        "hour": hour,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "dest_prev_tx_count": d_cnt,
        "dest_prev_total_amount": d_sum,
        "dest_prev_avg_amount": d_avg,
        "dest_prev_max_amount": d_max,
        "dest_prev_unique_orig_count": d_uniq,
        "amount_diff_dest_avg": amt_diff_dest,
        "amount_ratio_dest_avg": amt_ratio_dest,
        "dest_tx_velocity": d_vel,
        "dest_prev_24h_count": d_24h,
        "dest_burst_ratio": d_burst,
        "dest_is_unseen": (d_cnt == 0).astype(np.float32),
        "dest_prev_cashin_share": d_tshares[:, 0],
        "dest_prev_cashout_share": d_tshares[:, 1],
        "dest_prev_transfer_share": d_tshares[:, 4],
        "dest_prev_avg_amount_log": d_avg_log,
        "dest_prev_total_amount_log": d_sum_log,
        "dest_prev_max_amount_log": d_max_log,
        "amount_log_diff_dest_avg": amt_log_diff_dest,
        "amount_ratio_dest_max": amt_ratio_dest_max,
        "dest_orig_concentration": dest_conc,
        "is_risky_type": ((type_codes == 1) | (type_codes == 4)).astype(np.float32),
    }
    for t_idx, t_name in enumerate(TRANSACTION_TYPES):
        data_dict[f"type_{t_name}"] = (type_codes == t_idx).astype(np.float32)

    cols = list(ALL_V3_COMPUTED_COLUMNS) if feature_columns is None else list(feature_columns)
    return pd.DataFrame(data_dict, columns=cols, index=df.index)


def featurize_v3_single_transaction(
    transaction: Mapping[str, Any],
    dest_history: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, float]:
    """Compute the exact same causal v3 feature vector for a single transaction.

    Strictly filters `dest_history` to events with `event["step"] < transaction["step"]`.
    """
    step = int(transaction["step"])
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")

    tx_type = str(transaction["type"]).upper().strip()
    if tx_type not in TRANSACTION_TYPES:
        raise ValueError(
            f"Unsupported transaction type '{tx_type}'. Expected one of {TRANSACTION_TYPES}."
        )

    amount = float(transaction["amount"])
    if not np.isfinite(amount) or amount < 0.0:
        raise ValueError(f"amount must be finite and >= 0, got {amount}")

    name_dest = str(transaction.get("nameDest", "") or "")
    d_hist = [h for h in (dest_history or []) if int(h["step"]) < step]

    hour = float((step - 1) % 24)
    hour_sin = float(np.sin(2.0 * np.pi * hour / 24.0))
    hour_cos = float(np.cos(2.0 * np.pi * hour / 24.0))

    amt_f32 = float(np.float32(amount))
    amt_log = float(np.float32(np.log1p(max(amt_f32, 0.0))))

    feats: Dict[str, float] = {
        "amount": amt_f32,
        "amount_log": amt_log,
        "is_zero_amount": 1.0 if amt_f32 == 0.0 else 0.0,
        "dest_is_merchant": 1.0 if name_dest.startswith("M") else 0.0,
        "hour": hour,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "is_risky_type": 1.0 if tx_type in ("CASH_OUT", "TRANSFER") else 0.0,
    }
    for t in TRANSACTION_TYPES:
        feats[f"type_{t}"] = 1.0 if tx_type == t else 0.0

    dc_n = len(d_hist)
    if dc_n > 0:
        d_amts = [max(float(h["amount"]), 0.0) for h in d_hist]
        d_steps = [int(h["step"]) for h in d_hist]
        d_sum = float(np.float32(sum(d_amts)))
        d_avg = float(np.float32(d_sum / dc_n))
        d_max = float(np.float32(max(d_amts)))
        d_first = min(d_steps)
        d_uniq_orig = float(len({str(h.get("nameOrig", i)) for i, h in enumerate(d_hist)}))
        elapsed_d = max(1, step - d_first)
        d_vel = float(np.float32(dc_n / elapsed_d))
        d_24h = float(sum(1 for s in d_steps if s >= step - 24))

        d_avg_log = float(np.float32(np.log1p(d_avg)))
        d_sum_log = float(np.float32(np.log1p(d_sum)))
        d_max_log = float(np.float32(np.log1p(d_max)))

        feats["dest_prev_tx_count"] = float(dc_n)
        feats["dest_prev_total_amount"] = d_sum
        feats["dest_prev_avg_amount"] = d_avg
        feats["dest_prev_max_amount"] = d_max
        feats["dest_prev_unique_orig_count"] = d_uniq_orig
        feats["amount_diff_dest_avg"] = float(np.float32(amt_f32 - d_avg))
        feats["amount_ratio_dest_avg"] = float(np.float32(amt_f32 / (d_avg + 1.0)))
        feats["dest_tx_velocity"] = d_vel
        feats["dest_prev_24h_count"] = d_24h
        feats["dest_burst_ratio"] = float(np.float32(d_24h / (d_vel * 24.0 + 1e-3)))
        feats["dest_is_unseen"] = 0.0

        for t_key, feat_key in [
            ("CASH_IN", "dest_prev_cashin_share"),
            ("CASH_OUT", "dest_prev_cashout_share"),
            ("TRANSFER", "dest_prev_transfer_share"),
        ]:
            cnt_t = sum(1 for h in d_hist if str(h.get("type", "")).upper().strip() == t_key)
            feats[feat_key] = float(np.float32(cnt_t / dc_n))

        feats["dest_prev_avg_amount_log"] = d_avg_log
        feats["dest_prev_total_amount_log"] = d_sum_log
        feats["dest_prev_max_amount_log"] = d_max_log
        feats["amount_log_diff_dest_avg"] = float(np.float32(amt_log - d_avg_log))
        feats["amount_ratio_dest_max"] = float(np.float32(amt_f32 / (d_max + 1.0)))
        feats["dest_orig_concentration"] = float(np.float32(dc_n / max(d_uniq_orig, 1.0)))
    else:
        feats["dest_prev_tx_count"] = 0.0
        feats["dest_prev_total_amount"] = 0.0
        feats["dest_prev_avg_amount"] = 0.0
        feats["dest_prev_max_amount"] = 0.0
        feats["dest_prev_unique_orig_count"] = 0.0
        feats["amount_diff_dest_avg"] = float("nan")
        feats["amount_ratio_dest_avg"] = float("nan")
        feats["dest_tx_velocity"] = 0.0
        feats["dest_prev_24h_count"] = 0.0
        feats["dest_burst_ratio"] = 0.0
        feats["dest_is_unseen"] = 1.0
        feats["dest_prev_cashin_share"] = 0.0
        feats["dest_prev_cashout_share"] = 0.0
        feats["dest_prev_transfer_share"] = 0.0
        feats["dest_prev_avg_amount_log"] = 0.0
        feats["dest_prev_total_amount_log"] = 0.0
        feats["dest_prev_max_amount_log"] = 0.0
        feats["amount_log_diff_dest_avg"] = float("nan")
        feats["amount_ratio_dest_max"] = float("nan")
        feats["dest_orig_concentration"] = float("nan")

    return feats
