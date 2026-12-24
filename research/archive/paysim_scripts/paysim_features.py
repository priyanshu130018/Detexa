"""Leakage-free feature engineering for PaySim fraud detection.

CRITICAL TEMPORAL & LEAKAGE GUARANTEES:
1. Post-authorization balance columns (`oldbalanceOrg`, `newbalanceOrig`,
   `oldbalanceDest`, `newbalanceDest`), rule flags (`isFlaggedFraud`), and the
   target (`isFraud`) are NEVER used as model inputs.
2. Raw account identifiers (`nameOrig`, `nameDest`) are NEVER passed to the model;
   they are used only to compute causal behavioural statistics and account type
   prefix indicators (`dest_is_merchant`).
3. PaySim provides only integer hourly `step` values with no intra-step order.
   Therefore, all historical behavioural statistics for a transaction at step `s`
   are computed STRICTLY from completed steps `< s`. Transactions in the same
   step `s` are never leaked into each other's history.
4. No future transactions and no fraud labels are used when computing any feature.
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

BASELINE_FEATURE_COLUMNS: List[str] = [
    "step",
    "day",
    "hour_sin",
    "hour_cos",
    "amount",
    "amount_log",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
]

BEHAVIOURAL_FEATURE_COLUMNS: List[str] = [
    # Temporal (cyclical & step-independent time of day)
    "hour",
    "hour_sin",
    "hour_cos",
    # Transaction core
    "amount",
    "amount_log",
    "is_zero_amount",
    "dest_is_merchant",
    "type_CASH_IN",
    "type_CASH_OUT",
    "type_DEBIT",
    "type_PAYMENT",
    "type_TRANSFER",
    # Origin causal behavioural history (steps < s)
    "orig_prev_tx_count",
    "orig_prev_total_amount",
    "orig_prev_avg_amount",
    "orig_prev_max_amount",
    "orig_prev_unique_dest_count",
    "orig_hours_since_last_tx",
    "orig_tx_velocity",
    "orig_prev_24h_count",
    "orig_prev_transfer_share",
    "orig_prev_cashout_share",
    "orig_prev_payment_share",
    "orig_prev_cashin_share",
    "orig_prev_debit_share",
    "orig_prev_incoming_count",
    # Destination causal behavioural history (steps < s)
    "dest_prev_tx_count",
    "dest_prev_total_amount",
    "dest_prev_avg_amount",
    "dest_prev_max_amount",
    "dest_prev_unique_orig_count",
    "dest_hours_since_last_tx",
    "dest_tx_velocity",
    "dest_prev_24h_count",
    "dest_prev_outgoing_count",
    "dest_burst_ratio",
    # Relative transaction behaviour
    "amount_diff_orig_avg",
    "amount_ratio_orig_avg",
    "amount_ratio_orig_total",
    "amount_diff_dest_avg",
    "amount_ratio_dest_avg",
    # Causal platform volume context (steps < s)
    "prev_step_tx_count",
    "prev_24h_mean_tx_per_step",
]

# Drift-resistant 41-feature production-candidate subset (excludes macro step-volume
# confounders that drift 7x-15x across simulation regimes).
BEHAVIOURAL_41_FEATURE_COLUMNS: List[str] = [
    c
    for c in BEHAVIOURAL_FEATURE_COLUMNS
    if c not in ("prev_step_tx_count", "prev_24h_mean_tx_per_step")
]


def build_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the exact 11-feature matrix from paysim_fraud_training.ipynb."""
    step_values = df["step"].astype("int32")
    day = ((step_values - 1) // 24).astype("int8")
    hour = ((step_values - 1) % 24).astype("int8")
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0).astype("float32")
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0).astype("float32")
    amount = df["amount"].astype("float32")
    amount_log = np.log1p(amount.clip(lower=0.0)).astype("float32")

    out = pd.DataFrame(
        {
            "step": df["step"].astype("int16"),
            "day": day,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "amount": amount,
            "amount_log": amount_log,
        },
        index=df.index,
    )
    tx_type = df["type"].astype(str)
    for t in TRANSACTION_TYPES:
        out[f"type_{t}"] = (tx_type == t).astype("uint8")
    return out[BASELINE_FEATURE_COLUMNS]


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


def _compute_role_causal_stats(
    codes: np.ndarray,
    counterparty_codes: np.ndarray,
    steps: np.ndarray,
    amounts: np.ndarray,
    type_codes: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """Compute strictly prior-step (< step) stats for one account role (origin or dest).

    Returns
    -------
    stats : dict of 1D arrays aligned with input rows
    step_cum_lookup : dict mapping account_code -> (unique_steps, inclusive_cum_counts)
                      only populated for accounts needed for cross-role lookup if desired,
                      actually populated for all accounts? No, we return lightweight arrays
                      and let caller query cross-role overlap cleanly!
    """
    n = len(codes)
    if n == 0:
        empty_f = np.zeros(0, dtype=np.float32)
        out = {
            "prev_cnt": empty_f,
            "prev_sum": empty_f,
            "prev_max": empty_f,
            "prev_uniq": empty_f,
            "hrs_last": empty_f,
            "vel": empty_f,
            "prev_24h": empty_f,
        }
        if type_codes is not None:
            out["tshares"] = np.zeros((0, 5), dtype=np.float32)
        return out, {}

    perm = np.lexsort((steps, codes))
    c_s = codes[perm]
    s_s = steps[perm]
    a_s = amounts[perm]
    cp_s = counterparty_codes[perm]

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
    last_step_prior_g = np.empty(g, dtype=np.int32)
    last_step_prior_g[0] = -1
    if g > 1:
        last_step_prior_g[1:] = grp_steps[:-1]
    last_step_prior_g[new_c] = -1

    hrs_last_g = np.where(
        prior_cnt_g > 0, (grp_steps - last_step_prior_g).astype(np.float32), np.nan
    ).astype(np.float32)
    elapsed_g = np.maximum(1, grp_steps - first_step_g).astype(np.float32)
    vel_g = np.where(prior_cnt_g > 0, prior_cnt_g / elapsed_g, 0.0).astype(np.float32)

    prior_sum_g = np.zeros(g, dtype=np.float32)
    prior_max_g = np.zeros(g, dtype=np.float32)
    prior_24h_g = np.zeros(g, dtype=np.float32)
    prior_uniq_g = np.zeros(g, dtype=np.float32)

    # Only accounts appearing in >= 2 distinct steps can have non-zero prior_sum, prior_max, prior_24h, prior_uniq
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

            # Update state with group gi
            cur_sum += float(grp_sum[gi])
            gm = float(grp_max[gi])
            if gm > cur_max:
                cur_max = gm
            win_cnt += int(grp_cnt[gi])
            rs = int(grp_starts[gi])
            re = int(grp_ends[gi])
            for r in range(rs, re):
                seen_cp.add(int(cp_s[r]))

    # Scatter group-level values back to sorted rows, then unsort to original order
    def _unsort_from_grp(arr_g: np.ndarray) -> np.ndarray:
        sorted_vals = np.repeat(arr_g, grp_cnt)
        out_arr = np.empty(n, dtype=arr_g.dtype)
        out_arr[perm] = sorted_vals
        return out_arr

    stats: Dict[str, np.ndarray] = {
        "prev_cnt": _unsort_from_grp(prior_cnt_g),
        "prev_sum": _unsort_from_grp(prior_sum_g),
        "prev_max": _unsort_from_grp(prior_max_g),
        "prev_uniq": _unsort_from_grp(prior_uniq_g),
        "hrs_last": _unsort_from_grp(hrs_last_g),
        "vel": _unsort_from_grp(vel_g),
        "prev_24h": _unsort_from_grp(prior_24h_g),
    }

    if type_codes is not None:
        t_s = type_codes[perm]
        tshares_g = np.zeros((g, 5), dtype=np.float32)
        denom = np.maximum(prior_cnt_g, 1.0)
        for t_idx in range(5):
            grp_tc = np.add.reduceat((t_s == t_idx).astype(np.int32), grp_starts)
            prior_tc = _segmented_prior_cumsum(grp_tc, new_c, c_starts).astype(np.float32)
            tshares_g[:, t_idx] = np.where(prior_cnt_g > 0, prior_tc / denom, 0.0)
        tshares_sorted = np.repeat(tshares_g, grp_cnt, axis=0)
        tshares_out = np.empty((n, 5), dtype=np.float32)
        tshares_out[perm] = tshares_sorted
        stats["tshares"] = tshares_out

    # Package lightweight per-code (grp_steps, grp_cum_cnt) for cross-role lookup
    step_history = (grp_codes, c_starts, c_ends, grp_steps, grp_cnt)
    return stats, step_history


def _lookup_cross_role_prior_counts(
    query_codes: np.ndarray,
    query_steps: np.ndarray,
    ref_step_history: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """For each row `(query_codes[i], query_steps[i])`, return total count in `ref` with step < query_steps[i]."""
    n = len(query_codes)
    out = np.zeros(n, dtype=np.float32)
    grp_codes, c_starts, c_ends, grp_steps, grp_cnt = ref_step_history
    if len(grp_codes) == 0 or n == 0:
        return out

    ref_unique_codes = grp_codes[c_starts]
    # Fast membership mask via searchsorted
    pos = np.searchsorted(ref_unique_codes, query_codes)
    valid = pos < len(ref_unique_codes)
    matched = np.zeros(n, dtype=bool)
    matched[valid] = ref_unique_codes[pos[valid]] == query_codes[valid]

    hit_rows = np.flatnonzero(matched)
    for i in hit_rows:
        k = int(pos[i])
        gs = int(c_starts[k])
        ge = int(c_ends[k])
        q_step = int(query_steps[i])
        total = 0
        for gi in range(gs, ge):
            if grp_steps[gi] < q_step:
                total += int(grp_cnt[gi])
            else:
                break
        out[i] = float(total)
    return out


def build_behavioural_features_batch(
    df: pd.DataFrame,
    include_step_feature: bool = False,
) -> pd.DataFrame:
    """Compute strictly causal behavioural features for a PaySim DataFrame.

    All transactions at step `s` only observe account and platform statistics
    accumulated from strictly earlier steps `< s`.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns `step`, `type`, `amount`, `nameOrig`, `nameDest`.
    include_step_feature : bool
        Whether to include raw `step` as an additional column (default False).

    Returns
    -------
    pd.DataFrame
        Feature matrix aligned to `df.index`.
    """
    required = {"step", "type", "amount", "nameOrig", "nameDest"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    n = len(df)
    steps = df["step"].to_numpy(dtype=np.int32)
    amounts = np.maximum(df["amount"].to_numpy(dtype=np.float64), 0.0)

    type_map = {t: idx for idx, t in enumerate(TRANSACTION_TYPES)}
    tx_type_str = df["type"].astype(str).to_numpy()
    type_codes = np.array([type_map[t] for t in tx_type_str], dtype=np.int8)

    orig_names = df["nameOrig"].astype(str).to_numpy()
    dest_names = df["nameDest"].astype(str).to_numpy()
    dest_is_merchant = np.fromiter(
        (1 if s.startswith("M") else 0 for s in dest_names),
        dtype=np.uint8,
        count=n,
    )

    # Unified account integer encoding
    combined = np.empty(2 * n, dtype=object)
    combined[:n] = orig_names
    combined[n:] = dest_names
    all_codes, _ = pd.factorize(combined, sort=False)
    del combined
    orig_codes = all_codes[:n].astype(np.int32)
    dest_codes = all_codes[n:].astype(np.int32)
    del all_codes

    orig_stats, orig_hist = _compute_role_causal_stats(
        orig_codes, dest_codes, steps, amounts, type_codes=type_codes
    )
    dest_stats, dest_hist = _compute_role_causal_stats(
        dest_codes, orig_codes, steps, amounts, type_codes=None
    )

    orig_in_cnt = _lookup_cross_role_prior_counts(orig_codes, steps, dest_hist)
    dest_out_cnt = _lookup_cross_role_prior_counts(dest_codes, steps, orig_hist)

    # Global platform step-level volume strictly from steps < current step
    if n > 0:
        max_s = int(steps.max())
        step_counts = np.bincount(steps, minlength=max_s + 1).astype(np.float64)
        # prev_step_tx_count[s] = step_counts[s - 1] for s > 1 else NaN
        prev_step_lut = np.full(max_s + 1, np.nan, dtype=np.float32)
        prev_24h_lut = np.full(max_s + 1, np.nan, dtype=np.float32)
        cum_vol = np.cumsum(step_counts)
        for s in range(2, max_s + 1):
            prev_step_lut[s] = float(step_counts[s - 1])
            win_start = max(1, s - 24)
            n_win = s - win_start
            prev_24h_lut[s] = float((cum_vol[s - 1] - cum_vol[win_start - 1]) / n_win)
        f_prev_step_cnt = prev_step_lut[steps]
        f_prev_24h_mean_cnt = prev_24h_lut[steps]
    else:
        f_prev_step_cnt = np.zeros(0, dtype=np.float32)
        f_prev_24h_mean_cnt = np.zeros(0, dtype=np.float32)

    o_cnt = orig_stats["prev_cnt"]
    o_sum = orig_stats["prev_sum"]
    o_avg = np.where(o_cnt > 0, o_sum / np.maximum(o_cnt, 1.0), 0.0).astype(np.float32)

    d_cnt = dest_stats["prev_cnt"]
    d_sum = dest_stats["prev_sum"]
    d_avg = np.where(d_cnt > 0, d_sum / np.maximum(d_cnt, 1.0), 0.0).astype(np.float32)
    d_vel = dest_stats["vel"]
    d_24h = dest_stats["prev_24h"]
    d_burst = np.where(d_cnt > 0, d_24h / (d_vel * 24.0 + 1e-3), 0.0).astype(np.float32)

    amt_f32 = amounts.astype(np.float32)
    amt_diff_orig = np.where(o_cnt > 0, amt_f32 - o_avg, np.nan).astype(np.float32)
    amt_ratio_orig = np.where(o_cnt > 0, amt_f32 / (o_avg + 1.0), np.nan).astype(np.float32)
    amt_ratio_orig_tot = np.where(o_cnt > 0, amt_f32 / (o_sum + 1.0), np.nan).astype(np.float32)
    amt_diff_dest = np.where(d_cnt > 0, amt_f32 - d_avg, np.nan).astype(np.float32)
    amt_ratio_dest = np.where(d_cnt > 0, amt_f32 / (d_avg + 1.0), np.nan).astype(np.float32)

    hour = ((steps - 1) % 24).astype("int8")
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0).astype("float32")
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0).astype("float32")
    amt_log = np.log1p(amt_f32).astype("float32")
    is_zero = (amt_f32 == 0.0).astype("uint8")

    o_tshares = orig_stats["tshares"]

    data_dict: Dict[str, Any] = {
        "hour": hour,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "amount": amt_f32,
        "amount_log": amt_log,
        "is_zero_amount": is_zero,
        "dest_is_merchant": dest_is_merchant,
    }
    for t_idx, t_name in enumerate(TRANSACTION_TYPES):
        data_dict[f"type_{t_name}"] = (type_codes == t_idx).astype("uint8")

    data_dict.update(
        {
            "orig_prev_tx_count": o_cnt,
            "orig_prev_total_amount": o_sum,
            "orig_prev_avg_amount": o_avg,
            "orig_prev_max_amount": orig_stats["prev_max"],
            "orig_prev_unique_dest_count": orig_stats["prev_uniq"],
            "orig_hours_since_last_tx": orig_stats["hrs_last"],
            "orig_tx_velocity": orig_stats["vel"],
            "orig_prev_24h_count": orig_stats["prev_24h"],
            "orig_prev_cashin_share": o_tshares[:, 0],
            "orig_prev_cashout_share": o_tshares[:, 1],
            "orig_prev_debit_share": o_tshares[:, 2],
            "orig_prev_payment_share": o_tshares[:, 3],
            "orig_prev_transfer_share": o_tshares[:, 4],
            "orig_prev_incoming_count": orig_in_cnt,
            "dest_prev_tx_count": d_cnt,
            "dest_prev_total_amount": d_sum,
            "dest_prev_avg_amount": d_avg,
            "dest_prev_max_amount": dest_stats["prev_max"],
            "dest_prev_unique_orig_count": dest_stats["prev_uniq"],
            "dest_hours_since_last_tx": dest_stats["hrs_last"],
            "dest_tx_velocity": d_vel,
            "dest_prev_24h_count": d_24h,
            "dest_prev_outgoing_count": dest_out_cnt,
            "dest_burst_ratio": d_burst,
            "amount_diff_orig_avg": amt_diff_orig,
            "amount_ratio_orig_avg": amt_ratio_orig,
            "amount_ratio_orig_total": amt_ratio_orig_tot,
            "amount_diff_dest_avg": amt_diff_dest,
            "amount_ratio_dest_avg": amt_ratio_dest,
            "prev_step_tx_count": f_prev_step_cnt,
            "prev_24h_mean_tx_per_step": f_prev_24h_mean_cnt,
        }
    )

    cols = list(BEHAVIOURAL_FEATURE_COLUMNS)
    if include_step_feature:
        data_dict["step"] = steps.astype("int16")
        cols = ["step"] + cols

    return pd.DataFrame(data_dict, columns=cols, index=df.index)


def featurize_single_transaction(
    transaction: Mapping[str, Any],
    origin_history: Optional[Sequence[Mapping[str, Any]]] = None,
    dest_history: Optional[Sequence[Mapping[str, Any]]] = None,
    origin_incoming_history: Optional[Sequence[Mapping[str, Any]]] = None,
    dest_outgoing_history: Optional[Sequence[Mapping[str, Any]]] = None,
    platform_step_counts: Optional[Mapping[int, int]] = None,
    include_step_feature: bool = False,
) -> Dict[str, float]:
    """Compute the exact same causal behavioural feature vector for one transaction.

    Only historical events with `event["step"] < transaction["step"]` are used,
    enforcing the strict completed-step causal rule even if a caller passes
    same-step or future events in history lists.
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
    if not np.isfinite(amount) or amount < 0:
        raise ValueError(f"amount must be finite and >= 0, got {amount}")

    name_dest = str(transaction.get("nameDest", ""))

    # Filter strictly earlier steps (< step)
    o_hist = [h for h in (origin_history or []) if int(h["step"]) < step]
    d_hist = [h for h in (dest_history or []) if int(h["step"]) < step]
    o_in_hist = [h for h in (origin_incoming_history or []) if int(h["step"]) < step]
    d_out_hist = [h for h in (dest_outgoing_history or []) if int(h["step"]) < step]

    hour = (step - 1) % 24
    hour_sin = float(np.sin(2.0 * np.pi * hour / 24.0))
    hour_cos = float(np.cos(2.0 * np.pi * hour / 24.0))

    feats: Dict[str, float] = {}
    if include_step_feature:
        feats["step"] = float(step)
    feats["hour"] = float(hour)
    feats["hour_sin"] = hour_sin
    feats["hour_cos"] = hour_cos
    feats["amount"] = float(np.float32(amount))
    feats["amount_log"] = float(np.float32(np.log1p(max(amount, 0.0))))
    feats["is_zero_amount"] = 1.0 if amount == 0.0 else 0.0
    feats["dest_is_merchant"] = 1.0 if name_dest.startswith("M") else 0.0

    for t in TRANSACTION_TYPES:
        feats[f"type_{t}"] = 1.0 if tx_type == t else 0.0

    # Origin history
    oc_n = len(o_hist)
    if oc_n > 0:
        o_amts = [max(float(h["amount"]), 0.0) for h in o_hist]
        o_steps = [int(h["step"]) for h in o_hist]
        o_sum = sum(o_amts)
        o_avg = o_sum / oc_n
        o_max = max(o_amts)
        o_first = min(o_steps)
        o_last = max(o_steps)
        o_uniq_dest = len({str(h.get("nameDest", i)) for i, h in enumerate(o_hist)})
        elapsed_o = max(1, step - o_first)
        o_24h = sum(1 for s in o_steps if s >= step - 24)
        feats["orig_prev_tx_count"] = float(oc_n)
        feats["orig_prev_total_amount"] = float(np.float32(o_sum))
        feats["orig_prev_avg_amount"] = float(np.float32(o_avg))
        feats["orig_prev_max_amount"] = float(np.float32(o_max))
        feats["orig_prev_unique_dest_count"] = float(o_uniq_dest)
        feats["orig_hours_since_last_tx"] = float(step - o_last)
        feats["orig_tx_velocity"] = float(np.float32(oc_n / elapsed_o))
        feats["orig_prev_24h_count"] = float(o_24h)
        for t in TRANSACTION_TYPES:
            t_cnt = sum(1 for h in o_hist if str(h.get("type", "")).upper() == t)
            feats[f"orig_prev_{t.lower().replace('_', '')}_share"] = float(
                np.float32(t_cnt / oc_n)
            )
        feats["amount_diff_orig_avg"] = float(np.float32(amount - o_avg))
        feats["amount_ratio_orig_avg"] = float(np.float32(amount / (o_avg + 1.0)))
        feats["amount_ratio_orig_total"] = float(np.float32(amount / (o_sum + 1.0)))
    else:
        feats["orig_prev_tx_count"] = 0.0
        feats["orig_prev_total_amount"] = 0.0
        feats["orig_prev_avg_amount"] = 0.0
        feats["orig_prev_max_amount"] = 0.0
        feats["orig_prev_unique_dest_count"] = 0.0
        feats["orig_hours_since_last_tx"] = float("nan")
        feats["orig_tx_velocity"] = 0.0
        feats["orig_prev_24h_count"] = 0.0
        for t in TRANSACTION_TYPES:
            feats[f"orig_prev_{t.lower().replace('_', '')}_share"] = 0.0
        feats["amount_diff_orig_avg"] = float("nan")
        feats["amount_ratio_orig_avg"] = float("nan")
        feats["amount_ratio_orig_total"] = float("nan")

    feats["orig_prev_incoming_count"] = float(len(o_in_hist))

    # Destination history
    dc_n = len(d_hist)
    if dc_n > 0:
        d_amts = [max(float(h["amount"]), 0.0) for h in d_hist]
        d_steps = [int(h["step"]) for h in d_hist]
        d_sum = sum(d_amts)
        d_avg = d_sum / dc_n
        d_max = max(d_amts)
        d_first = min(d_steps)
        d_last = max(d_steps)
        d_uniq_orig = len({str(h.get("nameOrig", i)) for i, h in enumerate(d_hist)})
        elapsed_d = max(1, step - d_first)
        d_vel = dc_n / elapsed_d
        d_24h = sum(1 for s in d_steps if s >= step - 24)
        feats["dest_prev_tx_count"] = float(dc_n)
        feats["dest_prev_total_amount"] = float(np.float32(d_sum))
        feats["dest_prev_avg_amount"] = float(np.float32(d_avg))
        feats["dest_prev_max_amount"] = float(np.float32(d_max))
        feats["dest_prev_unique_orig_count"] = float(d_uniq_orig)
        feats["dest_hours_since_last_tx"] = float(step - d_last)
        feats["dest_tx_velocity"] = float(np.float32(d_vel))
        feats["dest_prev_24h_count"] = float(d_24h)
        feats["dest_burst_ratio"] = float(np.float32(d_24h / (d_vel * 24.0 + 1e-3)))
        feats["amount_diff_dest_avg"] = float(np.float32(amount - d_avg))
        feats["amount_ratio_dest_avg"] = float(np.float32(amount / (d_avg + 1.0)))
    else:
        feats["dest_prev_tx_count"] = 0.0
        feats["dest_prev_total_amount"] = 0.0
        feats["dest_prev_avg_amount"] = 0.0
        feats["dest_prev_max_amount"] = 0.0
        feats["dest_prev_unique_orig_count"] = 0.0
        feats["dest_hours_since_last_tx"] = float("nan")
        feats["dest_tx_velocity"] = 0.0
        feats["dest_prev_24h_count"] = 0.0
        feats["dest_burst_ratio"] = 0.0
        feats["amount_diff_dest_avg"] = float("nan")
        feats["amount_ratio_dest_avg"] = float("nan")

    feats["dest_prev_outgoing_count"] = float(len(d_out_hist))

    # Platform step volume context (strictly steps < step)
    if step > 1 and platform_step_counts:
        feats["prev_step_tx_count"] = float(platform_step_counts.get(step - 1, 0))
        win_start = max(1, step - 24)
        win_vals = [platform_step_counts.get(s, 0) for s in range(win_start, step)]
        feats["prev_24h_mean_tx_per_step"] = float(np.float32(np.mean(win_vals)))
    else:
        feats["prev_step_tx_count"] = float("nan")
        feats["prev_24h_mean_tx_per_step"] = float("nan")

    return feats
