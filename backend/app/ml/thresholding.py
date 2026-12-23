"""
app/ml/thresholding.py
─────────────────────────────────────────────────────────────────────────────
Cost-based threshold optimization and three-tier decision classification:
  - approve     (score < step_up_otp_threshold)
  - step-up OTP (step_up_otp_threshold <= score < block_threshold)
  - block       (score >= block_threshold)

Minimizes expected total cost on validation:
  Total Cost (INR) = FN * cost_missed_fraud_inr + FP * cost_false_block_inr
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from app.core.config import settings

TierDecision = Literal["approve", "step-up OTP", "block"]


@dataclass
class CostThresholdSummary:
    cost_missed_fraud_inr: float
    cost_false_block_inr: float
    cost_optimal_threshold: float
    step_up_otp_threshold: float
    block_threshold: float
    min_validation_cost_inr: float
    validation_cost_per_txn_inr: float
    baseline_no_block_cost_inr: float
    cost_savings_inr: float
    fn_at_optimal: int
    fp_at_optimal: int
    tp_at_optimal: int
    tn_at_optimal: int
    tiers: Dict[str, Dict[str, Any]]
    cost_curve: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_cost_optimal_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    cost_missed_fraud_inr: Optional[float] = None,
    cost_false_block_inr: Optional[float] = None,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """
    Sweep candidate thresholds on validation predictions and return the threshold
    minimizing: FN * cost_missed_fraud_inr + FP * cost_false_block_inr.
    """
    y = np.asarray(y_true)
    scores = np.asarray(probs, dtype=np.float64)
    if y.ndim != 1 or not y.size or scores.shape != y.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected aligned, nonempty binary labels and scores")
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Scores must be probabilities")

    def paise(value):
        from decimal import Decimal
        amount = Decimal(str(value)) * 100
        if not amount.is_finite() or amount < 0 or amount != amount.to_integral_value():
            raise ValueError("Costs must be finite, nonnegative whole paise")
        return int(amount)

    missed = paise(settings.cost_missed_fraud_inr if cost_missed_fraud_inr is None else cost_missed_fraud_inr)
    friction = paise(settings.cost_false_block_inr if cost_false_block_inr is None else cost_false_block_inr)
    if max(missed, friction) * y.size > np.iinfo(np.int64).max:
        raise ValueError("Total costs exceed supported paise range")

    # Each distinct score starts a tied group. A sentinel above 1 permits no alerts.
    order = scores.argsort()
    sorted_scores = scores[order]
    ceiling = np.nextafter(1.0, np.inf)
    if thresholds is None:
        grid = np.append(np.unique(sorted_scores), ceiling)
    else:
        grid = np.asarray(thresholds, dtype=np.float64)
        if grid.ndim != 1 or not grid.size or not np.all((grid >= 0) & (grid <= ceiling)):
            raise ValueError("Invalid candidate thresholds")

    below = sorted_scores.searchsorted(grid, side="left")
    positives = np.r_[0, np.cumsum(y[order], dtype=np.int64)]
    fn = positives[below]
    tn = below - fn
    tp = positives[-1] - fn
    fp = y.size - below - tp
    costs = fn * missed + fp * friction
    # Prefer fewer false alerts, then fewer misses for equal total costs.
    best = np.lexsort((fn, fp, costs))[0]

    def stats(i):
        return {
            "threshold": float(grid[i]),
            "total_cost_inr": int(costs[i]) / 100,
            "missed_fraud_cost_inr": int(fn[i]) * missed / 100,
            "false_positive_cost_inr": int(fp[i]) * friction / 100,
            "cost_per_txn_inr": round(int(costs[i]) / (100 * y.size), 4),
            "tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i]), "tn": int(tn[i]),
        }

    sample = np.unique(np.r_[np.linspace(0, grid.size - 1, 19, dtype=int), best])
    return float(grid[best]), stats(best), [stats(i) for i in sample]


def evaluate_fixed_thresholds(y_true, probs, summary, f1_threshold):
    """Report binary alert costs on unseen data without retuning either cutoff."""
    return {
        name: compute_cost_optimal_threshold(
            y_true, probs, summary["cost_missed_fraud_inr"], summary["cost_false_block_inr"],
            thresholds=[cutoff],
        )[1]
        for name, cutoff in (("f1", f1_threshold), ("cost", summary["cost_optimal_threshold"]))
    }


def compute_three_tier_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    cost_missed_fraud_inr: Optional[float] = None,
    cost_false_block_inr: Optional[float] = None,
    val_f1_threshold: Optional[float] = None,
) -> CostThresholdSummary:
    """
    Compute cost-minimizing threshold on validation and derive the three operational tiers:
      - approve:     score < step_up_otp_threshold
      - step-up OTP: step_up_otp_threshold <= score < block_threshold
      - block:       score >= block_threshold
    """
    c_fn = float(settings.cost_missed_fraud_inr if cost_missed_fraud_inr is None else cost_missed_fraud_inr)
    c_fp = float(settings.cost_false_block_inr if cost_false_block_inr is None else cost_false_block_inr)

    y_arr = np.asarray(y_true)
    p_arr = np.asarray(probs, dtype=np.float64)

    opt_thr, opt_stats, curve = compute_cost_optimal_threshold(
        y_arr,
        p_arr,
        cost_missed_fraud_inr=c_fn,
        cost_false_block_inr=c_fp,
    )

    # Only the binary alert boundary is optimized. OTP efficacy is unknown.
    step_up_otp_thr = opt_thr
    block_thr = 1.0 if val_f1_threshold is None else float(val_f1_threshold)
    if not 0 <= block_thr <= 1:
        raise ValueError("Invalid F1 threshold")
    if block_thr <= opt_thr:
        block_thr = float(np.nextafter(1.0, np.inf))

    baseline_cost = float(np.sum(y_arr == 1) * c_fn)
    min_cost = float(opt_stats["total_cost_inr"])

    tiers = {
        "approve": {
            "label": "approve",
            "action": "ALLOW",
            "min_score": 0.0,
            "max_score": step_up_otp_thr,
            "rule": f"score < {step_up_otp_thr}",
        },
        "step_up_otp": {
            "label": "step-up OTP",
            "action": "CHALLENGE",
            "min_score": step_up_otp_thr,
            "max_score": block_thr,
            "rule": f"{step_up_otp_thr} <= score < {block_thr}",
        },
        "block": {
            "label": "block",
            "action": "BLOCK",
            "min_score": block_thr,
            "max_score": 1.0,
            "rule": f"score >= {block_thr}",
        },
    }

    return CostThresholdSummary(
        cost_missed_fraud_inr=c_fn,
        cost_false_block_inr=c_fp,
        cost_optimal_threshold=opt_thr,
        step_up_otp_threshold=step_up_otp_thr,
        block_threshold=block_thr,
        min_validation_cost_inr=round(min_cost, 2),
        validation_cost_per_txn_inr=float(opt_stats["cost_per_txn_inr"]),
        baseline_no_block_cost_inr=round(baseline_cost, 2),
        cost_savings_inr=round(baseline_cost - min_cost, 2),
        fn_at_optimal=int(opt_stats["fn"]),
        fp_at_optimal=int(opt_stats["fp"]),
        tp_at_optimal=int(opt_stats["tp"]),
        tn_at_optimal=int(opt_stats["tn"]),
        tiers=tiers,
        cost_curve=curve,
    )


def classify_three_tier(
    score: float,
    step_up_otp_threshold: Optional[float] = None,
    block_threshold: Optional[float] = None,
) -> TierDecision:
    """
    Classify a fraud probability score into one of three cost-based tiers:
      - 'approve'
      - 'step-up OTP'
      - 'block'
    """
    if step_up_otp_threshold is None or block_threshold is None:
        loaded = get_active_three_tier_thresholds()
        if step_up_otp_threshold is None:
            step_up_otp_threshold = loaded["step_up_otp_threshold"]
        if block_threshold is None:
            block_threshold = loaded["block_threshold"]

    s = float(score)
    if not 0 <= s <= 1 or not 0 <= step_up_otp_threshold <= block_threshold <= np.nextafter(1.0, np.inf):
        raise ValueError("Invalid score or tier boundaries")
    if s >= float(block_threshold):
        return "block"
    if s >= float(step_up_otp_threshold):
        return "step-up OTP"
    return "approve"


def get_active_three_tier_thresholds() -> Dict[str, float]:
    """Load saved cost-based three-tier thresholds from evaluation_results.json with safe config fallback."""
    from app.core.model_metrics import load_evaluation_results

    eval_data = load_evaluation_results()
    cost_cfg = eval_data.get("cost_based_thresholds")
    if isinstance(cost_cfg, dict):
        otp_thr = cost_cfg.get("step_up_otp_threshold")
        blk_thr = cost_cfg.get("block_threshold")
        if otp_thr is not None and blk_thr is not None:
            return {
                "cost_optimal_threshold": float(cost_cfg.get("cost_optimal_threshold", otp_thr)),
                "step_up_otp_threshold": float(otp_thr),
                "block_threshold": float(blk_thr),
            }

    return {
        "cost_optimal_threshold": float(settings.decision_threshold_allow),
        "step_up_otp_threshold": float(settings.decision_threshold_allow),
        "block_threshold": float(settings.decision_threshold_review),
    }
