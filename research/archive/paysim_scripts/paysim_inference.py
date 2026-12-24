"""Inference module for the PaySim v2 fraud detection research model.

Loads reproducible artifacts from `backend/artifacts/paysim_v2/` and scores incoming
transactions using strictly causal, authorization-time features with zero
post-authorization or target leakage.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

try:
    from backend.scripts.paysim.paysim_features import (
        BEHAVIOURAL_41_FEATURE_COLUMNS,
        EXCLUDED_LEAKAGE_COLUMNS,
        TRANSACTION_TYPES,
        build_behavioural_features_batch,
        featurize_single_transaction,
    )
except ImportError:
    try:
        from scripts.paysim.paysim_features import (
            BEHAVIOURAL_41_FEATURE_COLUMNS,
            EXCLUDED_LEAKAGE_COLUMNS,
            TRANSACTION_TYPES,
            build_behavioural_features_batch,
            featurize_single_transaction,
        )
    except ImportError:  # Allow running when `backend/scripts/paysim/` is directly on sys.path
        from paysim_features import (
            BEHAVIOURAL_41_FEATURE_COLUMNS,
            EXCLUDED_LEAKAGE_COLUMNS,
            TRANSACTION_TYPES,
            build_behavioural_features_batch,
            featurize_single_transaction,
        )

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts" / "paysim_v2"
FORBIDDEN_INPUT_FIELDS = frozenset(
    {"oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud", "isFraud"}
)


def _sanitize_history(
    records: Optional[Sequence[Mapping[str, Any]]],
    current_step: int,
) -> List[Dict[str, Any]]:
    """Filter history to valid records strictly from completed steps < current_step."""
    if not records:
        return []
    clean: List[Dict[str, Any]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            raise ValueError("Each history entry must be a mapping/dict.")
        if "step" not in rec or rec["step"] is None:
            raise ValueError("History entry missing required 'step'.")
        rec_step = int(rec["step"])
        if rec_step < 1 or rec_step >= current_step:
            # Strictly exclude same-step or future records to preserve causal rule
            continue
        rec_amt = float(rec.get("amount", 0.0))
        if not math.isfinite(rec_amt) or rec_amt < 0.0:
            raise ValueError(f"History entry has invalid amount: {rec.get('amount')}")
        clean.append(
            {
                "step": rec_step,
                "type": str(rec.get("type", "")).upper().strip(),
                "amount": rec_amt,
                "nameOrig": str(rec.get("nameOrig", "") or ""),
                "nameDest": str(rec.get("nameDest", "") or ""),
            }
        )
    return clean


def _validate_transaction(transaction: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate authorization-time inputs and reject post-authorization leakage fields."""
    if not isinstance(transaction, Mapping):
        raise ValueError("transaction must be a mapping/dict.")

    leaked = FORBIDDEN_INPUT_FIELDS.intersection(transaction.keys())
    if leaked:
        raise ValueError(
            f"Forbidden leakage/target fields present in inference input: {sorted(leaked)}. "
            "Remove post-authorization balances, isFlaggedFraud, and isFraud."
        )

    if "step" not in transaction or transaction["step"] is None:
        raise ValueError("Missing required field 'step'.")
    try:
        step_f = float(transaction["step"])
        if not math.isfinite(step_f) or step_f != int(step_f) or int(step_f) < 1:
            raise ValueError()
        step = int(step_f)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid 'step': {transaction.get('step')!r}. Must be integer >= 1.") from exc

    if "type" not in transaction or transaction["type"] is None:
        raise ValueError("Missing required field 'type'.")
    tx_type = str(transaction["type"]).upper().strip()
    if tx_type not in TRANSACTION_TYPES:
        raise ValueError(
            f"Invalid 'type': {transaction.get('type')!r}. Expected one of {TRANSACTION_TYPES}."
        )

    if "amount" not in transaction or transaction["amount"] is None:
        raise ValueError("Missing required field 'amount'.")
    try:
        amount = float(transaction["amount"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid 'amount': {transaction.get('amount')!r}.") from exc
    if not math.isfinite(amount) or amount < 0.0:
        raise ValueError(f"Invalid 'amount': {amount!r}. Must be finite and >= 0.")

    name_orig = str(transaction.get("nameOrig") or "")
    name_dest = str(transaction.get("nameDest") or "")

    return {
        "step": step,
        "type": tx_type,
        "amount": amount,
        "nameOrig": name_orig,
        "nameDest": name_dest,
    }


class PaySimFraudPredictor:
    """Reusable predictor backed by saved PaySim v2 artifacts."""

    def __init__(self, artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR) -> None:
        self.artifact_dir = Path(artifact_dir)
        if not self.artifact_dir.exists():
            raise FileNotFoundError(f"Artifact directory not found: {self.artifact_dir}")

        with open(self.artifact_dir / "feature_schema.json", "r", encoding="utf-8") as f:
            self.feature_schema = json.load(f)
        self.feature_columns: List[str] = list(self.feature_schema["feature_columns"])

        with open(self.artifact_dir / "decision_threshold.json", "r", encoding="utf-8") as f:
            thr_cfg = json.load(f)
        self.threshold: float = float(thr_cfg["selected_threshold_calibrated"])
        self.raw_threshold: float = float(thr_cfg["selected_threshold_raw"])

        with open(self.artifact_dir / "model_metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.model_version: str = str(self.metadata["model_version"])

        self.model = xgb.XGBClassifier()
        self.model.load_model(self.artifact_dir / "paysim_xgboost_v2.json")

        with open(self.artifact_dir / "calibrator_params.json", "r", encoding="utf-8") as f:
            self.calibrator_params = json.load(f)
        self.logit_eps: float = float(self.calibrator_params.get("eps", 1e-6))
        self.platt_coef: float = float(self.calibrator_params["coef"])
        self.platt_intercept: float = float(self.calibrator_params["intercept"])

    def _calibrate(self, raw_probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(raw_probs, self.logit_eps, 1.0 - self.logit_eps)
        logits = np.log(clipped / (1.0 - clipped))
        z = np.clip(self.platt_coef * logits + self.platt_intercept, -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_one(
        self,
        transaction: Mapping[str, Any],
        origin_history: Optional[Sequence[Mapping[str, Any]]] = None,
        dest_history: Optional[Sequence[Mapping[str, Any]]] = None,
        origin_incoming_history: Optional[Sequence[Mapping[str, Any]]] = None,
        dest_outgoing_history: Optional[Sequence[Mapping[str, Any]]] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Score one transaction given its strictly prior-step historical context."""
        tx = _validate_transaction(transaction)
        cur_step = tx["step"]

        o_hist = _sanitize_history(origin_history, cur_step)
        d_hist = _sanitize_history(dest_history, cur_step)
        o_in_hist = _sanitize_history(origin_incoming_history, cur_step)
        d_out_hist = _sanitize_history(dest_outgoing_history, cur_step)

        feat_dict = featurize_single_transaction(
            transaction=tx,
            origin_history=o_hist,
            dest_history=d_hist,
            origin_incoming_history=o_in_hist,
            dest_outgoing_history=d_out_hist,
            platform_step_counts=None,
            include_step_feature=False,
        )

        row_vec = np.array(
            [[feat_dict[col] for col in self.feature_columns]],
            dtype=np.float32,
        )
        raw_prob = float(self.model.predict_proba(row_vec)[0, 1])
        cal_prob = float(self._calibrate(np.array([raw_prob], dtype=np.float64))[0])

        active_thr = self.threshold if threshold is None else float(threshold)
        is_alert = bool(cal_prob >= active_thr)
        return {
            "status": "ok",
            "model_version": self.model_version,
            "fraud_probability": cal_prob,
            "raw_score": raw_prob,
            "risk_decision": "FLAG_FRAUD" if is_alert else "APPROVE",
            "is_fraud_alert": is_alert,
            "threshold": active_thr,
            "features_count": len(self.feature_columns),
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Score a batch DataFrame chronologically with strictly causal history."""
        leaked = FORBIDDEN_INPUT_FIELDS.intersection(df.columns)
        if leaked:
            raise ValueError(
                f"Forbidden leakage/target columns in batch input: {sorted(leaked)}"
            )
        feats_full = build_behavioural_features_batch(df, include_step_feature=False)
        X = feats_full[self.feature_columns].to_numpy(dtype=np.float32)
        raw_probs = self.model.predict_proba(X)[:, 1]
        cal_probs = self._calibrate(raw_probs.astype(np.float64))
        active_thr = self.threshold if threshold is None else float(threshold)
        decisions = np.where(cal_probs >= active_thr, "FLAG_FRAUD", "APPROVE")
        return pd.DataFrame(
            {
                "raw_score": raw_probs,
                "fraud_probability": cal_probs,
                "risk_decision": decisions,
                "is_fraud_alert": cal_probs >= active_thr,
            },
            index=df.index,
        )


@lru_cache(maxsize=4)
def get_predictor(artifact_dir: str = str(DEFAULT_ARTIFACT_DIR)) -> PaySimFraudPredictor:
    """Return a cached predictor instance for fast repeated inference."""
    return PaySimFraudPredictor(artifact_dir=artifact_dir)


def predict_fraud(
    transaction: Mapping[str, Any],
    origin_history: Optional[Sequence[Mapping[str, Any]]] = None,
    dest_history: Optional[Sequence[Mapping[str, Any]]] = None,
    origin_incoming_history: Optional[Sequence[Mapping[str, Any]]] = None,
    dest_outgoing_history: Optional[Sequence[Mapping[str, Any]]] = None,
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Score a single transaction using the saved PaySim v2 fraud model."""
    predictor = get_predictor(str(Path(artifact_dir).resolve()))
    return predictor.predict_one(
        transaction=transaction,
        origin_history=origin_history,
        dest_history=dest_history,
        origin_incoming_history=origin_incoming_history,
        dest_outgoing_history=dest_outgoing_history,
        threshold=threshold,
    )


def predict_fraud_safe(
    transaction: Mapping[str, Any],
    origin_history: Optional[Sequence[Mapping[str, Any]]] = None,
    dest_history: Optional[Sequence[Mapping[str, Any]]] = None,
    origin_incoming_history: Optional[Sequence[Mapping[str, Any]]] = None,
    dest_outgoing_history: Optional[Sequence[Mapping[str, Any]]] = None,
    artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Safe wrapper that returns structured error metadata instead of raising on bad inputs."""
    try:
        return predict_fraud(
            transaction=transaction,
            origin_history=origin_history,
            dest_history=dest_history,
            origin_incoming_history=origin_incoming_history,
            dest_outgoing_history=dest_outgoing_history,
            artifact_dir=artifact_dir,
            threshold=threshold,
        )
    except (ValueError, KeyError, TypeError) as exc:
        return {
            "status": "invalid_input",
            "error": str(exc),
            "model_version": None,
            "fraud_probability": None,
            "raw_score": None,
            "risk_decision": "REJECT_INVALID",
            "is_fraud_alert": None,
            "threshold": threshold,
        }
