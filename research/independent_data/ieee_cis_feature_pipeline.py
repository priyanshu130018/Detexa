"""Detexa Phase 6: Leakage-Safe IEEE-CIS Feature Pipeline & Controlled Experiment Sets.

Provides:
- Memory-safe loading and 1:1 left join of `train_transaction.csv` + `train_identity.csv`
- Verification against Phase 5 `split_metadata.json` chronological boundaries
- Chronological split of Validation into `val_early` (model selection / early stopping)
  and `val_late` (calibration / threshold selection) with strict same-second separation
- Entity-proxy unseen-in-train mask for sensitivity evaluation
- Train-only preprocessing (`IeeeCisPreprocessor`) with serializable vocabularies & frequencies
- Controlled feature sets for Experiments A, B, C, D/E1, E2, and E3
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.independent_data.ieee_cis_adapter import (
    MAPPED_DETEXA_FEATURES,
    build_causal_detexa_mapped_features,
    build_entity_proxy,
    validate_ieee_cis_tables,
)
from research.independent_data.ieee_cis_data_inspection import locate_ieee_cis_files

EXCLUDED_RAW_COLUMNS = ("isFraud", "TransactionID", "TransactionDT")
DRIFTING_D_COLUMNS = tuple(f"D{i}" for i in range(1, 16) if i != 9)
ALL_D_COLUMNS = tuple(f"D{i}" for i in range(1, 16))
HIGH_CARD_FREQ_COLUMNS = (
    "card1",
    "card2",
    "addr1",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceInfo",
)


def _read_csv_downcast(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    keep_exact = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}
    for col in df.columns:
        if col not in keep_exact and df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)
    if "isFraud" in df.columns:
        df["isFraud"] = df["isFraud"].astype(np.int8)
    return df


def load_and_join_ieee_cis() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load IEEE-CIS training tables, validate 1:1 left join, and sort chronologically."""
    discovered = locate_ieee_cis_files()
    tx_path = discovered["required_paths"]["train_transaction.csv"]
    id_path = discovered["required_paths"]["train_identity.csv"]

    tx_df = _read_csv_downcast(tx_path)
    id_df = _read_csv_downcast(id_path)

    tx_cols = list(tx_df.columns)
    id_cols = [c for c in id_df.columns if c != "TransactionID"]
    val_summary = validate_ieee_cis_tables(tx_df, id_df)

    # Check if already strictly sorted by (TransactionDT, TransactionID) to avoid giant copy
    dt_arr = tx_df["TransactionDT"].to_numpy()
    id_arr = tx_df["TransactionID"].to_numpy()
    already_sorted = bool(
        np.all(dt_arr[:-1] <= dt_arr[1:])
        and np.all((dt_arr[:-1] < dt_arr[1:]) | (id_arr[:-1] <= id_arr[1:]))
    )

    merged = tx_df.merge(id_df, on="TransactionID", how="left", validate="one_to_one")
    n_tx = len(tx_df)
    del tx_df, id_df

    if not already_sorted:
        order = np.lexsort((merged["TransactionID"].to_numpy(), merged["TransactionDT"].to_numpy()))
        merged = merged.iloc[order].reset_index(drop=True)

    assert len(merged) == n_tx, "Left join altered transaction row count!"
    meta = {
        "tx_columns": tx_cols,
        "id_only_columns": id_cols,
        "validation_summary": val_summary,
        "already_sorted": already_sorted,
    }
    return merged, meta


def split_verified_chronological(
    df: pd.DataFrame,
    split_metadata_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Partition dataset using verified Phase 5 split boundaries and split Val into early/late."""
    if split_metadata_path is None:
        split_metadata_path = ROOT / "artifacts" / "ieee_cis_v1" / "split_metadata.json"

    with open(split_metadata_path, "r", encoding="utf-8") as f:
        sp = json.load(f)

    val_min_dt = float(sp["splits"]["validation"]["dt_min"])
    test_min_dt = float(sp["splits"]["test"]["dt_min"])

    dt = df["TransactionDT"].to_numpy(dtype=np.float64)
    train_idx = np.flatnonzero(dt < val_min_dt)
    val_idx = np.flatnonzero((dt >= val_min_dt) & (dt < test_min_dt))
    test_idx = np.flatnonzero(dt >= test_min_dt)

    assert len(train_idx) == sp["splits"]["train"]["rows"]
    assert len(val_idx) == sp["splits"]["validation"]["rows"]
    assert len(test_idx) == sp["splits"]["test"]["rows"]
    assert float(dt[train_idx].max()) < float(dt[val_idx].min())
    assert float(dt[val_idx].max()) < float(dt[test_idx].min())

    # Split Validation chronologically into val_early (selection/early stop) & val_late (calibration/threshold)
    val_dts = dt[val_idx]
    val_cut_dt = float(val_dts[len(val_dts) // 2])
    val_early_idx = val_idx[val_dts < val_cut_dt]
    val_late_idx = val_idx[val_dts >= val_cut_dt]
    assert len(val_early_idx) > 0 and len(val_late_idx) > 0
    assert float(dt[val_early_idx].max()) < float(dt[val_late_idx].min())

    # Entity-proxy overlap audit (unseen in Train)
    proxies = build_entity_proxy(df)
    train_entities = set(proxies.iloc[train_idx])
    val_entities = set(proxies.iloc[val_idx])
    test_seen_in_train_mask = proxies.iloc[test_idx].isin(train_entities).to_numpy()
    test_seen_in_train_or_val_mask = proxies.iloc[test_idx].isin(train_entities | val_entities).to_numpy()

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "val_early_idx": val_early_idx,
        "val_late_idx": val_late_idx,
        "test_idx": test_idx,
        "train_max_dt": float(dt[train_idx].max()),
        "val_early_max_dt": float(dt[val_early_idx].max()),
        "val_late_min_dt": float(dt[val_late_idx].min()),
        "val_max_dt": float(dt[val_idx].max()),
        "test_min_dt": float(dt[test_idx].min()),
        "test_entity_seen_in_train_mask": test_seen_in_train_mask,
        "test_entity_unseen_in_train_mask": ~test_seen_in_train_mask,
        "test_entity_seen_in_train_or_val_mask": test_seen_in_train_or_val_mask,
        "test_entity_unseen_in_train_or_val_mask": ~test_seen_in_train_or_val_mask,
        "proxies": proxies,
    }


def enrich_with_causal_and_anchor_features(
    df: pd.DataFrame,
    train_max_dt: float,
) -> pd.DataFrame:
    """Compute strictly causal Detexa-mapped features, safe amount/time transforms, and anchor D* features."""
    light_cols = [
        c
        for c in (
            "TransactionID",
            "TransactionDT",
            "TransactionAmt",
            "ProductCD",
            "card1",
            "card2",
            "addr1",
            "addr2",
            "P_emaildomain",
            "R_emaildomain",
            "DeviceType",
            "DeviceInfo",
            "isFraud",
        )
        if c in df.columns
    ]
    causal_all = build_causal_detexa_mapped_features(df[light_cols], train_max_dt=train_max_dt)
    # Keep only the 32 mapped causal features (never fabricate the 26 unavailable features)
    causal_mapped = causal_all[list(MAPPED_DETEXA_FEATURES)].copy()

    # Additional safe authorization-time features
    amt = np.maximum(df["TransactionAmt"].to_numpy(dtype=np.float64), 0.0)
    extra: Dict[str, np.ndarray] = {
        "amt_cents": (amt - np.floor(amt)).astype(np.float32),
    }
    dt_days = df["TransactionDT"].to_numpy(dtype=np.float64) / 86400.0
    for d_col in DRIFTING_D_COLUMNS:
        if d_col in df.columns:
            d_vals = df[d_col].to_numpy(dtype=np.float64)
            # Anchor day relative to TransactionDT: constant for fixed reference events, NaN preserved
            extra[f"{d_col}_anchor"] = np.where(np.isnan(d_vals), np.nan, dt_days - d_vals).astype(np.float32)

    extra_df = pd.DataFrame(extra, index=df.index)
    # Avoid duplicating raw TransactionAmt when combining with raw columns:
    # causal_mapped contains all 32 MAPPED_DETEXA_FEATURES so Experiment C can select them directly.
    return pd.concat([causal_mapped, extra_df], axis=1)


def get_experiment_feature_lists(
    raw_tx_cols: List[str],
    raw_id_cols: List[str],
    available_derived_cols: List[str],
) -> Dict[str, List[str]]:
    """Define clean, documented, leakage-free feature sets for Experiments A through E."""
    derived_set = set(available_derived_cols)
    tx_set = set(raw_tx_cols)
    id_set = set(raw_id_cols)

    # Experiment A: Transaction baseline (safe raw transaction + card + addr/dist + cyclical time + amount)
    exp_a_candidates = [
        "TransactionAmt",
        "log_transaction_amount",
        "amt_cents",
        "transaction_hour",
        "hour_sin",
        "hour_cos",
        "ProductCD",
        "card1",
        "card2",
        "card3",
        "card4",
        "card5",
        "card6",
        "addr1",
        "addr2",
        "dist1",
        "dist2",
        "card1_freq",
        "card2_freq",
        "addr1_freq",
    ]
    exp_a = [c for c in exp_a_candidates if c in tx_set or c in derived_set or c.endswith("_freq")]

    # Experiment B: Transaction + Identity / Email / Device
    id_feature_cols = [c for c in raw_id_cols if c != "TransactionID"]
    exp_b_extra = [
        "P_emaildomain",
        "R_emaildomain",
        "P_emaildomain_freq",
        "R_emaildomain_freq",
        "DeviceInfo_freq",
    ] + id_feature_cols
    exp_b = exp_a + [c for c in exp_b_extra if c not in exp_a and (c in tx_set or c in id_set or c.endswith("_freq"))]

    # Experiment C: Detexa-mapped causal features + ProductCD + DeviceType (strictly mapped footprint)
    exp_c = list(MAPPED_DETEXA_FEATURES) + [c for c in ("ProductCD", "DeviceType") if c in tx_set or c in id_set]

    # Eligible raw IEEE-CIS columns (431 columns: excludes isFraud, TransactionID, raw TransactionDT)
    eligible_raw = [
        c for c in (raw_tx_cols + raw_id_cols)
        if c not in EXCLUDED_RAW_COLUMNS
    ]
    # Non-redundant causal & derived features for D/E (exclude transaction_amount & transaction_amount_sq
    # because TransactionAmt is already in eligible_raw)
    causal_non_redundant = [
        c for c in MAPPED_DETEXA_FEATURES
        if c not in ("transaction_amount", "transaction_amount_sq") and c in derived_set
    ] + (["amt_cents"] if "amt_cents" in derived_set else [])
    freq_cols = [f"{c}_freq" for c in HIGH_CARD_FREQ_COLUMNS if c in tx_set or c in id_set]

    # Experiment D / E1: Full eligible IEEE-CIS + causal features with raw D1..D15
    exp_d = eligible_raw + causal_non_redundant + freq_cols

    # Experiment E2: Anchor-normalized D1..D15 (D9 kept as hour-of-day fraction, other D_i replaced with D_i_anchor)
    exp_e2: List[str] = []
    for c in exp_d:
        if c in DRIFTING_D_COLUMNS and f"{c}_anchor" in derived_set:
            exp_e2.append(f"{c}_anchor")
        else:
            exp_e2.append(c)

    # Experiment E3: Exclude all D1..D15 features
    exp_e3 = [c for c in exp_d if c not in ALL_D_COLUMNS]

    return {
        "exp_A_transaction_baseline": exp_a,
        "exp_B_transaction_plus_identity": exp_b,
        "exp_C_detexa_mapped_causal": exp_c,
        "exp_D_full_eligible_raw_D": exp_d,
        "exp_E1_raw_D": exp_d,
        "exp_E2_anchor_normalized_D": exp_e2,
        "exp_E3_exclude_D": exp_e3,
    }


class IeeeCisPreprocessor:
    """Train-only fitted preprocessor converting mixed raw/causal DataFrames to float32 numpy matrices."""

    def __init__(self, feature_names: List[str]):
        self.requested_features = list(feature_names)
        self.fitted_features: List[str] = []
        self.categorical_maps: Dict[str, Dict[str, int]] = {}
        self.freq_maps: Dict[str, Dict[str, float]] = {}
        self.train_medians: Dict[str, float] = {}
        self.fitted: bool = False

    def fit(self, df: pd.DataFrame, train_idx: np.ndarray) -> "IeeeCisPreprocessor":
        train_df = df.iloc[train_idx]
        n_train = float(len(train_df))

        # Fit frequency maps strictly on Train for requested *_freq columns
        self.freq_maps = {}
        for feat in self.requested_features:
            if feat.endswith("_freq"):
                src = feat[: -len("_freq")]
                if src in train_df.columns:
                    s = train_df[src].dropna().astype(str)
                    vc = s.value_counts(dropna=True)
                    self.freq_maps[src] = {str(k): float(v / n_train) for k, v in vc.items()}

        # Fit categorical vocabularies & drop all-NaN columns strictly on Train
        self.categorical_maps = {}
        self.train_medians = {}
        kept: List[str] = []
        for feat in self.requested_features:
            if feat.endswith("_freq"):
                src = feat[: -len("_freq")]
                if src in self.freq_maps:
                    kept.append(feat)
                continue
            if feat not in train_df.columns:
                continue
            col = train_df[feat]
            if col.isna().all():
                continue
            if pd.api.types.is_object_dtype(col) or pd.api.types.is_string_dtype(col) or pd.api.types.is_categorical_dtype(col):
                uniq = sorted(col.dropna().astype(str).unique().tolist())
                self.categorical_maps[feat] = {val: i for i, val in enumerate(uniq)}
            else:
                med = float(col.median(skipna=True))
                self.train_medians[feat] = med
            kept.append(feat)

        self.fitted_features = kept
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("IeeeCisPreprocessor must be fitted before transform().")
        n = len(df)
        out = np.empty((n, len(self.fitted_features)), dtype=np.float32)

        for j, feat in enumerate(self.fitted_features):
            if feat.endswith("_freq"):
                src = feat[: -len("_freq")]
                fmap = self.freq_maps[src]
                s = df[src]
                arr = np.full(n, np.nan, dtype=np.float32)
                non_null = ~s.isna().to_numpy()
                if np.any(non_null):
                    mapped = s.iloc[non_null].astype(str).map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
                    arr[non_null] = mapped
                out[:, j] = arr
            elif feat in self.categorical_maps:
                cmap = self.categorical_maps[feat]
                s = df[feat]
                arr = np.full(n, np.nan, dtype=np.float32)
                non_null = ~s.isna().to_numpy()
                if np.any(non_null):
                    # Unknown categories unseen in Train map deterministically to -1.0
                    mapped = s.iloc[non_null].astype(str).map(cmap).fillna(-1.0).to_numpy(dtype=np.float32)
                    arr[non_null] = mapped
                out[:, j] = arr
            else:
                out[:, j] = df[feat].to_numpy(dtype=np.float32)
        return out

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "fitted": self.fitted,
            "feature_count": len(self.fitted_features),
            "fitted_features": list(self.fitted_features),
            "categorical_feature_count": len(self.categorical_maps),
            "categorical_vocab_sizes": {k: len(v) for k, v in self.categorical_maps.items()},
            "frequency_encoded_sources": sorted(self.freq_maps.keys()),
            "missing_value_strategy": "Native NaN preserved for tree missing-value routing; unseen categoricals mapped to -1.0.",
        }


class ProbabilityCalibrator:
    """Serializable probability calibrator supporting none, platt, or isotonic."""

    def __init__(self, method: str = "none"):
        if method not in ("none", "platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.platt_coef: float = 1.0
        self.platt_intercept: float = 0.0
        self.iso_model: Optional[IsotonicRegression] = None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray, eps: float = 1e-6) -> "ProbabilityCalibrator":
        p = np.clip(raw_probs.astype(np.float64), eps, 1.0 - eps)
        if self.method == "platt":
            logits = np.log(p / (1.0 - p)).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            lr.fit(logits, y_true)
            self.platt_coef = float(lr.coef_[0, 0])
            self.platt_intercept = float(lr.intercept_[0])
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=eps, y_max=1.0 - eps, out_of_bounds="clip")
            iso.fit(p, y_true)
            self.iso_model = iso
        return self

    def transform(self, raw_probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        p = np.clip(raw_probs.astype(np.float64), eps, 1.0 - eps)
        if self.method == "none":
            return p
        if self.method == "platt":
            logits = np.log(p / (1.0 - p))
            z = np.clip(self.platt_coef * logits + self.platt_intercept, -60.0, 60.0)
            return 1.0 / (1.0 + np.exp(-z))
        assert self.iso_model is not None
        return np.clip(self.iso_model.predict(p), eps, 1.0 - eps)

    def to_config_dict(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {"method": self.method}
        if self.method == "platt":
            cfg["platt_coef"] = self.platt_coef
            cfg["platt_intercept"] = self.platt_intercept
        elif self.method == "isotonic" and self.iso_model is not None:
            cfg["isotonic_x_thresholds_count"] = int(len(self.iso_model.X_thresholds_))
        return cfg
