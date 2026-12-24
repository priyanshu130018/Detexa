"""
app/ml/pipelines/data_preprocessor.py
─────────────────────────────────────────────────────────────────────────────
Single authoritative IEEE-CIS Fraud Detection data loading, chronological
splitting, causal card velocity engineering, and leakage-free preprocessing.

Replaces the legacy synthetic indian_banking_transactions.csv / PaySim /
creditcard paths with Kaggle IEEE-CIS (train_transaction.csv + train_identity.csv
left-joined on TransactionID).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold

from app.features.shared_features import (
    CAUSAL_VELOCITY_COLUMNS,
    COLD_START_AVG_AMOUNT,
    COLD_START_COUNT,
    COLD_START_TIME_SINCE_LAST_HOURS,
    EXCLUDED_COLUMNS,
    HIGH_CARDINALITY_COLUMNS,
    IEEE_CATEGORICAL_COLUMNS,
    RAW_IEEE_ADDR_COLUMNS,
    RAW_IEEE_C_COLUMNS,
    RAW_IEEE_CARD_COLUMNS,
    RAW_IEEE_D_COLUMNS,
    RAW_IEEE_DEVICE_COLUMNS,
    RAW_IEEE_EMAIL_COLUMNS,
    RAW_IEEE_M_COLUMNS,
    RAW_IEEE_V_COLUMNS,
    REQUIRED_IEEE_FEATURE_COLUMNS,
    compute_causal_card_velocity_df,
    normalize_runtime_features_df,
)

# Reference origin for translating IEEE-CIS relative TransactionDT seconds into calendar timestamps
IEEE_CIS_REFERENCE_UTC = datetime(2017, 12, 1, 0, 0, 0, tzinfo=timezone.utc)

# Backward-compatible re-export from single shared module
compute_causal_card_velocity = compute_causal_card_velocity_df


@dataclass
class DatasetSplits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def format_dt_range(dt_min: float, dt_max: float) -> Dict[str, Any]:
    """Summarize IEEE-CIS TransactionDT bounds as seconds, relative days, and calendar UTC strings."""
    start_dt = IEEE_CIS_REFERENCE_UTC + timedelta(seconds=float(dt_min))
    end_dt = IEEE_CIS_REFERENCE_UTC + timedelta(seconds=float(dt_max))
    return {
        "dt_min_seconds": float(dt_min),
        "dt_max_seconds": float(dt_max),
        "relative_day_start": round(float(dt_min) / 86400.0, 4),
        "relative_day_end": round(float(dt_max) / 86400.0, 4),
        "span_days": round((float(dt_max) - float(dt_min)) / 86400.0, 4),
        "reference_utc_start": start_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "reference_utc_end": end_dt.strftime("%Y-%m-%d %H:%M:%S UTC"),
    }


def _read_csv_downcast(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    keep_exact = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}
    for col in df.columns:
        if col not in keep_exact and df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)
    if "isFraud" in df.columns:
        df["isFraud"] = df["isFraud"].astype(np.int8)
    return df


class IeeeCisDatasetLoader:
    """Authoritative loader for IEEE-CIS (train_transaction.csv + train_identity.csv)."""

    REQUIRED_FILES = ("train_transaction.csv", "train_identity.csv")

    @classmethod
    def locate_files(cls, data_dir: Optional[Union[str, Path]] = None) -> Tuple[Path, Path]:
        backend_root = Path(__file__).resolve().parents[3]
        repo_root = backend_root.parent
        candidates: List[Path] = []
        if data_dir is not None:
            candidates.append(Path(data_dir))
        candidates.extend([
            backend_root / "data" / "raw",
            repo_root / "backend" / "data" / "raw",
            repo_root / "data" / "raw",
            Path("backend/data/raw"),
            Path("data/raw"),
        ])
        for base in candidates:
            if base.is_dir():
                tx = base / "train_transaction.csv"
                ident = base / "train_identity.csv"
                if tx.is_file() and ident.is_file():
                    return tx, ident
        raise FileNotFoundError(
            f"IEEE-CIS files {cls.REQUIRED_FILES} not found in candidate dirs: {[str(c) for c in candidates]}"
        )

    @classmethod
    def load_dataset(cls, data_dir: Optional[Union[str, Path]] = None) -> pd.DataFrame:
        tx_path, id_path = cls.locate_files(data_dir)
        tx_df = _read_csv_downcast(tx_path)
        id_df = _read_csv_downcast(id_path)

        if not tx_df["TransactionID"].is_unique:
            raise ValueError("TransactionID must be unique in train_transaction.csv")
        if not id_df["TransactionID"].is_unique:
            raise ValueError("TransactionID must be unique in train_identity.csv")

        keep_id_cols = ["TransactionID"] + [c for c in ("DeviceType", "DeviceInfo") if c in id_df.columns]
        id_sub = id_df[keep_id_cols]

        merged = tx_df.merge(id_sub, on="TransactionID", how="left", validate="one_to_one")
        n_tx = len(tx_df)
        del tx_df, id_df, id_sub

        dt_arr = merged["TransactionDT"].to_numpy()
        id_arr = merged["TransactionID"].to_numpy()
        already_sorted = bool(
            np.all(dt_arr[:-1] <= dt_arr[1:])
            and np.all((dt_arr[:-1] < dt_arr[1:]) | (id_arr[:-1] <= id_arr[1:]))
        )
        if not already_sorted:
            order = np.lexsort((id_arr, dt_arr))
            merged = merged.iloc[order].reset_index(drop=True)

        assert len(merged) == n_tx, "Left join altered transaction row count"
        return merged


def split_by_transaction_dt(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    split_metadata_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Time-based chronological split by TransactionDT (70% Train / 15% Val / 15% Test),
    plus 50/50 chronological Val split into val_early (early stopping) and val_late (threshold tuning).
    Enforces strict non-overlapping TransactionDT boundaries (no same-second leakage).
    """
    dt = df["TransactionDT"].to_numpy(dtype=np.float64)
    n = len(df)
    if split_metadata_path is None:
        repo_root = Path(__file__).resolve().parents[4]
        candidate = repo_root / "artifacts" / "ieee_cis_v1" / "split_metadata.json"
        if candidate.is_file():
            split_metadata_path = candidate

    if split_metadata_path is not None and split_metadata_path.is_file():
        with open(split_metadata_path, "r", encoding="utf-8") as f:
            sp = json.load(f)
        val_min_dt = float(sp["splits"]["validation"]["dt_min"])
        test_min_dt = float(sp["splits"]["test"]["dt_min"])
        train_idx = np.flatnonzero(dt < val_min_dt)
        val_idx = np.flatnonzero((dt >= val_min_dt) & (dt < test_min_dt))
        test_idx = np.flatnonzero(dt >= test_min_dt)
        if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
            raise ValueError("Verified split_metadata.json boundaries produced empty split.")
    else:
        raw_cut1 = dt[int(n * train_frac)]
        raw_cut2 = dt[int(n * (train_frac + val_frac))]
        train_idx = np.flatnonzero(dt < raw_cut1)
        val_idx = np.flatnonzero((dt >= raw_cut1) & (dt < raw_cut2))
        test_idx = np.flatnonzero(dt >= raw_cut2)

    assert float(dt[train_idx].max()) < float(dt[val_idx].min()), "Same-second overlap between train and val!"
    assert float(dt[val_idx].max()) < float(dt[test_idx].min()), "Same-second overlap between val and test!"

    val_dts = dt[val_idx]
    val_cut_dt = float(val_dts[len(val_dts) // 2])
    val_early_idx = val_idx[val_dts < val_cut_dt]
    val_late_idx = val_idx[val_dts >= val_cut_dt]
    assert len(val_early_idx) > 0 and len(val_late_idx) > 0
    assert float(dt[val_early_idx].max()) < float(dt[val_late_idx].min())

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "val_early_idx": val_early_idx,
        "val_late_idx": val_late_idx,
        "test_idx": test_idx,
    }


class IeeeCisDataPreprocessor(BaseEstimator, TransformerMixin):
    """
    Leakage-free IEEE-CIS feature preprocessor fitted strictly on Train:
    - Retains TransactionAmt, ProductCD, card1-6, addr1-2, P/R_emaildomain,
      C1-C14, D1-D15, M1-M9, V1-V339, DeviceType, DeviceInfo, plus causal velocity.
    - Fits train-only frequency encodings (*_freq) and K-fold OOF smoothed target encodings (*_te).
    - Fits train-only ordinal vocabularies for categorical columns (unknown -> -1.0, NaN preserved).
    - Handles single-row / sparse runtime dicts gracefully without crashing.
    """

    # Older checkpoints used this class via the BankingDataPreprocessor alias.
    def __setstate__(self, state):
        if "_feature_names_cache" in state and "_ohe" in state:
            from .legacy_inference import LegacyBankingTransformer
            self.__class__ = LegacyBankingTransformer
            self.__dict__.update(state)
        else:
            super().__setstate__(state)


    def __init__(
        self,
        high_card_cols: Tuple[str, ...] = HIGH_CARDINALITY_COLUMNS,
        target_smoothing: float = 20.0,
        n_oof_folds: int = 5,
        random_state: int = 42,
    ):
        self.high_card_cols = tuple(high_card_cols)
        self.target_smoothing = float(target_smoothing)
        self.n_oof_folds = int(n_oof_folds)
        self.random_state = int(random_state)

        self.feature_names_: List[str] = []
        self.categorical_maps_: Dict[str, Dict[str, int]] = {}
        self.freq_maps_: Dict[str, Dict[str, float]] = {}
        self.target_maps_: Dict[str, Dict[str, float]] = {}
        self.global_prior_: float = 0.035
        self._train_oof_te_: Optional[Dict[str, np.ndarray]] = None
        self._train_row_count_: int = 0
        self._is_fitted: bool = False

    def fit(self, X: Union[pd.DataFrame, dict, list], y: Optional[Union[pd.Series, np.ndarray]] = None):
        X_df = self._ensure_dataframe(X)
        n_train = len(X_df)
        self._train_row_count_ = n_train

        y_arr: Optional[np.ndarray] = None
        if y is not None:
            y_arr = np.asarray(y, dtype=np.float64)
            self.global_prior_ = float(np.mean(y_arr)) if len(y_arr) > 0 else 0.035

        # 1. Fit frequency & target-safe OOF smoothed target encodings strictly on Train
        self.freq_maps_ = {}
        self.target_maps_ = {}
        self._train_oof_te_ = {}

        for col in self.high_card_cols:
            if col not in X_df.columns or X_df[col].isna().all():
                continue
            s = X_df[col]
            non_null_mask = ~s.isna().to_numpy()
            s_str = s.astype("string")

            # Frequency encoding
            vc = s_str.iloc[non_null_mask].value_counts()
            self.freq_maps_[col] = {str(k): float(v / max(n_train, 1)) for k, v in vc.items()}

            # Smoothed target encoding (full train map for val/test + K-fold OOF for train)
            if y_arr is not None and len(y_arr) == n_train:
                m = self.target_smoothing
                prior = self.global_prior_

                tmp = pd.DataFrame({"k": s_str.iloc[non_null_mask].to_numpy(), "y": y_arr[non_null_mask]})
                agg = tmp.groupby("k", sort=False)["y"].agg(["sum", "count"])
                te_full = (agg["sum"] + m * prior) / (agg["count"] + m)
                self.target_maps_[col] = {str(k): float(v) for k, v in te_full.items()}

                oof = np.full(n_train, np.nan, dtype=np.float32)
                if n_train >= self.n_oof_folds and len(np.unique(y_arr)) == 2:
                    skf = StratifiedKFold(n_splits=self.n_oof_folds, shuffle=True, random_state=self.random_state)
                    for tr_f, va_f in skf.split(np.zeros(n_train), y_arr.astype(int)):
                        tr_nn = tr_f[~s.iloc[tr_f].isna().to_numpy()]
                        va_nn = va_f[~s.iloc[va_f].isna().to_numpy()]
                        if len(va_nn) == 0:
                            continue
                        if len(tr_nn) == 0:
                            oof[va_nn] = prior
                            continue
                        f_prior = float(np.mean(y_arr[tr_f]))
                        f_tmp = pd.DataFrame({"k": s_str.iloc[tr_nn].to_numpy(), "y": y_arr[tr_nn]})
                        f_agg = f_tmp.groupby("k", sort=False)["y"].agg(["sum", "count"])
                        f_map = ((f_agg["sum"] + m * f_prior) / (f_agg["count"] + m)).to_dict()
                        oof[va_nn] = (
                            s_str.iloc[va_nn].map(f_map).fillna(f_prior).to_numpy(dtype=np.float32)
                        )
                else:
                    oof[non_null_mask] = prior
                self._train_oof_te_[col] = oof

        # 2. Fit ordinal categorical vocabularies strictly on Train
        self.categorical_maps_ = {}
        for col in IEEE_CATEGORICAL_COLUMNS:
            if col in X_df.columns and not X_df[col].isna().all():
                uniq = sorted(X_df[col].dropna().astype(str).unique().tolist())
                self.categorical_maps_[col] = {val: idx for idx, val in enumerate(uniq)}

        # 3. Build ordered feature list (strictly excluding target/ID/raw TransactionDT)
        ordered: List[str] = []
        for col in REQUIRED_IEEE_FEATURE_COLUMNS:
            if col in EXCLUDED_COLUMNS:
                continue
            if col in X_df.columns and not X_df[col].isna().all():
                ordered.append(col)

        for col in CAUSAL_VELOCITY_COLUMNS:
            if col in X_df.columns and not X_df[col].isna().all():
                ordered.append(col)

        for col in self.high_card_cols:
            if col in self.freq_maps_:
                ordered.append(f"{col}_freq")
            if col in self.target_maps_:
                ordered.append(f"{col}_te")

        self.feature_names_ = ordered
        self._is_fitted = True
        return self

    def fit_transform(self, X: Union[pd.DataFrame, dict, list], y: Optional[Union[pd.Series, np.ndarray]] = None) -> np.ndarray:
        self.fit(X, y)
        X_df = self._ensure_dataframe(X)
        return self._transform_internal(X_df, use_train_oof=True)

    def transform(self, X: Union[pd.DataFrame, np.ndarray, dict, list]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("IeeeCisDataPreprocessor must be fitted before transform().")
        X_df = self._ensure_dataframe(X)
        return self._transform_internal(X_df, use_train_oof=False)

    def transform_realtime(self, row: Dict[str, Any]) -> np.ndarray:
        """Encode a merged UnifiedFeatureVector without a pandas round trip."""
        if not self._is_fitted:
            raise RuntimeError("IeeeCisDataPreprocessor must be fitted before transform().")
        required = ("TransactionAmt", "log_transaction_amount", "cust_txn_count_prior",
                    "cust_time_since_last_txn_hours")
        if not all(key in row for key in required):
            return self.transform(pd.DataFrame([row]))

        # Only the two categorical aliases may still be absent after the builder.
        values = row.copy()
        if "transaction_type" in values:
            values.setdefault("ProductCD", str(values["transaction_type"]))
        if "channel" in values:
            values.setdefault("DeviceType", str(values["channel"]))
        return self._encode_row(values)

    @staticmethod
    @lru_cache(maxsize=16)
    def _encoding_plan(names, categories):
        """Cache only column positions, never training maps or payment values."""
        numeric, encoded = {}, []
        for j, name in enumerate(names):
            if name.endswith("_freq"):
                encoded.append((j, name[:-5], "freq"))
            elif name.endswith("_te"):
                encoded.append((j, name[:-3], "target"))
            elif name in categories:
                encoded.append((j, name, "category"))
            else:
                numeric[name] = j
        return numeric, encoded

    def _encode_row(self, row_vals: Dict[str, Any]) -> np.ndarray:
        out = np.full((1, len(self.feature_names_)), np.nan, dtype=np.float32)
        numeric, encoded = self._encoding_plan(tuple(self.feature_names_), tuple(self.categorical_maps_))
        for name, val in row_vals.items():
            j = numeric.get(name)
            if j is not None and val is not None:
                try:
                    fval = float(val)
                    if math.isfinite(fval):
                        out[0, j] = np.float32(fval)
                except (TypeError, ValueError):
                    pass
        for j, src, kind in encoded:
            val = row_vals.get(src)
            if val is None or pd.isna(val):
                continue
            if kind == "freq":
                if src in self.freq_maps_:
                    out[0, j] = self.freq_maps_[src].get(str(val), 0.0)
            elif kind == "target":
                if src in self.target_maps_:
                    out[0, j] = self.target_maps_[src].get(str(val), self.global_prior_)
            else:
                out[0, j] = self.categorical_maps_[src].get(str(val), -1.0)
        return out

    def _transform_internal(self, df: pd.DataFrame, use_train_oof: bool) -> np.ndarray:
        df_norm = self._normalize_runtime_aliases(df)
        n = len(df_norm)
        if n == 1:
            return self._encode_row(df_norm.to_dict(orient="records")[0])

        out = np.full((n, len(self.feature_names_)), np.nan, dtype=np.float32)
        col_set = set(df_norm.columns)
        for j, feat in enumerate(self.feature_names_):
            if feat.endswith("_freq"):
                src = feat[: -len("_freq")]
                if src in col_set and src in self.freq_maps_:
                    fmap = self.freq_maps_[src]
                    s = df_norm[src]
                    non_null = ~s.isna().to_numpy()
                    if np.any(non_null):
                        vals = s.iloc[non_null].astype(str).map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
                        out[non_null, j] = vals
            elif feat.endswith("_te"):
                src = feat[: -len("_te")]
                if use_train_oof and self._train_oof_te_ is not None and src in self._train_oof_te_ and n == self._train_row_count_:
                    out[:, j] = self._train_oof_te_[src]
                elif src in col_set and src in self.target_maps_:
                    tmap = self.target_maps_[src]
                    s = df_norm[src]
                    non_null = ~s.isna().to_numpy()
                    if np.any(non_null):
                        vals = (
                            s.iloc[non_null]
                            .astype(str)
                            .map(tmap)
                            .fillna(self.global_prior_)
                            .to_numpy(dtype=np.float32)
                        )
                        out[non_null, j] = vals
            elif feat in self.categorical_maps_:
                if feat in col_set:
                    cmap = self.categorical_maps_[feat]
                    s = df_norm[feat]
                    non_null = ~s.isna().to_numpy()
                    if np.any(non_null):
                        vals = s.iloc[non_null].astype(str).map(cmap).fillna(-1.0).to_numpy(dtype=np.float32)
                        out[non_null, j] = vals
            elif feat in col_set:
                col_s = df_norm[feat]
                if np.issubdtype(col_s.dtype, np.number):
                    out[:, j] = col_s.to_numpy(dtype=np.float32)
                else:
                    out[:, j] = pd.to_numeric(col_s, errors="coerce").to_numpy(dtype=np.float32)

        return out

    def release_oof_cache(self) -> None:
        """Drop train OOF vectors after fit_transform to keep serialized .pkl compact."""
        self._train_oof_te_ = None

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return list(self.feature_names_)

    def get_feature_names(self) -> List[str]:
        return list(self.feature_names_)

    def _ensure_dataframe(self, X: Union[pd.DataFrame, np.ndarray, dict, list]) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        if isinstance(X, dict):
            return pd.DataFrame([X])
        if isinstance(X, list):
            return pd.DataFrame(X)
        if isinstance(X, np.ndarray):
            cols = self.feature_names_[: X.shape[1]] if self.feature_names_ else None
            return pd.DataFrame(X, columns=cols)
        return pd.DataFrame(X)

    @staticmethod
    def _normalize_runtime_aliases(df: pd.DataFrame) -> pd.DataFrame:
        """Map runtime API / Redis feature aliases onto IEEE-CIS feature names via shared module."""
        return normalize_runtime_features_df(df)


# Primary backend alias (keeps backward-compatible import name without old banking CSV logic)
BankingDataPreprocessor = IeeeCisDataPreprocessor
DatasetLoader = IeeeCisDatasetLoader
