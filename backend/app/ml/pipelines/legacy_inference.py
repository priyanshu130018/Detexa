"""Inference-only compatibility for the original banking pipeline checkpoint."""
from typing import List, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

NUMERIC_BANKING_FEATURES = [
    "transaction_amount",
    "log_transaction_amount",
    "transaction_amount_sq",
    "account_balance",
    "log_account_balance",
    "amount_to_balance_ratio",
    "credit_score",
    "has_loan",
    "emi_amount",
    "log_emi_amount",
    "emi_to_balance_ratio",
    "amount_to_emi_ratio",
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
]

CATEGORICAL_BANKING_FEATURES = [
    "account_type",
    "transaction_type",
    "transaction_direction",
    "merchant_category",
    "state",
    "loan_type",
    "channel",
    "kyc_status",
    "transaction_status",
]

DEFAULT_FEATURE_VALUES = {
    "transaction_amount": 0.0,
    "account_balance": 50000.0,
    "credit_score": 650.0,
    "has_loan": 0.0,
    "emi_amount": 0.0,
    "transaction_hour": 12.0,
    "account_type": "Savings",
    "transaction_type": "UPI",
    "transaction_direction": "Debit",
    "merchant_category": "Retail",
    "state": "Maharashtra",
    "loan_type": "None",
    "channel": "Mobile_App",
    "kyc_status": "Verified",
    "transaction_status": "Success",
}

class LegacyBankingTransformer(BaseEstimator, TransformerMixin):
    def transform(self, X: Union[pd.DataFrame, np.ndarray, dict, list]) -> np.ndarray:
        X_df = self._ensure_dataframe(X)
        df_feat = self._engineer_features(X_df.copy())

        # Transform numeric
        num_arr = self._scaler.transform(df_feat[NUMERIC_BANKING_FEATURES])

        # Transform categorical
        cat_arr = self._ohe.transform(df_feat[CATEGORICAL_BANKING_FEATURES].astype(str))

        return np.hstack([num_arr, cat_arr])

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return list(self._feature_names_cache)

    def get_feature_names(self) -> List[str]:
        return list(self._feature_names_cache)

    # ── Internal Feature Generators ──────────────────────────────────────────

    def _ensure_dataframe(self, X: Union[pd.DataFrame, np.ndarray, dict, list]) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        elif isinstance(X, dict):
            return pd.DataFrame([X])
        elif isinstance(X, list):
            return pd.DataFrame(X)
        elif isinstance(X, np.ndarray):
            if hasattr(self, "_feature_names_cache") and self._feature_names_cache:
                cols = self._feature_names_cache[:X.shape[1]]
                return pd.DataFrame(X, columns=cols)
            return pd.DataFrame(X)
        else:
            return pd.DataFrame(X)

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        # Standardize amount column name if needed
        if "amount" in df.columns and "transaction_amount" not in df.columns:
            df["transaction_amount"] = df["amount"]

        # Impute defaults for missing fields
        for col, default in DEFAULT_FEATURE_VALUES.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = df[col].fillna(default)

        # 1. Amount & Balance Features
        amt = pd.to_numeric(df["transaction_amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
        bal = pd.to_numeric(df["account_balance"], errors="coerce").fillna(50000.0).clip(lower=0.0)
        credit = pd.to_numeric(df["credit_score"], errors="coerce").fillna(650.0).clip(lower=300.0, upper=900.0)
        has_l = pd.to_numeric(df["has_loan"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=1.0)
        emi = pd.to_numeric(df["emi_amount"], errors="coerce").fillna(0.0).clip(lower=0.0)

        df["transaction_amount"] = amt
        df["log_transaction_amount"] = np.log1p(amt)
        df["transaction_amount_sq"] = amt ** 2
        df["account_balance"] = bal
        df["log_account_balance"] = np.log1p(bal)
        df["amount_to_balance_ratio"] = amt / (bal + 1.0)
        df["credit_score"] = credit
        df["has_loan"] = has_l
        df["emi_amount"] = emi
        df["log_emi_amount"] = np.log1p(emi)
        df["emi_to_balance_ratio"] = emi / (bal + 1.0)
        df["amount_to_emi_ratio"] = amt / (emi + 1.0)

        # 2. Diurnal / Temporal Features
        if "transaction_hour" in df.columns:
            hour = pd.to_numeric(df["transaction_hour"], errors="coerce").fillna(12.0)
        elif "hour_of_day" in df.columns:
            hour = pd.to_numeric(df["hour_of_day"], errors="coerce").fillna(12.0)
        elif "transaction_time" in df.columns:
            hour = pd.to_datetime(df["transaction_time"], format="%H:%M", errors="coerce").dt.hour.fillna(12.0)
        else:
            hour = pd.Series(12.0, index=df.index)

        df["transaction_hour"] = hour
        df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        df["is_night_txn"] = np.where((hour < 6) | (hour >= 22), 1.0, 0.0)

        # 3. Customer Historical Features (Zero-Leakage)
        if "cust_txn_count_prior" not in df.columns:
            # Check if batch data with customer_id is present
            if "customer_id" in df.columns and len(df) > 1 and "transaction_date" in df.columns:
                # Chronological sort
                if "transaction_time" in df.columns:
                    df["_tmp_dt"] = pd.to_datetime(df["transaction_date"] + " " + df["transaction_time"], errors="coerce")
                else:
                    df["_tmp_dt"] = pd.to_datetime(df["transaction_date"], errors="coerce")

                # Expanding prior features
                df["cust_txn_count_prior"] = df.groupby("customer_id").cumcount().astype(float)
                cum_sum = df.groupby("customer_id")["transaction_amount"].cumsum()
                prior_sum = cum_sum - df["transaction_amount"]
                df["cust_avg_amount_prior"] = np.where(
                    df["cust_txn_count_prior"] > 0,
                    prior_sum / np.maximum(df["cust_txn_count_prior"], 1),
                    df["transaction_amount"]
                )
                df["cust_amount_diff_from_avg"] = df["transaction_amount"] - df["cust_avg_amount_prior"]
                df["cust_amount_ratio_to_avg"] = df["transaction_amount"] / (df["cust_avg_amount_prior"] + 1.0)

                prev_dt = df.groupby("customer_id")["_tmp_dt"].shift(1)
                df["cust_time_since_last_txn_hours"] = ((df["_tmp_dt"] - prev_dt).dt.total_seconds() / 3600.0).fillna(168.0)
                df.drop(columns=["_tmp_dt"], inplace=True)

                if "channel" in df.columns:
                    prev_channel = df.groupby("customer_id")["channel"].shift(1)
                    df["cust_channel_change"] = np.where(prev_channel.isna(), 0.0, (df["channel"] != prev_channel).astype(float))
                else:
                    df["cust_channel_change"] = 0.0

                if "transaction_type" in df.columns:
                    prev_type = df.groupby("customer_id")["transaction_type"].shift(1)
                    df["cust_type_change"] = np.where(prev_type.isna(), 0.0, (df["transaction_type"] != prev_type).astype(float))
                else:
                    df["cust_type_change"] = 0.0
            else:
                # Single transaction realtime defaults
                df["cust_txn_count_prior"] = 1.0
                df["cust_avg_amount_prior"] = df["transaction_amount"]
                df["cust_amount_diff_from_avg"] = 0.0
                df["cust_amount_ratio_to_avg"] = 1.0
                df["cust_time_since_last_txn_hours"] = 24.0
                df["cust_channel_change"] = 0.0
                df["cust_type_change"] = 0.0
        else:
            for c in [
                "cust_txn_count_prior", "cust_avg_amount_prior", "cust_amount_diff_from_avg",
                "cust_amount_ratio_to_avg", "cust_time_since_last_txn_hours",
                "cust_channel_change", "cust_type_change"
            ]:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

        # Categorical string formatting
        for col in CATEGORICAL_BANKING_FEATURES:
            df[col] = df[col].astype(str)

        return df
