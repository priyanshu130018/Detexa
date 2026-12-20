from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.features.builder import UnifiedFraudFeatureBuilder

from app.ml.pipelines.data_preprocessor import (
    BankingDataPreprocessor,
    CAUSAL_VELOCITY_COLUMNS,
    EXCLUDED_COLUMNS,
    HIGH_CARDINALITY_COLUMNS,
    IEEE_CATEGORICAL_COLUMNS,
    IeeeCisDataPreprocessor,
    REQUIRED_IEEE_FEATURE_COLUMNS,
    compute_causal_card_velocity,
    split_by_transaction_dt,
)
from app.ml.pipelines.feature_engineering import (
    BankingFeatureEngineer,
    BehaviorFeatureEngineer,
    IeeeCisFeatureEngineer,
)


def test_offline_and_realtime_features_agree_at_window_boundaries():
    # Unsorted inputs, simultaneous requests, an unrelated card and expired history.
    frame = pd.DataFrame({
        "TransactionDT": [86401, 0, 0, 30, 60, 300, 900, 3600, 86400],
        "TransactionAmt": [21, 12, 15, 999, 20, 60, 100, 70, 80],
        "card1": [1, 1, 1, 2, 1, 1, 1, 1, 1],
    })
    offline = compute_causal_card_velocity(frame)
    for i, row in frame.iterrows():
        age = row.TransactionDT - frame.TransactionDT
        prior = (age > 0) & frame.card1.eq(row.card1)
        history = {}
        if prior.any():
            history.update(prior_txn_count=int(prior.sum()),
                           prior_avg_amount=frame.TransactionAmt[prior].mean(),
                           seconds_since_last_txn=age[prior].min())
        for label, seconds in [('1m', 60), ('5m', 300), ('15m', 900), ('1h', 3600), ('24h', 86400)]:
            amounts = frame.TransactionAmt[prior & (age <= seconds)]
            history['velocity_' + label] = len(amounts)
            if label in ('1h', '24h') and len(amounts):
                history['rolling_amount_' + label] = amounts.sum()
                history['avg_amount_' + label] = amounts.mean()
                history['max_amount_' + label] = amounts.max()
        online = UnifiedFraudFeatureBuilder.build_realtime_vector(row.to_dict(), redis_features=history)
        for name, expected in offline.loc[i].items():
            assert online.values[name] == pytest.approx(expected, abs=1e-5), (i, name)


def _sample_ieee_df() -> pd.DataFrame:
    rows = []
    for i in range(15):
        rows.append({
            "TransactionID": 2987000 + i,
            "TransactionDT": 86400 + i * 600,
            "isFraud": 1 if i % 3 == 0 else 0,
            "TransactionAmt": 50.0 + i * 25.0,
            "ProductCD": "W" if i % 2 == 0 else "C",
            "card1": 1000 + (i % 3),
            "card2": 300.0 + (i % 2),
            "card3": 150.0,
            "card4": "visa",
            "card5": 226.0,
            "card6": "debit" if i % 2 == 0 else "credit",
            "addr1": 315.0 + (i % 4),
            "addr2": 87.0,
            "P_emaildomain": "gmail.com" if i % 2 == 0 else "yahoo.com",
            "R_emaildomain": "gmail.com" if i % 3 == 0 else None,
            "C1": float(1 + (i % 4)),
            "D1": float(i),
            "M1": "T" if i % 2 == 0 else "F",
            "V1": float(i % 2),
            "V339": 0.0,
            "DeviceType": "mobile" if i % 2 == 0 else "desktop",
            "DeviceInfo": "iOS Device" if i % 2 == 0 else "Windows",
        })
    return pd.DataFrame(rows)


@pytest.mark.unit
class TestFeatureEngineeringUnit:
    def test_ieee_cis_feature_engineer_transform(self):
        eng = IeeeCisFeatureEngineer()
        assert BankingFeatureEngineer is IeeeCisFeatureEngineer
        df = _sample_ieee_df()
        vel = compute_causal_card_velocity(df)
        df = pd.concat([df, vel], axis=1)
        y = df["isFraud"].to_numpy()

        X = eng.fit_transform(df, y)
        assert isinstance(X, np.ndarray)
        assert X.shape[0] == len(df)
        assert X.shape[1] == len(eng.get_feature_names_out())

    def test_behavior_feature_engineer_transform(self):
        eng = BehaviorFeatureEngineer()
        df = pd.DataFrame([{
            "login_hour": 3,
            "typing_speed": 2.5,
            "mouse_velocity": 450.0,
            "failed_logins": 4,
            "is_vpn": 1,
            "is_tor": 1,
            "device_change": 1,
        }])
        eng.fit(df)
        transformed = eng.transform(df)
        assert isinstance(transformed, np.ndarray)
        assert transformed.shape[0] == 1

    def test_target_and_id_leakage_excluded_from_feature_names(self):
        """
        isFraud, TransactionID, TransactionDT, and legacy leakage columns must never appear
        in transformed IEEE-CIS model feature names.
        """
        prep = IeeeCisDataPreprocessor(n_oof_folds=2)
        assert BankingDataPreprocessor is IeeeCisDataPreprocessor

        df = _sample_ieee_df()
        df["label"] = df["isFraud"]
        df["transaction_status"] = np.where(df["isFraud"] == 1, "Failed", "Completed")
        y = df["isFraud"].to_numpy()

        prep.fit(df, y)
        feature_names = prep.get_feature_names_out()

        for forbidden in ("isFraud", "is_fraud", "label", "TransactionID", "TransactionDT", "transaction_status"):
            assert forbidden not in feature_names, f"{forbidden} must be excluded from features"
        assert "isFraud" in EXCLUDED_COLUMNS
        assert "TransactionID" in EXCLUDED_COLUMNS
        assert "TransactionDT" in EXCLUDED_COLUMNS

    def test_required_ieee_columns_freq_and_oof_te_created(self):
        df = _sample_ieee_df()
        vel = compute_causal_card_velocity(df)
        df = pd.concat([df, vel], axis=1)
        y = df["isFraud"].to_numpy()

        prep = IeeeCisDataPreprocessor(n_oof_folds=2)
        X_train = prep.fit_transform(df, y)
        names = prep.get_feature_names_out()

        assert X_train.shape == (len(df), len(names))
        assert "TransactionAmt" in REQUIRED_IEEE_FEATURE_COLUMNS
        assert "ProductCD" in IEEE_CATEGORICAL_COLUMNS
        for col in ("TransactionAmt", "ProductCD", "card1", "C1", "D1", "M1", "V1", "DeviceType", "DeviceInfo"):
            assert col in names
        for col in HIGH_CARDINALITY_COLUMNS:
            assert f"{col}_freq" in names
            assert f"{col}_te" in names
        for col in CAUSAL_VELOCITY_COLUMNS:
            assert col in names

        # Inference transform works without y using fitted target encoding maps
        X_infer = prep.transform(df.drop(columns=["isFraud"]))
        assert X_infer.shape == X_train.shape

    def test_causal_velocity_has_no_same_second_or_future_leakage(self):
        df = pd.DataFrame([
            {"TransactionID": 1, "TransactionDT": 1000, "TransactionAmt": 100.0, "card1": 555, "card2": 10.0},
            # Exact same timestamp (1000) and card: must NOT see TransactionID=1 in prior window
            {"TransactionID": 2, "TransactionDT": 1000, "TransactionAmt": 200.0, "card1": 555, "card2": 10.0},
            # 30 minutes later (1000 + 1800): sees both earlier rows
            {"TransactionID": 3, "TransactionDT": 2800, "TransactionAmt": 300.0, "card1": 555, "card2": 10.0},
            # 25 hours later (2800 + 90000): outside 24h window of first two, outside 1h window
            {"TransactionID": 4, "TransactionDT": 92800, "TransactionAmt": 50.0, "card1": 555, "card2": 10.0},
        ])
        vel = compute_causal_card_velocity(df)

        assert vel.loc[0, "velocity_1h"] == 0.0
        assert vel.loc[0, "cust_txn_count_prior"] == 0.0
        assert vel.loc[0, "cust_avg_amount_prior"] == 0.0
        assert vel.loc[0, "cust_time_since_last_txn_hours"] == 168.0
        assert vel.loc[1, "velocity_1h"] == 0.0
        assert vel.loc[1, "cust_txn_count_prior"] == 0.0
        assert vel.loc[1, "cust_avg_amount_prior"] == 0.0
        assert vel.loc[1, "cust_time_since_last_txn_hours"] == 168.0

        assert vel.loc[2, "cust_txn_count_prior"] == 2.0
        assert vel.loc[2, "velocity_1h"] == 2.0
        assert vel.loc[2, "rolling_amount_1h"] == 300.0
        assert vel.loc[2, "velocity_1m"] == 0.0

        assert vel.loc[3, "cust_txn_count_prior"] == 3.0
        assert vel.loc[3, "velocity_24h"] == 0.0
        assert vel.loc[3, "velocity_1h"] == 0.0

    def test_chronological_split_non_overlapping_boundaries(self):
        df = pd.DataFrame({
            "TransactionID": np.arange(1, 101),
            "TransactionDT": np.arange(1000, 1100, dtype=np.float64),
            "isFraud": [1 if i % 10 == 0 else 0 for i in range(100)],
        })
        splits = split_by_transaction_dt(
            df,
            train_frac=0.70,
            val_frac=0.15,
            split_metadata_path=Path("nonexistent_split_metadata.json"),
        )
        dt = df["TransactionDT"].to_numpy()
        assert dt[splits["train_idx"]].max() < dt[splits["val_early_idx"]].min()
        assert dt[splits["val_early_idx"]].max() < dt[splits["val_late_idx"]].min()
        assert dt[splits["val_late_idx"]].max() < dt[splits["test_idx"]].min()

    def test_unseen_categorical_levels_and_sparse_runtime_dict_handled_without_errors(self):
        df_train = _sample_ieee_df()
        prep = IeeeCisDataPreprocessor(n_oof_folds=2)
        prep.fit(df_train, df_train["isFraud"].to_numpy())

        df_infer = pd.DataFrame([{
            "transaction_amount": 9500.0,
            "ProductCD": "NEW_PRODUCT",
            "card1": 999999,
            "DeviceType": "quantum_console",
            "DeviceInfo": "BrandNewOS 99.0",
            "P_emaildomain": "unseen-domain.example",
        }])
        X_infer = prep.transform(df_infer)
        assert isinstance(X_infer, np.ndarray)
        assert X_infer.shape == (1, len(prep.get_feature_names_out()))
        assert np.isfinite(X_infer[0, prep.get_feature_names_out().index("TransactionAmt")])
        assert X_infer[0, prep.get_feature_names_out().index("TransactionAmt")] == pytest.approx(9500.0)
