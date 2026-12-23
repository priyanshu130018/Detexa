import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from app.features.builder import UnifiedFraudFeatureBuilder
from app.features.shared_features import (
    COLD_START_AVG_AMOUNT,
    COLD_START_COUNT,
    COLD_START_SECONDS_SINCE_LAST,
    COLD_START_TIME_SINCE_LAST_HOURS,
    build_streaming_payload_from_event,
    compute_causal_card_velocity_df,
)
from app.ml.inference.service import FraudInferenceService, get_inference_service
from app.ml.models.banking_fraud_model import BankingFraudModel
from app.ml.pipelines.data_preprocessor import IeeeCisDatasetLoader
from stream_worker.models.state_schemas import StreamEnrichedEvent
from stream_worker.operators.feature_enrichment_operator import FeatureEnrichmentOperator
from stream_worker.operators.fraud_scoring_operator import FraudScoringOperator


REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_100_ieee_cis_test_rows() -> pd.DataFrame:
    try:
        tx_path, id_path = IeeeCisDatasetLoader.locate_files()
    except FileNotFoundError:
        pytest.skip("IEEE-CIS raw dataset files not present in backend/data/raw")

    split_meta = json.loads((REPO_ROOT / "backend/app/ml/saved/evaluation_results.json").read_text(encoding="utf-8"))
    test_min_dt = float(split_meta["date_ranges"]["test"]["dt_min_seconds"])

    # Fast tail slice (590,540 rows total -> last ~2,500 rows are all well inside held-out Test split)
    with open(tx_path, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f) - 1
    skip = max(total_lines - 2500, 0)
    skiprows = range(1, skip + 1) if skip > 0 else None

    df_tx = pd.read_csv(tx_path, skiprows=skiprows, low_memory=False)
    if id_path.exists():
        df_id = pd.read_csv(id_path, low_memory=False)
        keep_id_cols = ["TransactionID"] + [c for c in ("DeviceType", "DeviceInfo") if c in df_id.columns]
        df = df_tx.merge(df_id[keep_id_cols], on="TransactionID", how="left")
    else:
        df = df_tx

    keep_exact = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}
    for col in df.columns:
        if col not in keep_exact and df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)

    df = df[df["TransactionDT"] >= test_min_dt].sort_values(
        by=["TransactionDT", "TransactionID"], kind="mergesort"
    ).reset_index(drop=True)
    return df.iloc[:100].copy().reset_index(drop=True)


@pytest.mark.unit
def test_cold_start_unified_defaults_across_training_builder_and_scoring_operator():
    # 1. Offline training causal velocity on first transaction
    df_first = pd.DataFrame([{
        "TransactionID": 900001,
        "TransactionDT": 100000.0,
        "TransactionAmt": 250.0,
        "card1": 4444,
        "card2": 321.0,
    }])
    vel = compute_causal_card_velocity_df(df_first)
    assert vel.loc[0, "cust_txn_count_prior"] == COLD_START_COUNT == 0.0
    assert vel.loc[0, "cust_avg_amount_prior"] == COLD_START_AVG_AMOUNT == 0.0
    assert vel.loc[0, "cust_time_since_last_txn_hours"] == COLD_START_TIME_SINCE_LAST_HOURS == 168.0
    assert vel.loc[0, "velocity_1h"] == 0.0

    # 2. Online UnifiedFraudFeatureBuilder with no prior history
    uv = UnifiedFraudFeatureBuilder.build_realtime_vector({"TransactionAmt": 250.0, "card1": 4444, "card2": 321.0})
    assert uv.values["cust_txn_count_prior"] == 0.0
    assert uv.values["cust_avg_amount_prior"] == 0.0
    assert uv.values["cust_time_since_last_txn_hours"] == 168.0
    assert uv.values["velocity_1m"] == 0.0
    assert uv.values["velocity_1h"] == 0.0
    assert uv.values["velocity_24h"] == 0.0

    # 3. Streaming FeatureEnrichmentOperator (1st txn) -> StreamEnrichedEvent -> build_streaming_payload_from_event
    enrichment = FeatureEnrichmentOperator(use_redis=False)
    enriched = enrichment.process_event({
        "TransactionID": 900001,
        "TransactionDT": 100000.0,
        "TransactionAmt": 250.0,
        "card1": 4444,
        "card2": 321.0,
    })
    assert enriched.window_metrics.seconds_since_last_txn == COLD_START_SECONDS_SINCE_LAST == 604800.0

    payload_from_enriched = build_streaming_payload_from_event(enriched)
    assert payload_from_enriched["seconds_since_last_txn"] == COLD_START_SECONDS_SINCE_LAST
    uv_stream = UnifiedFraudFeatureBuilder.build_realtime_vector(
        payload_from_enriched,
        redis_features=enriched.window_metrics.to_dict(),
    )
    assert uv_stream.values["cust_txn_count_prior"] == 0.0
    assert uv_stream.values["cust_avg_amount_prior"] == 0.0
    assert uv_stream.values["cust_time_since_last_txn_hours"] == 168.0

    # 4. Sparse StreamEnrichedEvent with no window_metrics must never pass seconds_since_last_txn=0.0
    sparse_evt = StreamEnrichedEvent(
        event_id="evt-cold-1",
        idempotency_key="idemp-cold-1",
        transaction_ref="TXN-COLD-1",
        amount=250.0,
        window_metrics=None,
    )
    sparse_payload = build_streaming_payload_from_event(sparse_evt)
    assert sparse_payload["seconds_since_last_txn"] == COLD_START_SECONDS_SINCE_LAST


@pytest.mark.unit
def test_saved_model_feature_list_validated_and_raises_on_mismatch(tmp_path):
    svc = get_inference_service()
    assert svc._is_loaded
    assert svc._expected_feature_names
    assert svc._feature_names == svc._expected_feature_names
    assert list(svc._pipeline.expected_feature_names_) == svc._expected_feature_names

    # 1. Swapping feature order at inference raises ValueError
    orig_expected = list(svc._expected_feature_names)
    try:
        swapped = list(orig_expected)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        svc._expected_feature_names = swapped
        with pytest.raises(ValueError, match="Feature schema"):
            svc.predict({"transaction_amount": 500.0, "card1": 1000})

        # 2. Missing feature count raises ValueError
        svc._expected_feature_names = orig_expected[:-1]
        with pytest.raises(ValueError, match="Feature schema"):
            svc.predict({"transaction_amount": 500.0, "card1": 1000})
    finally:
        svc._expected_feature_names = orig_expected

    # 3. Corrupted feature_metadata.json detected on model load
    model_dir = tmp_path / "mismatched_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    saved_dir = REPO_ROOT / "backend" / "app" / "ml" / "saved"
    pipe_copy = joblib.load(saved_dir / "banking_fraud_pipeline.pkl")
    del pipe_copy.expected_feature_names_
    joblib.dump(pipe_copy, model_dir / "banking_fraud_pipeline.pkl")
    (model_dir / "feature_metadata.json").write_text(
        json.dumps({"expected_feature_names": ["wrong_col_order_only"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Feature schema"):
        FraudInferenceService(model_dir=str(model_dir))


@pytest.mark.unit
def test_100_ieee_cis_test_rows_offline_vs_streaming_parity():
    df_100 = _load_100_ieee_cis_test_rows()
    assert len(df_100) == 100

    svc = get_inference_service()
    assert svc._is_loaded and svc._preprocessor is not None and svc._booster is not None

    # 1. Offline training feature computation & scoring
    vel_offline = compute_causal_card_velocity_df(df_100)
    df_offline = pd.concat([df_100, vel_offline], axis=1)
    X_offline = svc._preprocessor.transform(df_offline).astype(np.float32)
    probs_offline = np.asarray(svc._booster.inplace_predict(X_offline), dtype=np.float64)

    # 2. End-to-end streaming feature computation & scoring (target stripped)
    enrichment_op = FeatureEnrichmentOperator(use_redis=False)
    scoring_op = FraudScoringOperator(inference_service=svc)

    X_stream_rows = []
    probs_stream = []
    for raw_row in df_100.drop(columns=["isFraud"], errors="ignore").to_dict(orient="records"):
        enriched = enrichment_op.process_event(raw_row)
        payload = build_streaming_payload_from_event(enriched)
        val_res = svc.validate_features(payload)
        uv = UnifiedFraudFeatureBuilder.build_realtime_vector(
            payload=val_res.sanitized_features,
            redis_features=enriched.window_metrics.to_dict(),
            timestamp=val_res.sanitized_features.get("timestamp"),
        )
        df_stream_row = uv.to_dataframe(include_context=True)
        X_stream_row = svc._preprocessor.transform(df_stream_row).astype(np.float32)
        X_stream_rows.append(X_stream_row[0])

        score_stream, _ = scoring_op.score(enriched)
        probs_stream.append(score_stream)

    X_stream = np.vstack(X_stream_rows)
    probs_stream_arr = np.asarray(probs_stream, dtype=np.float64)

    assert X_offline.shape == X_stream.shape
    np.testing.assert_allclose(
        X_offline,
        X_stream,
        rtol=1e-4,
        atol=1e-4,
        equal_nan=True,
        err_msg="100-row IEEE-CIS offline vs streaming feature matrices diverge!",
    )
    np.testing.assert_allclose(
        probs_offline,
        probs_stream_arr,
        rtol=1e-4,
        atol=1e-4,
        err_msg="100-row IEEE-CIS offline vs streaming predicted probabilities diverge!",
    )


def test_train_save_reload_and_schema_guard(tmp_path):
    """Exercise the production trainer without private input files."""
    from app.ml.pipelines.data_preprocessor import split_by_transaction_dt
    from app.ml.pipelines.training_pipeline import IeeeCisTrainingPipeline

    rng = np.random.default_rng(42)
    n = 480
    frame = pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": np.arange(n) * 60,
        "TransactionAmt": rng.uniform(10, 1000, n),
        "card1": np.arange(n) % 7,
        "card2": 100,
        "ProductCD": "W",
        "isFraud": (np.arange(n) % 5 == 0).astype(int),
    })
    frame = frame.join(compute_causal_card_velocity_df(frame))
    splits = split_by_transaction_dt(frame, split_metadata_path=tmp_path / "unused.json")
    trainer = IeeeCisTrainingPipeline(output_dir=tmp_path)
    pipeline, report = trainer.train_and_evaluate(frame, splits)
    assert report["recommended_model"] == "xgboost_only"
    trainer.save_artifacts()
    service = FraudInferenceService(model_dir=str(tmp_path))
    held = frame.iloc[splits["test_idx"]]
    matrix = service._preprocessor.transform(held).astype(np.float32)
    assert service._preprocessor._train_oof_te_ is None
    assert matrix.shape[1] == service._booster.num_features()
    np.testing.assert_allclose(service._booster.inplace_predict(matrix),
                               pipeline.predict_proba(held)[:, 1], atol=1e-6)
    metadata = tmp_path / "feature_metadata.json"
    data = json.loads(metadata.read_text())
    data["feature_names"].reverse()
    metadata.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Feature schema"):
        FraudInferenceService(model_dir=str(tmp_path))


def test_explicit_missing_checkpoint_does_not_load_default(tmp_path):
    with pytest.raises(FileNotFoundError):
        FraudInferenceService(model_dir=str(tmp_path / "missing"))
