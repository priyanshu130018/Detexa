"""Automated tests for Detexa Phase 4 independent-data adapters and evaluation pipeline."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app.features.schema import CANONICAL_FEATURE_NAMES, TOTAL_FEATURE_COUNT
from research.independent_data.evaluation_pipeline import (
    evaluate_predictions,
    run_leakage_safe_xgb_benchmark,
)
from research.independent_data.ieee_cis_adapter import (
    UNAVAILABLE_DETEXA_FEATURES,
    assess_paysim_v3_compatibility,
    build_causal_detexa_mapped_features,
    build_entity_proxy,
    merge_ieee_cis_tables,
    split_chronological_with_entity_audit,
    validate_ieee_cis_tables,
)


def _make_ieee_fixture(n: int = 120, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    tx = pd.DataFrame({
        "TransactionID": np.arange(1000, 1000 + n),
        "TransactionDT": np.sort(rng.integers(86400, 86400 + 30 * 86400, size=n)),
        "TransactionAmt": np.round(rng.uniform(10.0, 600.0, size=n), 2),
        "ProductCD": rng.choice(["W", "H", "C", "S", "R"], size=n),
        "card1": rng.choice([1001, 1002, 1003, 1004, np.nan], size=n),
        "card2": rng.choice([111.0, 222.0, np.nan], size=n),
        "addr1": rng.choice([200.0, 300.0, np.nan], size=n),
        "addr2": rng.choice([87.0, 87.0, 87.0, 60.0, np.nan], size=n),
        "P_emaildomain": rng.choice(["gmail.com", "yahoo.com", None], size=n),
        "R_emaildomain": rng.choice(["gmail.com", "shop.com", None, None], size=n),
        "isFraud": rng.choice([0, 0, 0, 0, 1], size=n),
    })
    # Ensure both classes exist in each third
    tx.loc[5, "isFraud"] = 1
    tx.loc[n // 2 + 2, "isFraud"] = 1
    tx.loc[n - 3, "isFraud"] = 1
    tx.loc[0, "isFraud"] = 0
    tx.loc[n // 2, "isFraud"] = 0
    tx.loc[n - 1, "isFraud"] = 0

    # Partial identity table (~30% coverage)
    id_sub = tx.iloc[::3][["TransactionID"]].copy()
    id_sub["DeviceType"] = rng.choice(["desktop", "mobile"], size=len(id_sub))
    id_sub["DeviceInfo"] = rng.choice(["Windows", "iOS Device", "MacOS"], size=len(id_sub))
    return tx, id_sub


def test_validate_and_merge_ieee_cis():
    tx, id_df = _make_ieee_fixture(60)
    summary = validate_ieee_cis_tables(tx, id_df)
    assert summary["row_count"] == 60
    assert 0.25 <= summary["identity_coverage"] <= 0.40

    merged = merge_ieee_cis_tables(tx.sample(frac=1.0, random_state=7), id_df)
    assert merged["TransactionDT"].is_monotonic_increasing
    assert len(merged) == 60


def test_unlinked_cold_start_isolation():
    df = pd.DataFrame({
        "TransactionID": [1, 2, 3],
        "TransactionDT": [100, 200, 300],
        "TransactionAmt": [50.0, 60.0, 70.0],
        "ProductCD": ["W", "W", "W"],
        "card1": [np.nan, np.nan, 1001],
        "card2": [np.nan, np.nan, 111.0],
        "addr1": [np.nan, np.nan, 200.0],
        "P_emaildomain": [None, None, "gmail.com"],
        "isFraud": [0, 0, 0],
    })
    proxies = build_entity_proxy(df)
    assert proxies.iloc[0] != proxies.iloc[1]
    assert proxies.iloc[0].startswith("__UNLINKED__")


def test_no_future_or_same_second_leakage_and_no_fake_imputation():
    base_tx = pd.DataFrame({
        "TransactionID": [1, 2, 3],
        "TransactionDT": [1000.0, 2000.0, 2000.0],
        "TransactionAmt": [100.0, 200.0, 999.0],
        "ProductCD": ["W", "H", "C"],
        "card1": [1234, 1234, 1234],
        "card2": [500.0, 500.0, 500.0],
        "addr1": [10.0, 10.0, 10.0],
        "addr2": [87.0, 87.0, 60.0],
        "P_emaildomain": ["gmail.com", "gmail.com", "gmail.com"],
        "DeviceType": ["desktop", "mobile", "desktop"],
        "DeviceInfo": ["Windows", "iOS", "MacOS"],
        "isFraud": [0, 0, 1],
    })
    ext_tx = pd.concat([
        base_tx,
        pd.DataFrame({
            "TransactionID": [4],
            "TransactionDT": [2500.0],
            "TransactionAmt": [5000.0],
            "ProductCD": ["R"],
            "card1": [1234],
            "card2": [500.0],
            "addr1": [10.0],
            "addr2": [87.0],
            "P_emaildomain": ["gmail.com"],
            "DeviceType": ["mobile"],
            "DeviceInfo": ["Android"],
            "isFraud": [1],
        }),
    ], ignore_index=True)

    f_base = build_causal_detexa_mapped_features(base_tx, train_max_dt=2000.0)
    f_ext = build_causal_detexa_mapped_features(ext_tx, train_max_dt=2000.0).iloc[:3]
    pd.testing.assert_frame_equal(f_base, f_ext)

    # Row 1 & Row 2 share TransactionDT=2000.0: neither may see the other, both only see Row 0 (count=1, avg=100.0)
    assert f_base.loc[1, "cust_txn_count_prior"] == 1.0
    assert f_base.loc[2, "cust_txn_count_prior"] == 1.0
    assert f_base.loc[1, "cust_avg_amount_prior"] == pytest.approx(100.0)
    assert f_base.loc[2, "cust_avg_amount_prior"] == pytest.approx(100.0)
    assert f_base.loc[1, "velocity_1h"] == 1.0
    assert f_base.loc[2, "velocity_1h"] == 1.0

    # Unavailable features must remain NaN (never silently fabricated)
    for col in UNAVAILABLE_DETEXA_FEATURES:
        assert f_base[col].isna().all(), f"Unavailable feature {col} was unexpectedly fabricated!"


def test_chronological_split_boundaries():
    tx, id_df = _make_ieee_fixture(120)
    merged = merge_ieee_cis_tables(tx, id_df)
    tr, va, te, audit = split_chronological_with_entity_audit(merged, train_frac=0.70, val_frac=0.15)
    assert float(tr["TransactionDT"].max()) < float(va["TransactionDT"].min())
    assert float(va["TransactionDT"].max()) < float(te["TransactionDT"].min())
    assert len(tr) + len(va) + len(te) == len(merged)
    assert 0.0 <= audit["test_entity_overlap_with_train_val_rate"] <= 1.0


def test_paysim_v3_cross_dataset_compatibility_rejected():
    tx, _ = _make_ieee_fixture(20)
    report = assess_paysim_v3_compatibility(tx)
    assert report["zero_shot_inference_valid"] is False
    assert len(report["semantic_incompatibilities"]) >= 3


def test_acceptance_gate_enforces_all_six_criteria():
    y_true = np.array([0] * 90 + [1] * 10)
    # Strong AUC/PR/Precision but poor Recall (50% < 85%) -> must FAIL overall_passed
    probs = np.concatenate([np.full(90, 0.05), np.array([0.9] * 5 + [0.1] * 5)])
    res = evaluate_predictions(y_true, probs, threshold=0.5)
    assert res["precision"] == 1.0
    assert res["recall"] == 0.5
    assert res["acceptance_gate"]["checks"]["Recall >= 0.85"] is False
    assert res["acceptance_gate"]["checks"]["FNR <= 0.15"] is False
    assert res["acceptance_gate"]["overall_passed"] is False


def test_end_to_end_pipeline_plumbing_on_fixture():
    tx, id_df = _make_ieee_fixture(180, seed=99)
    merged = merge_ieee_cis_tables(tx, id_df)
    tr, va, te, audit = split_chronological_with_entity_audit(merged, train_frac=0.65, val_frac=0.15)

    feats_all = build_causal_detexa_mapped_features(merged, train_max_dt=audit["train_max_dt"])
    n_tr, n_va = len(tr), len(va)
    X_tr = feats_all.iloc[:n_tr]
    X_va = feats_all.iloc[n_tr:n_tr + n_va]
    X_te = feats_all.iloc[n_tr + n_va:]

    out = run_leakage_safe_xgb_benchmark(
        X_tr, tr["isFraud"].to_numpy(),
        X_va, va["isFraud"].to_numpy(),
        X_te, te["isFraud"].to_numpy(),
        test_meta=te,
        xgb_params={"n_estimators": 20, "early_stopping_rounds": 5},
    )
    assert "usable_features" in out
    assert all(c not in out["usable_features"] for c in UNAVAILABLE_DETEXA_FEATURES)
    assert "test_metrics" in out
    assert "acceptance_gate" in out["test_metrics"]


def test_phase4_deliverables_and_schema_mapping_integrity():
    expected_files = [
        ROOT / "docs" / "independent_data" / "dataset_landscape.md",
        ROOT / "docs" / "independent_data" / "dataset_comparison.csv",
        ROOT / "docs" / "independent_data" / "feature_mapping_to_detexa.csv",
        ROOT / "docs" / "independent_data" / "data_quality_assessment.md",
        ROOT / "docs" / "independent_data" / "evaluation_protocol.md",
        ROOT / "docs" / "independent_data" / "independent_validation_roadmap.md",
        ROOT / "artifacts" / "independent_data" / "dataset_metadata.json",
    ]
    for p in expected_files:
        assert p.exists(), f"Missing deliverable: {p}"

    mapping_df = pd.read_csv(ROOT / "docs" / "independent_data" / "feature_mapping_to_detexa.csv")
    canonical_rows = mapping_df[mapping_df["detexa_schema_layer"] == "canonical_58"]
    assert len(canonical_rows) == TOTAL_FEATURE_COUNT == 58
    assert list(canonical_rows["detexa_feature_name"]) == CANONICAL_FEATURE_NAMES

    with open(ROOT / "artifacts" / "independent_data" / "dataset_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["live_backend_modified"] is False
    assert meta["canonical_schema_modified"] is False
    assert meta["paysim_v3_cross_dataset_assessment"]["zero_shot_evaluation_valid"] is False
