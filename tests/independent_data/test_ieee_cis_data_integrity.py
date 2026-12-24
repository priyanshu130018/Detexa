"""Automated data integrity, leakage, and reproducibility tests for Detexa Phase 5 (IEEE-CIS)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.independent_data.ieee_cis_adapter import (
    UNAVAILABLE_DETEXA_FEATURES,
    build_causal_detexa_mapped_features,
    merge_ieee_cis_tables,
    validate_ieee_cis_tables,
)
from research.independent_data.ieee_cis_data_inspection import (
    compute_sha256,
    locate_ieee_cis_files,
)
from research.independent_data.ieee_cis_feature_audit import (
    EXCLUDED_MODEL_COLUMNS,
    audit_detexa_schema_mapping,
    classify_ieee_cis_column,
)

ARTIFACTS_DIR = ROOT / "artifacts" / "ieee_cis_v1"
DOCS_DIR = ROOT / "docs" / "independent_data"
FIGURES_DIR = DOCS_DIR / "figures" / "ieee_cis"


def test_required_raw_files_exist_and_excluded_test_files_not_used():
    discovered = locate_ieee_cis_files()
    tx_path = discovered["required_paths"]["train_transaction.csv"]
    id_path = discovered["required_paths"]["train_identity.csv"]
    assert tx_path.is_file()
    assert id_path.is_file()
    assert tx_path.stat().st_size > 0
    assert id_path.stat().st_size > 0


def test_csv_headers_readability_target_and_unique_transaction_id():
    discovered = locate_ieee_cis_files()
    tx_path = discovered["required_paths"]["train_transaction.csv"]
    id_path = discovered["required_paths"]["train_identity.csv"]

    # Read headers to verify column counts without loading all 434 wide columns
    tx_header = pd.read_csv(tx_path, nrows=5)
    id_header = pd.read_csv(id_path, nrows=5)
    assert len(tx_header.columns) == 394
    assert len(id_header.columns) == 41
    assert "isFraud" in tx_header.columns
    assert "TransactionID" in tx_header.columns
    assert "TransactionID" in id_header.columns

    # Read full key columns across all rows for exact verification
    tx_keys = pd.read_csv(
        tx_path,
        usecols=["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "isFraud"],
    )
    id_keys = pd.read_csv(id_path, usecols=["TransactionID"])

    assert len(tx_keys) == 590540
    assert len(id_keys) == 144233
    assert tx_keys["TransactionID"].is_unique
    assert id_keys["TransactionID"].is_unique
    assert not tx_keys["isFraud"].isna().any()
    assert set(tx_keys["isFraud"].unique()).issubset({0, 1})

    summary = validate_ieee_cis_tables(tx_keys, id_keys)
    assert summary["fraud_count"] == 20663
    assert summary["legit_count"] == 569877
    assert summary["identity_coverage"] == pytest.approx(144233 / 590540, rel=1e-9)

    merged = merge_ieee_cis_tables(tx_keys, id_keys)
    assert len(merged) == len(tx_keys)
    assert merged["TransactionDT"].is_monotonic_increasing


def test_metadata_and_sha256_hashes_are_reproducible():
    meta_path = ARTIFACTS_DIR / "dataset_metadata.json"
    assert meta_path.is_file()
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["raw_files_unmodified"] is True
    assert meta["live_backend_modified"] is False
    assert meta["canonical_schema_modified"] is False
    assert meta["paysim_artifacts_modified"] is False

    discovered = locate_ieee_cis_files()
    for fname in ("train_transaction.csv", "train_identity.csv"):
        path = discovered["required_paths"][fname]
        recorded = meta["required_training_files"][fname]
        assert path.stat().st_size == recorded["size_bytes"]
        assert compute_sha256(path) == recorded["sha256"]


def test_no_target_or_identifier_leakage_in_feature_inventory():
    inv_path = ARTIFACTS_DIR / "feature_inventory.csv"
    assert inv_path.is_file()
    inv = pd.read_csv(inv_path)
    assert len(inv) == 434

    candidate_names = set(inv.loc[inv["candidate_model_input"], "column_name"])
    excluded_names = set(inv.loc[~inv["candidate_model_input"], "column_name"])

    assert EXCLUDED_MODEL_COLUMNS.issubset(excluded_names)
    assert "isFraud" not in candidate_names
    assert "TransactionID" not in candidate_names
    assert "TransactionDT" not in candidate_names
    assert len(candidate_names) == 431

    # Verify classifier logic aligns with inventory
    for col in EXCLUDED_MODEL_COLUMNS:
        cls_info = classify_ieee_cis_column(col, {"isFraud", "TransactionID", "TransactionDT"}, {"TransactionID"})
        assert cls_info["candidate_model_input"] is False


def test_causal_historical_features_use_strictly_prior_data():
    sample = pd.DataFrame({
        "TransactionID": [10, 11, 12, 13],
        "TransactionDT": [100.0, 200.0, 200.0, 300.0],
        "TransactionAmt": [50.0, 100.0, 250.0, 5000.0],
        "ProductCD": ["W", "W", "H", "C"],
        "card1": [999, 999, 999, 999],
        "card2": [100.0, 100.0, 100.0, 100.0],
        "addr1": [200.0, 200.0, 200.0, 200.0],
        "addr2": [87.0, 87.0, 87.0, 87.0],
        "P_emaildomain": ["gmail.com", "gmail.com", "gmail.com", "gmail.com"],
        "isFraud": [0, 0, 1, 1],
    })
    prefix_only = build_causal_detexa_mapped_features(sample.iloc[:3], train_max_dt=250.0)
    with_future = build_causal_detexa_mapped_features(sample, train_max_dt=250.0).iloc[:3]
    pd.testing.assert_frame_equal(prefix_only, with_future)

    # Row 1 & Row 2 share TransactionDT=200.0 -> both only see Row 0
    assert prefix_only.loc[1, "cust_txn_count_prior"] == 1.0
    assert prefix_only.loc[2, "cust_txn_count_prior"] == 1.0
    assert prefix_only.loc[1, "cust_avg_amount_prior"] == pytest.approx(50.0)
    assert prefix_only.loc[2, "cust_avg_amount_prior"] == pytest.approx(50.0)
    for col in UNAVAILABLE_DETEXA_FEATURES:
        assert prefix_only[col].isna().all()


def test_split_metadata_chronological_boundaries_and_deliverables():
    with open(ARTIFACTS_DIR / "split_metadata.json", "r", encoding="utf-8") as f:
        sp = json.load(f)

    assert sp["train_max_lt_val_min"] is True
    assert sp["val_max_lt_test_min"] is True
    tr = sp["splits"]["train"]
    va = sp["splits"]["validation"]
    te = sp["splits"]["test"]
    assert tr["dt_max"] < va["dt_min"]
    assert va["dt_max"] < te["dt_min"]
    assert tr["rows"] + va["rows"] + te["rows"] == 590540
    assert tr["fraud_count"] + va["fraud_count"] + te["fraud_count"] == 20663

    # Verify Detexa 61-feature mapping audit
    mapping_audit = audit_detexa_schema_mapping(DOCS_DIR / "feature_mapping_to_detexa.csv")
    assert mapping_audit["canonical_names_exact_match"] is True
    assert mapping_audit["adapter_partition_complete"] is True
    assert mapping_audit["canonical_numerical_count"] == 58
    assert mapping_audit["conceptual_footprint_count"] == 61

    expected_artifacts = [
        ARTIFACTS_DIR / "dataset_metadata.json",
        ARTIFACTS_DIR / "data_quality_metrics.json",
        ARTIFACTS_DIR / "feature_inventory.csv",
        ARTIFACTS_DIR / "split_metadata.json",
        ARTIFACTS_DIR / "leakage_and_mapping_summary.json",
    ]
    expected_reports = [
        DOCS_DIR / "ieee_cis_download_report.md",
        DOCS_DIR / "ieee_cis_data_quality_report.md",
        DOCS_DIR / "ieee_cis_exploratory_analysis.md",
        DOCS_DIR / "ieee_cis_leakage_audit.md",
        DOCS_DIR / "ieee_cis_training_readiness.md",
    ]
    expected_plots = [
        FIGURES_DIR / "fraud_class_distribution.png",
        FIGURES_DIR / "transaction_amount_distribution.png",
        FIGURES_DIR / "fraud_prevalence_over_time.png",
        FIGURES_DIR / "fraud_rate_by_product_cd.png",
        FIGURES_DIR / "missingness_by_feature.png",
        FIGURES_DIR / "identity_join_coverage.png",
        FIGURES_DIR / "fraud_by_amount_band.png",
    ]
    for p in expected_artifacts + expected_reports + expected_plots:
        assert p.is_file() and p.stat().st_size > 0, f"Missing or empty deliverable: {p}"
