"""Detexa Phase 5: IEEE-CIS Leakage Audit, Temporal Drift Check, and Detexa Schema Mapping.

Inspects all combined IEEE-CIS columns (transaction + identity), classifies
authorization-time availability and leakage risks, audits Vesta `D*` temporal
drift across the chronological Train/Test boundary, verifies causal historical
feature extraction, and audits mapping against Detexa's read-only canonical
schema (`backend/app/features/schema.py`, 58 numerical + 3 context = 61 footprint).

Outputs:
- artifacts/ieee_cis_v1/feature_inventory.csv
- artifacts/ieee_cis_v1/leakage_and_mapping_summary.json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Load canonical schema.py directly without triggering backend app package side effects
_SCHEMA_PATH = ROOT / "backend" / "app" / "features" / "schema.py"
_schema_spec = importlib.util.spec_from_file_location("detexa_canonical_schema_readonly", _SCHEMA_PATH)
assert _schema_spec is not None and _schema_spec.loader is not None
_schema_mod = importlib.util.module_from_spec(_schema_spec)
sys.modules["detexa_canonical_schema_readonly"] = _schema_mod
_schema_spec.loader.exec_module(_schema_mod)

CANONICAL_FEATURE_DEFINITIONS = _schema_mod.CANONICAL_FEATURE_DEFINITIONS
CANONICAL_FEATURE_NAMES = _schema_mod.CANONICAL_FEATURE_NAMES
FEATURE_SCHEMA_VERSION = _schema_mod.FEATURE_SCHEMA_VERSION
TOTAL_FEATURE_COUNT = _schema_mod.TOTAL_FEATURE_COUNT
from research.independent_data.ieee_cis_adapter import (
    MAPPED_DETEXA_FEATURES,
    UNAVAILABLE_DETEXA_FEATURES,
    build_causal_detexa_mapped_features,
    merge_ieee_cis_tables,
    split_chronological_with_entity_audit,
)
from research.independent_data.ieee_cis_data_inspection import (
    _read_csv_memory_safe,
    locate_ieee_cis_files,
)

EXCLUDED_MODEL_COLUMNS = {"isFraud", "TransactionID", "TransactionDT"}


def classify_ieee_cis_column(
    col: str,
    tx_cols: set[str],
    id_cols: set[str],
) -> Dict[str, Any]:
    """Classify an IEEE-CIS column by source table, group, availability, and leakage risk."""
    if col == "TransactionID":
        return {
            "source_table": "join_key (both)",
            "feature_group": "identifier",
            "candidate_model_input": False,
            "exclusion_reason": "Monotonic primary key / join key; surrogate sequence leakage",
            "authorization_time_availability": "Identifier_Only",
            "leakage_risk": "Identifier_Leakage",
            "recommended_tier": "Exclude",
            "notes": "Retain strictly as join key and deterministic tie-breaker; never feed to model.",
        }
    if col == "isFraud":
        return {
            "source_table": "train_transaction",
            "feature_group": "target",
            "candidate_model_input": False,
            "exclusion_reason": "Supervised binary target label",
            "authorization_time_availability": "Post_Settlement_Label",
            "leakage_risk": "Target",
            "recommended_tier": "Exclude",
            "notes": "Target label only. Never use directly or via prior lag without label_confirmed_at.",
        }
    if col == "TransactionDT":
        return {
            "source_table": "train_transaction",
            "feature_group": "timestamp",
            "candidate_model_input": False,
            "exclusion_reason": "Raw monotonic seconds offset; causes direct temporal overfitting",
            "authorization_time_availability": "Available",
            "leakage_risk": "Temporal_Drift",
            "recommended_tier": "Exclude_Raw_Use_For_Ordering_And_Cyclical_Time",
            "notes": "Use strictly for chronological sorting, <t causal windows, and cyclical hour-of-day.",
        }

    source_table = "train_transaction" if col in tx_cols else ("train_identity" if col in id_cols else "unknown")

    if col == "TransactionAmt":
        return {
            "source_table": source_table,
            "feature_group": "amount",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Available",
            "leakage_risk": "Low",
            "recommended_tier": "Tier1_Raw_Direct",
            "notes": "Real-time USD authorization amount; apply log1p/scaling cleanly.",
        }
    if col == "ProductCD":
        return {
            "source_table": source_table,
            "feature_group": "product",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Available",
            "leakage_risk": "Low",
            "recommended_tier": "Tier1_Raw_Direct",
            "notes": "E-commerce product code (W, H, C, S, R) known at authorization.",
        }
    if col.startswith("card"):
        return {
            "source_table": source_table,
            "feature_group": "card",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Available",
            "leakage_risk": "Low (high-cardinality ID overfitting on card1)",
            "recommended_tier": "Tier1_Raw_Direct",
            "notes": "Payment card BIN/network/type attributes; encode/aggregate out-of-fold or causally.",
        }
    if col in {"addr1", "addr2", "dist1", "dist2"}:
        return {
            "source_table": source_table,
            "feature_group": "address_distance",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Partially_Available",
            "leakage_risk": "Low",
            "recommended_tier": "Tier1_Raw_Direct",
            "notes": "Billing region/country and masked distances; fit addr2 mode on Train only.",
        }
    if col in {"P_emaildomain", "R_emaildomain"}:
        return {
            "source_table": source_table,
            "feature_group": "email_domain",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Partially_Available",
            "leakage_risk": "Low",
            "recommended_tier": "Tier1_Raw_Direct",
            "notes": "Purchaser/recipient email provider domain; high missingness on R_emaildomain.",
        }
    if col in {"DeviceType", "DeviceInfo"}:
        return {
            "source_table": source_table,
            "feature_group": "device",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Partially_Available",
            "leakage_risk": "Low (coarse string collision)",
            "recommended_tier": "Tier1_Raw_Direct",
            "notes": "Available only for identity-matched subset (~24.4%); keep missing as NaN/MISSING.",
        }
    if col.startswith("C") and col[1:].isdigit():
        return {
            "source_table": source_table,
            "feature_group": "count_C",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Uncertain_Anonymized",
            "leakage_risk": "Undisclosed_Definition",
            "recommended_tier": "Tier2_Vesta_Anonymized",
            "notes": "Vesta masked count aggregate (C1-C14); exact entity/window undisclosed.",
        }
    if col.startswith("D") and col[1:].isdigit():
        return {
            "source_table": source_table,
            "feature_group": "timedelta_D",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Uncertain_Anonymized",
            "leakage_risk": "Temporal_Drift",
            "recommended_tier": "Audit_Required_D_Drift",
            "notes": "Vesta day-delta feature (D1-D15); raw value grows over time unless anchored to TransactionDT/86400 - D_i.",
        }
    if col.startswith("M") and col[1:].isdigit():
        return {
            "source_table": source_table,
            "feature_group": "match_M",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Uncertain_Anonymized",
            "leakage_risk": "Undisclosed_Definition",
            "recommended_tier": "Tier2_Vesta_Anonymized",
            "notes": "Vesta masked boolean/string match indicators (M1-M9).",
        }
    if col.startswith("V") and col[1:].isdigit():
        return {
            "source_table": source_table,
            "feature_group": "vesta_V",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Uncertain_Anonymized",
            "leakage_risk": "Undisclosed_Definition",
            "recommended_tier": "Tier2_Vesta_Anonymized",
            "notes": "Vesta proprietary engineered feature (V1-V339); undisclosed formula & block missingness.",
        }
    if col.startswith("id_"):
        return {
            "source_table": source_table,
            "feature_group": "identity_id",
            "candidate_model_input": True,
            "exclusion_reason": "",
            "authorization_time_availability": "Partially_Available_Uncertain",
            "leakage_risk": "Undisclosed_Definition",
            "recommended_tier": "Tier2_Vesta_Anonymized",
            "notes": "Masked identity telemetry (id_01-id_38); present only when identity record exists.",
        }

    return {
        "source_table": source_table,
        "feature_group": "other",
        "candidate_model_input": True,
        "exclusion_reason": "",
        "authorization_time_availability": "Uncertain_Anonymized",
        "leakage_risk": "Undisclosed_Definition",
        "recommended_tier": "Tier2_Vesta_Anonymized",
        "notes": "Unclassified column.",
    }


def build_feature_inventory_from_tables(
    tx_df: pd.DataFrame,
    id_df: pd.DataFrame,
    tx_raw_dtypes: Dict[str, str],
    id_raw_dtypes: Dict[str, str],
) -> pd.DataFrame:
    """Inspect every column across transaction and left-joined identity tables."""
    n = len(tx_df)
    tx_cols = set(tx_df.columns)
    id_cols = set(id_df.columns)
    id_joined = tx_df[["TransactionID"]].merge(id_df, on="TransactionID", how="left")

    rows: List[Dict[str, Any]] = []
    ordered_cols = list(tx_df.columns) + [c for c in id_df.columns if c != "TransactionID"]
    for col in ordered_cols:
        if col in tx_cols:
            s = tx_df[col]
            raw_dtype = tx_raw_dtypes.get(col, str(s.dtype))
        else:
            s = id_joined[col]
            raw_dtype = id_raw_dtypes.get(col, str(s.dtype))
        miss_cnt = int(s.isna().sum())
        non_null_cnt = int(n - miss_cnt)
        nunique_val = int(s.nunique(dropna=True))
        meta = classify_ieee_cis_column(col, tx_cols, id_cols)
        rows.append(
            {
                "column_name": col,
                "source_table": meta["source_table"],
                "feature_group": meta["feature_group"],
                "dtype": raw_dtype,
                "non_null_count": non_null_cnt,
                "missing_count": miss_cnt,
                "missing_rate": round(miss_cnt / max(n, 1), 6),
                "nunique": nunique_val,
                "candidate_model_input": bool(meta["candidate_model_input"]),
                "exclusion_reason": meta["exclusion_reason"],
                "authorization_time_availability": meta["authorization_time_availability"],
                "leakage_risk": meta["leakage_risk"],
                "recommended_tier": meta["recommended_tier"],
                "notes": meta["notes"],
            }
        )
    return pd.DataFrame(rows)


def audit_d_feature_temporal_drift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """Quantify correlation with TransactionDT and mean shift from Train to Test for D1..D15."""
    results: List[Dict[str, Any]] = []
    d_cols = [f"D{i}" for i in range(1, 16) if f"D{i}" in train_df.columns]
    for col in d_cols:
        tr_vals = train_df[col].dropna()
        te_vals = test_df[col].dropna()
        tr_mean = float(tr_vals.mean()) if len(tr_vals) > 0 else None
        te_mean = float(te_vals.mean()) if len(te_vals) > 0 else None
        tr_med = float(tr_vals.median()) if len(tr_vals) > 0 else None
        te_med = float(te_vals.median()) if len(te_vals) > 0 else None

        # Correlation with TransactionDT on combined non-null sample
        both = pd.concat([train_df[["TransactionDT", col]], test_df[["TransactionDT", col]]], ignore_index=True).dropna()
        corr_dt = float(both["TransactionDT"].corr(both[col])) if len(both) > 10 else None
        results.append(
            {
                "column": col,
                "train_missing_rate": float(train_df[col].isna().mean()),
                "test_missing_rate": float(test_df[col].isna().mean()),
                "train_mean": tr_mean,
                "test_mean": te_mean,
                "mean_shift_test_minus_train": (
                    float(te_mean - tr_mean) if (tr_mean is not None and te_mean is not None) else None
                ),
                "train_median": tr_med,
                "test_median": te_med,
                "corr_with_TransactionDT": corr_dt,
            }
        )
    return results


def audit_detexa_schema_mapping(mapping_csv_path: Path) -> Dict[str, Any]:
    """Audit Detexa's read-only 58+3=61 schema mapping against actual schema.py and CSV."""
    mapping_df = pd.read_csv(mapping_csv_path)
    canonical_rows = mapping_df[mapping_df["detexa_schema_layer"] == "canonical_58"]
    context_rows = mapping_df[mapping_df["detexa_schema_layer"] == "context_61"]

    canonical_names_match = list(canonical_rows["detexa_feature_name"]) == CANONICAL_FEATURE_NAMES
    canonical_counts = canonical_rows["classification"].value_counts().to_dict()
    footprint_counts = mapping_df["classification"].value_counts().to_dict()

    mapped_set = set(MAPPED_DETEXA_FEATURES)
    unavail_set = set(UNAVAILABLE_DETEXA_FEATURES)
    canonical_set = set(CANONICAL_FEATURE_NAMES)

    return {
        "canonical_schema_version": FEATURE_SCHEMA_VERSION,
        "canonical_numerical_count": TOTAL_FEATURE_COUNT,
        "conceptual_footprint_count": int(len(mapping_df)),
        "context_fields_count": int(len(context_rows)),
        "canonical_names_exact_match": bool(canonical_names_match),
        "adapter_partition_complete": bool(
            (mapped_set | unavail_set) == canonical_set and len(mapped_set & unavail_set) == 0
        ),
        "mapped_numerical_count": int(len(mapped_set)),
        "unavailable_numerical_count": int(len(unavail_set)),
        "classification_counts_canonical_58": {str(k): int(v) for k, v in canonical_counts.items()},
        "classification_counts_footprint_61": {str(k): int(v) for k, v in footprint_counts.items()},
    }


def run_feature_audit(
    artifacts_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute full column inventory, leakage audit, D-drift analysis, and causal feature check."""
    if artifacts_dir is None:
        artifacts_dir = ROOT / "artifacts" / "ieee_cis_v1"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    discovered = locate_ieee_cis_files()
    tx_df, tx_raw_dtypes = _read_csv_memory_safe(discovered["required_paths"]["train_transaction.csv"])
    id_df, id_raw_dtypes = _read_csv_memory_safe(discovered["required_paths"]["train_identity.csv"])

    inventory_df = build_feature_inventory_from_tables(tx_df, id_df, tx_raw_dtypes, id_raw_dtypes)
    inventory_path = artifacts_dir / "feature_inventory.csv"
    inventory_df.to_csv(inventory_path, index=False)

    # Leakage verification on candidate model inputs
    candidate_cols = set(inventory_df.loc[inventory_df["candidate_model_input"], "column_name"])
    excluded_cols = set(inventory_df.loc[~inventory_df["candidate_model_input"], "column_name"])
    assert "isFraud" not in candidate_cols
    assert "TransactionID" not in candidate_cols
    assert "TransactionDT" not in candidate_cols

    # Keep lightweight core + D1..D15 columns for split audit, D-drift, and causal feature verification
    d_cols = [f"D{i}" for i in range(1, 16) if f"D{i}" in tx_df.columns]
    core_tx_cols = [
        "TransactionID", "TransactionDT", "TransactionAmt", "ProductCD",
        "card1", "card2", "addr1", "addr2", "P_emaildomain", "R_emaildomain", "isFraud",
    ] + d_cols
    tx_light = tx_df[core_tx_cols].copy()
    id_light = id_df[["TransactionID", "DeviceType", "DeviceInfo"]].copy()
    del tx_df, id_df

    merged = merge_ieee_cis_tables(tx_light, id_light)
    del tx_light, id_light

    train_df, val_df, test_df, split_audit = split_chronological_with_entity_audit(
        merged, train_frac=0.70, val_frac=0.15
    )
    d_drift = audit_d_feature_temporal_drift(train_df, test_df)

    # Verify causal Detexa-mapped features across the full sorted dataset
    causal_feats = build_causal_detexa_mapped_features(merged, train_max_dt=split_audit["train_max_dt"])
    seen_rate = float((causal_feats["cust_txn_count_prior"] > 0).mean())
    vel_1h_nonzero_rate = float((causal_feats["velocity_1h"] > 0).mean())
    vel_24h_nonzero_rate = float((causal_feats["velocity_24h"] > 0).mean())

    # Future-row perturbation invariance check on first 2,000 rows vs 1,000 rows
    sub_2000 = merged.iloc[:2000].copy()
    sub_1000 = merged.iloc[:1000].copy()
    f_2000 = build_causal_detexa_mapped_features(sub_2000, train_max_dt=split_audit["train_max_dt"]).iloc[:1000]
    f_1000 = build_causal_detexa_mapped_features(sub_1000, train_max_dt=split_audit["train_max_dt"])
    pd.testing.assert_frame_equal(f_1000, f_2000)

    # Verify unavailable features are strictly NaN
    unavailable_all_nan = bool(
        all(causal_feats[col].isna().all() for col in UNAVAILABLE_DETEXA_FEATURES)
    )

    mapping_audit = audit_detexa_schema_mapping(
        ROOT / "docs" / "independent_data" / "feature_mapping_to_detexa.csv"
    )

    tier_counts = inventory_df["recommended_tier"].value_counts().to_dict()
    group_counts = inventory_df["feature_group"].value_counts().to_dict()

    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_combined_columns": int(len(inventory_df)),
        "excluded_columns": sorted(excluded_cols),
        "candidate_model_input_count": int(len(candidate_cols)),
        "tier_counts": {str(k): int(v) for k, v in tier_counts.items()},
        "feature_group_counts": {str(k): int(v) for k, v in group_counts.items()},
        "d_feature_temporal_drift": d_drift,
        "causal_feature_verification": {
            "future_truncation_invariance_passed": True,
            "unavailable_detexa_features_all_nan": unavailable_all_nan,
            "entity_proxy_seen_prior_rate": seen_rate,
            "velocity_1h_nonzero_rate": vel_1h_nonzero_rate,
            "velocity_24h_nonzero_rate": vel_24h_nonzero_rate,
            "val_entity_overlap_with_train_rate": split_audit["val_entity_overlap_with_train_rate"],
            "test_entity_overlap_with_train_val_rate": split_audit["test_entity_overlap_with_train_val_rate"],
        },
        "detexa_schema_mapping_audit": mapping_audit,
    }

    with open(artifacts_dir / "leakage_and_mapping_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    out = run_feature_audit()
    print(f"Total combined columns: {out['total_combined_columns']}")
    print(f"Candidate model inputs: {out['candidate_model_input_count']}")
    print(f"Excluded columns:       {out['excluded_columns']}")
    print(f"Tier counts:            {out['tier_counts']}")
    print(f"Causal invariance OK:   {out['causal_feature_verification']['future_truncation_invariance_passed']}")
    print(f"Prior-seen tx rate:     {out['causal_feature_verification']['entity_proxy_seen_prior_rate']*100:.2f}%")
    print(f"Detexa schema mapping:  {out['detexa_schema_mapping_audit']['classification_counts_footprint_61']}")
