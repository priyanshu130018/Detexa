"""Detexa Phase 5: IEEE-CIS Dataset Inspection, Quality Verification, and EDA.

Inspects the manually downloaded official IEEE-CIS Fraud Detection CSV files
without modifying the raw data, live backend (`backend/app/`), canonical schema
(`backend/app/features/schema.py`), or PaySim v1/v2/v3 artifacts.

Outputs:
- artifacts/ieee_cis_v1/dataset_metadata.json
- artifacts/ieee_cis_v1/data_quality_metrics.json
- artifacts/ieee_cis_v1/split_metadata.json
- docs/independent_data/figures/ieee_cis/*.png
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.independent_data.ieee_cis_adapter import (
    build_entity_proxy,
    merge_ieee_cis_tables,
    split_chronological_with_entity_audit,
    validate_ieee_cis_tables,
)

REQUIRED_FILES = ("train_transaction.csv", "train_identity.csv")
OPTIONAL_COMPETITION_FILES = (
    "test_transaction.csv",
    "test_identity.csv",
    "sample_submission.csv",
)


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using streaming chunks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def locate_ieee_cis_files(
    search_roots: Optional[List[Path]] = None,
) -> Dict[str, Any]:
    """Search data/raw and immediate subdirectories for IEEE-CIS CSV files.

    Returns resolved paths for required training files and any optional
    competition files in the discovered directory.
    """
    if search_roots is None:
        candidates = [
            ROOT / "data" / "raw",
            ROOT / "backend" / "data" / "raw",
            ROOT / "research" / "independent_data" / "datasets" / "ieee_cis",
        ]
    else:
        candidates = list(search_roots)

    expanded_dirs: List[Path] = []
    for base in candidates:
        if base.exists() and base.is_dir():
            expanded_dirs.append(base)
            for child in sorted(base.iterdir()):
                if child.is_dir():
                    expanded_dirs.append(child)

    found_dir: Optional[Path] = None
    for d in expanded_dirs:
        if all((d / fname).is_file() for fname in REQUIRED_FILES):
            found_dir = d
            break

    if found_dir is None:
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"Could not find both {REQUIRED_FILES} in any searched directory: {searched}"
        )

    required_paths = {fname: found_dir / fname for fname in REQUIRED_FILES}
    optional_paths = {
        fname: found_dir / fname
        for fname in OPTIONAL_COMPETITION_FILES
        if (found_dir / fname).is_file()
    }
    other_files = sorted(
        p.name
        for p in found_dir.iterdir()
        if p.is_file() and p.name not in required_paths and p.name not in optional_paths
    )
    return {
        "base_dir": found_dir,
        "required_paths": required_paths,
        "optional_paths": optional_paths,
        "other_files_in_dir": other_files,
    }


def _file_record(path: Path, compute_hash: bool = True) -> Dict[str, Any]:
    size_bytes = int(path.stat().st_size)
    rec: Dict[str, Any] = {
        "filename": path.name,
        "relative_path": str(path.relative_to(ROOT)).replace("\\", "/")
        if path.is_relative_to(ROOT)
        else str(path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
    }
    if compute_hash:
        rec["sha256"] = compute_sha256(path)
    return rec


def _compute_amount_bands(df: pd.DataFrame) -> List[Dict[str, Any]]:
    bins = [-np.inf, 10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, np.inf]
    labels = [
        "<= $10",
        "($10, $50]",
        "($50, $100]",
        "($100, $250]",
        "($250, $500]",
        "($500, $1,000]",
        "> $1,000",
    ]
    band_series = pd.cut(df["TransactionAmt"], bins=bins, labels=labels)
    total_rows = len(df)
    grouped = (
        df.assign(amount_band=band_series)
        .groupby("amount_band", observed=False)["isFraud"]
        .agg(count="count", fraud_count="sum", fraud_rate="mean")
        .reset_index()
    )
    records: List[Dict[str, Any]] = []
    for _, row in grouped.iterrows():
        cnt = int(row["count"])
        fr_cnt = int(row["fraud_count"])
        records.append(
            {
                "band": str(row["amount_band"]),
                "count": cnt,
                "share": float(cnt / total_rows) if total_rows > 0 else 0.0,
                "fraud_count": fr_cnt,
                "legit_count": cnt - fr_cnt,
                "fraud_rate": float(row["fraud_rate"]) if cnt > 0 else 0.0,
            }
        )
    return records


def _compute_missing_summary(df: pd.DataFrame) -> Dict[str, Any]:
    n = len(df)
    miss_counts = df.isna().sum()
    miss_rates = miss_counts / max(n, 1)
    per_col = {
        col: {
            "missing_count": int(miss_counts[col]),
            "missing_rate": float(miss_rates[col]),
            "dtype": str(df[col].dtype),
        }
        for col in df.columns
    }
    return {
        "total_columns": int(len(df.columns)),
        "columns_zero_missing": int((miss_counts == 0).sum()),
        "columns_gt_50pct_missing": int((miss_rates > 0.50).sum()),
        "columns_gt_80pct_missing": int((miss_rates > 0.80).sum()),
        "columns_gt_90pct_missing": int((miss_rates > 0.90).sum()),
        "overall_cell_missing_rate": float(miss_counts.sum() / max(n * len(df.columns), 1)),
        "top_25_missing_columns": [
            {
                "column": col,
                "missing_count": int(miss_counts[col]),
                "missing_rate": float(miss_rates[col]),
            }
            for col in miss_rates.sort_values(ascending=False).head(25).index
        ],
        "per_column": per_col,
    }


def _generate_eda_plots(
    merged: pd.DataFrame,
    id_df: pd.DataFrame,
    split_audit: Dict[str, Any],
    merged_miss_rates: pd.Series,
    figures_dir: Path,
) -> List[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    saved_paths: List[str] = []

    # 1. Fraud vs Legitimate Class Distribution
    counts = merged["isFraud"].value_counts().sort_index()
    legit_n = int(counts.get(0, 0))
    fraud_n = int(counts.get(1, 0))
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    bars = ax.bar(
        ["Legitimate (0)", "Fraud (1)"],
        [legit_n, fraud_n],
        color=["#2B6CB0", "#C53030"],
        width=0.55,
    )
    for bar, val in zip(bars, [legit_n, fraud_n]):
        pct = 100.0 * val / len(merged)
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + len(merged) * 0.015,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(legit_n, fraud_n) * 1.15)
    ax.set_ylabel("Transaction Count")
    ax.set_title("IEEE-CIS Class Distribution (train_transaction.csv)")
    p1 = figures_dir / "fraud_class_distribution.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(str(p1.relative_to(ROOT)).replace("\\", "/"))

    # 2. Transaction Amount Distribution (log1p + percentiles)
    legit_amt = np.log1p(merged.loc[merged["isFraud"] == 0, "TransactionAmt"].to_numpy())
    fraud_amt = np.log1p(merged.loc[merged["isFraud"] == 1, "TransactionAmt"].to_numpy())
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    bins = np.linspace(0, float(np.log1p(merged["TransactionAmt"].max())), 60)
    ax.hist(
        legit_amt,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#2B6CB0",
        label=f"Legitimate (median=${merged.loc[merged['isFraud']==0, 'TransactionAmt'].median():.2f})",
    )
    ax.hist(
        fraud_amt,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#C53030",
        label=f"Fraud (median=${merged.loc[merged['isFraud']==1, 'TransactionAmt'].median():.2f})",
    )
    ax.set_xlabel("log1p(TransactionAmt in USD)")
    ax.set_ylabel("Probability Density")
    ax.set_title("IEEE-CIS Transaction Amount Distribution (Fraud vs Legitimate)")
    ax.legend()
    p2 = figures_dir / "transaction_amount_distribution.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(str(p2.relative_to(ROOT)).replace("\\", "/"))

    # 3. Fraud Prevalence Over Time (Daily bins over TransactionDT)
    dt_days = np.floor((merged["TransactionDT"] - merged["TransactionDT"].min()) / 86400.0).astype(int)
    daily = (
        merged.assign(day_idx=dt_days)
        .groupby("day_idx")["isFraud"]
        .agg(tx_count="count", fraud_rate="mean")
        .reset_index()
    )
    t1_day = (split_audit["val_min_dt"] - merged["TransactionDT"].min()) / 86400.0
    t2_day = (split_audit["test_min_dt"] - merged["TransactionDT"].min()) / 86400.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True)
    ax1.bar(daily["day_idx"], daily["tx_count"], color="#4A5568", alpha=0.85, width=0.85)
    ax1.axvline(t1_day, color="#D69E2E", linestyle="--", linewidth=1.6, label="Train/Val Cut")
    ax1.axvline(t2_day, color="#805AD5", linestyle="--", linewidth=1.6, label="Val/Test Cut")
    ax1.set_ylabel("Daily Tx Count")
    ax1.set_title("IEEE-CIS Daily Transaction Volume & Fraud Prevalence Over Time")
    ax1.legend(loc="upper right")

    ax2.plot(daily["day_idx"], daily["fraud_rate"] * 100.0, color="#C53030", linewidth=1.3, label="Daily Fraud %")
    ax2.plot(
        daily["day_idx"],
        daily["fraud_rate"].rolling(7, min_periods=1).mean() * 100.0,
        color="#1A202C",
        linewidth=2.0,
        label="7-Day Rolling Mean %",
    )
    ax2.axvline(t1_day, color="#D69E2E", linestyle="--", linewidth=1.6)
    ax2.axvline(t2_day, color="#805AD5", linestyle="--", linewidth=1.6)
    ax2.set_xlabel("Relative Day Index (from min TransactionDT)")
    ax2.set_ylabel("Fraud Rate (%)")
    ax2.legend(loc="upper right")
    p3 = figures_dir / "fraud_prevalence_over_time.png"
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)
    saved_paths.append(str(p3.relative_to(ROOT)).replace("\\", "/"))

    # 4. Fraud Rate by ProductCD
    prod_df = (
        merged.groupby("ProductCD")["isFraud"]
        .agg(count="count", fraud_count="sum", fraud_rate="mean")
        .sort_values("count", ascending=False)
        .reset_index()
    )
    fig, ax1 = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(len(prod_df))
    bars = ax1.bar(x, prod_df["count"], width=0.5, color="#3182CE", alpha=0.75, label="Transaction Count")
    ax1.set_xticks(x)
    ax1.set_xticklabels(prod_df["ProductCD"])
    ax1.set_ylabel("Transaction Count", color="#2B6CB0")
    ax1.set_xlabel("ProductCD")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, prod_df["fraud_rate"] * 100.0, color="#C53030", marker="o", linewidth=2.2, label="Fraud Rate (%)")
    ax2.set_ylabel("Fraud Rate (%)", color="#C53030")
    for xi, r in zip(x, prod_df["fraud_rate"] * 100.0):
        ax2.text(xi, r + 0.45, f"{r:.2f}%", ha="center", va="bottom", color="#9B2C2C", fontsize=9, fontweight="bold")
    ax1.set_title("IEEE-CIS Volume and Fraud Rate by ProductCD")
    p4 = figures_dir / "fraud_rate_by_product_cd.png"
    fig.tight_layout()
    fig.savefig(p4)
    plt.close(fig)
    saved_paths.append(str(p4.relative_to(ROOT)).replace("\\", "/"))

    # 5. Missing Values Across Features (Group summary + Top 25)
    feature_cols = [c for c in merged_miss_rates.index if c not in ("isFraud", "TransactionID")]
    miss_pct = (merged_miss_rates[feature_cols] * 100.0).sort_values(ascending=False)
    top25 = miss_pct.head(25)[::-1]
    fig, (ax_hist, ax_top) = plt.subplots(1, 2, figsize=(12.0, 5.6), gridspec_kw={"width_ratios": [1.0, 1.35]})
    ax_hist.hist(miss_pct.values, bins=20, color="#4A5568", edgecolor="white")
    ax_hist.set_xlabel("Missingness (%)")
    ax_hist.set_ylabel("Number of Features")
    ax_hist.set_title(f"Missingness Across All {len(feature_cols)} Features")

    ax_top.barh(top25.index, top25.values, color="#DD6B20")
    ax_top.set_xlabel("Missingness (%)")
    ax_top.set_title("Top 25 Highest-Missingness Features")
    ax_top.set_xlim(0, 105)
    p5 = figures_dir / "missingness_by_feature.png"
    fig.tight_layout()
    fig.savefig(p5)
    plt.close(fig)
    saved_paths.append(str(p5.relative_to(ROOT)).replace("\\", "/"))

    # 6. Identity Join Coverage & Fraud Rate Comparison
    id_ids = set(id_df["TransactionID"])
    has_id = merged["TransactionID"].isin(id_ids)
    cov_stats = (
        merged.assign(has_identity=np.where(has_id, "Identity Matched", "No Identity Record"))
        .groupby("has_identity")["isFraud"]
        .agg(count="count", fraud_rate="mean")
        .reindex(["No Identity Record", "Identity Matched"])
        .reset_index()
    )
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.0, 4.4))
    bars_l = ax_l.bar(cov_stats["has_identity"], cov_stats["count"], color=["#718096", "#2F855A"], width=0.5)
    for b, cnt in zip(bars_l, cov_stats["count"]):
        ax_l.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + len(merged) * 0.015,
            f"{cnt:,}\n({100.0 * cnt / len(merged):.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax_l.set_ylim(0, len(merged) * 1.15)
    ax_l.set_ylabel("Transaction Count")
    ax_l.set_title("Identity Left-Join Coverage")

    bars_r = ax_r.bar(cov_stats["has_identity"], cov_stats["fraud_rate"] * 100.0, color=["#2B6CB0", "#C53030"], width=0.5)
    for b, fr in zip(bars_r, cov_stats["fraud_rate"] * 100.0):
        ax_r.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + 0.25,
            f"{fr:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax_r.set_ylim(0, max(cov_stats["fraud_rate"] * 100.0) * 1.25)
    ax_r.set_ylabel("Fraud Rate (%)")
    ax_r.set_title("Fraud Prevalence by Identity Presence")
    p6 = figures_dir / "identity_join_coverage.png"
    fig.tight_layout()
    fig.savefig(p6)
    plt.close(fig)
    saved_paths.append(str(p6.relative_to(ROOT)).replace("\\", "/"))

    # 7. Fraud Distribution Across Transaction Amount Bands
    bands_df = pd.DataFrame(_compute_amount_bands(merged))
    fig, ax1 = plt.subplots(figsize=(8.6, 4.7))
    xb = np.arange(len(bands_df))
    ax1.bar(xb, bands_df["count"], width=0.55, color="#3182CE", alpha=0.75, label="Transaction Count")
    ax1.set_xticks(xb)
    ax1.set_xticklabels(bands_df["band"], rotation=20, ha="right")
    ax1.set_ylabel("Transaction Count", color="#2B6CB0")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xb, bands_df["fraud_rate"] * 100.0, color="#C53030", marker="o", linewidth=2.2, label="Fraud Rate (%)")
    ax2.set_ylabel("Fraud Rate (%)", color="#C53030")
    for xi, r in zip(xb, bands_df["fraud_rate"] * 100.0):
        ax2.text(xi, r + 0.2, f"{r:.2f}%", ha="center", va="bottom", fontsize=8.5, color="#9B2C2C", fontweight="bold")
    ax1.set_title("IEEE-CIS Volume and Fraud Rate Across TransactionAmt Bands")
    p7 = figures_dir / "fraud_by_amount_band.png"
    fig.tight_layout()
    fig.savefig(p7)
    plt.close(fig)
    saved_paths.append(str(p7.relative_to(ROOT)).replace("\\", "/"))

    return saved_paths


def _read_csv_memory_safe(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Read CSV and record raw inferred dtypes while downcasting non-key float64 columns to float32."""
    df = pd.read_csv(path, low_memory=False)
    raw_dtypes = {c: str(df[c].dtype) for c in df.columns}
    keep_f64 = {"TransactionID", "TransactionDT", "TransactionAmt", "isFraud"}
    for col in df.columns:
        if col not in keep_f64 and df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)
    return df, raw_dtypes


def run_inspection(
    artifacts_dir: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    generate_plots: bool = True,
) -> Dict[str, Any]:
    """Execute full IEEE-CIS dataset verification, quality audit, split metadata, and EDA."""
    if artifacts_dir is None:
        artifacts_dir = ROOT / "artifacts" / "ieee_cis_v1"
    if figures_dir is None:
        figures_dir = ROOT / "docs" / "independent_data" / "figures" / "ieee_cis"

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    discovered = locate_ieee_cis_files()
    tx_path = discovered["required_paths"]["train_transaction.csv"]
    id_path = discovered["required_paths"]["train_identity.csv"]

    print(f"Located train_transaction.csv: {tx_path}")
    print(f"Located train_identity.csv:    {id_path}")

    file_records = {
        "train_transaction.csv": _file_record(tx_path, compute_hash=True),
        "train_identity.csv": _file_record(id_path, compute_hash=True),
    }
    optional_records = {
        name: _file_record(path, compute_hash=True)
        for name, path in discovered["optional_paths"].items()
    }

    tx_df, tx_raw_dtypes = _read_csv_memory_safe(tx_path)
    id_df, id_raw_dtypes = _read_csv_memory_safe(id_path)

    # Validate tables and left-join using core columns for sorting/EDA to keep memory low
    validation_summary = validate_ieee_cis_tables(tx_df, id_df)
    tx_cols_list = list(tx_df.columns)
    id_cols_list = list(id_df.columns)

    # Missingness on full raw tables + merged view computed without copying 434 cols in sort_values
    tx_missing = _compute_missing_summary(tx_df)
    id_missing = _compute_missing_summary(id_df)

    # Exact duplicate row checks
    tx_exact_dups = int(tx_df.duplicated().sum())
    tx_feature_dups_excl_id = int(tx_df.drop(columns=["TransactionID"]).duplicated().sum())
    tx_feature_dups_excl_id_dt = int(
        tx_df.drop(columns=["TransactionID", "TransactionDT"]).duplicated().sum()
    )
    id_exact_dups = int(id_df.duplicated().sum())

    # Combined missingness after left-join (transaction cols keep tx_missing; identity cols unjoined rows are NaN)
    tx_ids = set(tx_df["TransactionID"])
    id_ids = set(id_df["TransactionID"])
    matched_id_count = int(len(tx_ids & id_ids))
    unmatched_identity_records = int(len(id_ids - tx_ids))
    tx_without_identity = int(len(tx_ids - id_ids))

    # Compute exact merged missingness for identity columns over all transaction rows
    id_joined_cols = tx_df[["TransactionID"]].merge(id_df, on="TransactionID", how="left")
    merged_miss_counts: Dict[str, int] = {}
    for c in tx_cols_list:
        merged_miss_counts[c] = tx_missing["per_column"][c]["missing_count"]
    for c in id_cols_list:
        if c != "TransactionID":
            merged_miss_counts[c] = int(id_joined_cols[c].isna().sum())
    del id_joined_cols

    n_merged_rows = int(len(tx_df))
    n_merged_cols = int(len(tx_cols_list) + len(id_cols_list) - 1)
    miss_series = pd.Series(merged_miss_counts)
    miss_rates = miss_series / max(n_merged_rows, 1)
    merged_missing_overview = {
        "total_columns": n_merged_cols,
        "columns_zero_missing": int((miss_series == 0).sum()),
        "columns_gt_50pct_missing": int((miss_rates > 0.50).sum()),
        "columns_gt_80pct_missing": int((miss_rates > 0.80).sum()),
        "columns_gt_90pct_missing": int((miss_rates > 0.90).sum()),
        "overall_cell_missing_rate": float(miss_series.sum() / max(n_merged_rows * n_merged_cols, 1)),
        "top_25_missing_columns": [
            {
                "column": col,
                "missing_count": int(miss_series[col]),
                "missing_rate": float(miss_rates[col]),
            }
            for col in miss_rates.sort_values(ascending=False).head(25).index
        ],
    }

    # Build lightweight merged DataFrame for EDA, plotting, and chronological split audit
    core_tx_cols = [
        "TransactionID", "TransactionDT", "TransactionAmt", "ProductCD",
        "card1", "card2", "card4", "card6", "addr1", "addr2",
        "P_emaildomain", "R_emaildomain", "isFraud",
    ]
    core_id_cols = ["TransactionID", "DeviceType", "DeviceInfo"]
    tx_core = tx_df[[c for c in core_tx_cols if c in tx_df.columns]].copy()
    id_core = id_df[[c for c in core_id_cols if c in id_df.columns]].copy()
    tx_id_min = int(tx_df["TransactionID"].min())
    tx_id_max = int(tx_df["TransactionID"].max())
    tx_is_mono_dt = bool(tx_df["TransactionDT"].is_monotonic_increasing)
    tx_id_unique = bool(tx_df["TransactionID"].is_unique)
    id_id_unique = bool(id_df["TransactionID"].is_unique)
    tx_dup_id_cnt = int(tx_df["TransactionID"].duplicated().sum())
    id_dup_id_cnt = int(id_df["TransactionID"].duplicated().sum())
    tx_miss_target = int(tx_df["isFraud"].isna().sum())
    tx_miss_dt = int(tx_df["TransactionDT"].isna().sum())
    tx_miss_amt = int(tx_df["TransactionAmt"].isna().sum())

    # Free heavy 434-column DataFrames before sorting/plotting
    del tx_df
    merged = merge_ieee_cis_tables(tx_core, id_core)
    assert len(merged) == n_merged_rows, "Left join altered transaction row count!"
    del tx_core, id_core

    # ProductCD breakdown
    prod_breakdown = []
    for prod, grp in merged.groupby("ProductCD", dropna=False):
        cnt = int(len(grp))
        fr = int(grp["isFraud"].sum())
        prod_breakdown.append(
            {
                "ProductCD": str(prod),
                "count": cnt,
                "share": float(cnt / len(merged)),
                "fraud_count": fr,
                "legit_count": cnt - fr,
                "fraud_rate": float(fr / cnt),
            }
        )
    prod_breakdown.sort(key=lambda r: r["count"], reverse=True)

    # TransactionAmt distribution
    amt = merged["TransactionAmt"].astype(np.float64)
    amt_legit = merged.loc[merged["isFraud"] == 0, "TransactionAmt"].astype(np.float64)
    amt_fraud = merged.loc[merged["isFraud"] == 1, "TransactionAmt"].astype(np.float64)
    quantiles = [0.01, 0.05, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    amt_stats = {
        "min": float(amt.min()),
        "max": float(amt.max()),
        "mean": float(amt.mean()),
        "std": float(amt.std()),
        "median": float(amt.median()),
        "negative_count": int((amt < 0).sum()),
        "zero_count": int((amt == 0).sum()),
        "quantiles": {f"p{int(q * 1000) / 10:g}": float(amt.quantile(q)) for q in quantiles},
        "legit_mean": float(amt_legit.mean()),
        "legit_median": float(amt_legit.median()),
        "legit_p95": float(amt_legit.quantile(0.95)),
        "fraud_mean": float(amt_fraud.mean()),
        "fraud_median": float(amt_fraud.median()),
        "fraud_p95": float(amt_fraud.quantile(0.95)),
        "amount_bands": _compute_amount_bands(merged),
    }

    # DeviceType & Identity presence fraud breakdown
    has_id_mask = merged["TransactionID"].isin(id_ids)
    identity_fraud_stats = {
        "matched_transactions": matched_id_count,
        "unmatched_transactions": tx_without_identity,
        "unmatched_identity_records": unmatched_identity_records,
        "identity_join_coverage": float(matched_id_count / n_merged_rows),
        "fraud_rate_with_identity": float(merged.loc[has_id_mask, "isFraud"].mean()),
        "fraud_count_with_identity": int(merged.loc[has_id_mask, "isFraud"].sum()),
        "fraud_rate_without_identity": float(merged.loc[~has_id_mask, "isFraud"].mean()),
        "fraud_count_without_identity": int(merged.loc[~has_id_mask, "isFraud"].sum()),
        "device_type_breakdown": [
            {
                "DeviceType": "MISSING" if pd.isna(dt) else str(dt),
                "count": int(len(g)),
                "share": float(len(g) / len(merged)),
                "fraud_count": int(g["isFraud"].sum()),
                "fraud_rate": float(g["isFraud"].mean()),
            }
            for dt, g in merged.groupby("DeviceType", dropna=False)
        ],
    }

    # Key domain attributes (card4, card6, P_emaildomain, R_emaildomain, addr1/addr2)
    key_attributes_summary = {
        "card4_breakdown": [
            {
                "card4": "MISSING" if pd.isna(k) else str(k),
                "count": int(len(g)),
                "fraud_count": int(g["isFraud"].sum()),
                "fraud_rate": float(g["isFraud"].mean()),
            }
            for k, g in merged.groupby("card4", dropna=False)
        ],
        "card6_breakdown": [
            {
                "card6": "MISSING" if pd.isna(k) else str(k),
                "count": int(len(g)),
                "fraud_count": int(g["isFraud"].sum()),
                "fraud_rate": float(g["isFraud"].mean()),
            }
            for k, g in merged.groupby("card6", dropna=False)
        ],
        "P_emaildomain_missing_rate": float(merged["P_emaildomain"].isna().mean()),
        "P_emaildomain_nunique": int(merged["P_emaildomain"].nunique(dropna=True)),
        "P_emaildomain_top10": [
            {
                "domain": "MISSING" if pd.isna(k) else str(k),
                "count": int(len(g)),
                "fraud_rate": float(g["isFraud"].mean()),
            }
            for k, g in merged.groupby("P_emaildomain", dropna=False)
        ],
        "R_emaildomain_missing_rate": float(merged["R_emaildomain"].isna().mean()),
        "R_emaildomain_nunique": int(merged["R_emaildomain"].nunique(dropna=True)),
        "addr1_missing_rate": float(merged["addr1"].isna().mean()),
        "addr1_nunique": int(merged["addr1"].nunique(dropna=True)),
        "addr2_missing_rate": float(merged["addr2"].isna().mean()),
        "addr2_mode": float(merged["addr2"].mode().iloc[0]),
        "addr2_mode_share_of_non_null": float(
            (merged["addr2"].dropna() == merged["addr2"].mode().iloc[0]).mean()
        ),
        "DeviceInfo_nunique": int(merged["DeviceInfo"].nunique(dropna=True)),
    }
    key_attributes_summary["P_emaildomain_top10"].sort(key=lambda r: r["count"], reverse=True)
    key_attributes_summary["P_emaildomain_top10"] = key_attributes_summary["P_emaildomain_top10"][:10]

    # Chronological split proposal & entity overlap audit
    train_df, val_df, test_df, split_audit = split_chronological_with_entity_audit(
        merged, train_frac=0.70, val_frac=0.15
    )
    all_proxies = build_entity_proxy(merged)
    unlinked_count = int(all_proxies.str.startswith("__UNLINKED__").sum())
    unique_entities = int(all_proxies.nunique())

    # Train-only addr2 mode check
    train_addr2_mode = float(train_df["addr2"].dropna().mode().iloc[0])

    # Daily fraud trend summary
    dt_days = np.floor((merged["TransactionDT"] - merged["TransactionDT"].min()) / 86400.0).astype(int)
    daily_stats = merged.assign(day=dt_days).groupby("day")["isFraud"].agg(["count", "mean"])

    generated_plots: List[str] = []
    if generate_plots:
        generated_plots = _generate_eda_plots(merged, id_df, split_audit, miss_rates, figures_dir)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    dataset_metadata = {
        "phase": "Detexa Phase 5: IEEE-CIS Dataset Inspection & Preparation",
        "generated_utc": now_utc,
        "source_directory": str(discovered["base_dir"].relative_to(ROOT)).replace("\\", "/"),
        "raw_files_unmodified": True,
        "live_backend_modified": False,
        "canonical_schema_modified": False,
        "paysim_artifacts_modified": False,
        "required_training_files": file_records,
        "excluded_competition_files": optional_records,
        "excluded_competition_files_reason": (
            "Competition test_transaction.csv, test_identity.csv, and sample_submission.csv "
            "lack ground-truth isFraud labels and are strictly excluded from supervised training/evaluation."
        ),
        "tables": {
            "train_transaction": {
                "rows": n_merged_rows,
                "columns": len(tx_cols_list),
                "column_names": tx_cols_list,
                "dtypes": tx_raw_dtypes,
                "transaction_id_unique": tx_id_unique,
                "transaction_id_min": tx_id_min,
                "transaction_id_max": tx_id_max,
            },
            "train_identity": {
                "rows": int(len(id_df)),
                "columns": len(id_cols_list),
                "column_names": id_cols_list,
                "dtypes": id_raw_dtypes,
                "transaction_id_unique": id_id_unique,
            },
            "merged_left_join": {
                "join_key": "TransactionID",
                "join_type": "left (train_transaction -> train_identity, validate=one_to_one)",
                "rows": int(len(merged)),
                "columns": n_merged_cols,
                "row_count_preserved": bool(len(merged) == n_merged_rows),
            },
        },
        "target_summary": {
            "target_column": "isFraud",
            "total_transactions": int(len(merged)),
            "fraud_count": validation_summary["fraud_count"],
            "legitimate_count": validation_summary["legit_count"],
            "fraud_prevalence": validation_summary["fraud_prevalence"],
            "fraud_percentage": round(validation_summary["fraud_prevalence"] * 100.0, 4),
        },
        "temporal_summary": {
            "timestamp_column": "TransactionDT",
            "dt_min_seconds": validation_summary["dt_min_seconds"],
            "dt_max_seconds": validation_summary["dt_max_seconds"],
            "time_span_seconds": float(
                validation_summary["dt_max_seconds"] - validation_summary["dt_min_seconds"]
            ),
            "time_span_days": validation_summary["time_span_days"],
            "is_monotonic_in_raw_csv": tx_is_mono_dt,
            "duplicate_dt_rate": validation_summary["duplicate_dt_rate"],
        },
    }

    data_quality_metrics = {
        "generated_utc": now_utc,
        "transaction_integrity": {
            "total_rows": n_merged_rows,
            "duplicate_transaction_id_count": tx_dup_id_cnt,
            "exact_duplicate_rows": tx_exact_dups,
            "duplicate_rows_excluding_transaction_id": tx_feature_dups_excl_id,
            "duplicate_rows_excluding_id_and_dt": tx_feature_dups_excl_id_dt,
            "missing_target_count": tx_miss_target,
            "missing_dt_count": tx_miss_dt,
            "missing_amt_count": tx_miss_amt,
            "negative_amt_count": amt_stats["negative_count"],
            "zero_amt_count": amt_stats["zero_count"],
        },
        "identity_integrity": {
            "total_rows": int(len(id_df)),
            "duplicate_transaction_id_count": id_dup_id_cnt,
            "exact_duplicate_rows": id_exact_dups,
            **identity_fraud_stats,
        },
        "missingness_overview": {
            "train_transaction": {k: v for k, v in tx_missing.items() if k != "per_column"},
            "train_identity": {k: v for k, v in id_missing.items() if k != "per_column"},
            "merged_combined": merged_missing_overview,
        },
        "transaction_amount_distribution": amt_stats,
        "product_cd_distribution": prod_breakdown,
        "key_attributes_summary": key_attributes_summary,
        "daily_temporal_summary": {
            "num_days": int(len(daily_stats)),
            "min_daily_tx": int(daily_stats["count"].min()),
            "max_daily_tx": int(daily_stats["count"].max()),
            "median_daily_tx": float(daily_stats["count"].median()),
            "min_daily_fraud_rate": float(daily_stats["mean"].min()),
            "max_daily_fraud_rate": float(daily_stats["mean"].max()),
            "median_daily_fraud_rate": float(daily_stats["mean"].median()),
        },
        "generated_eda_figures": generated_plots,
    }

    split_metadata = {
        "generated_utc": now_utc,
        "split_policy": "Strict chronological non-overlapping split (70% Train / 15% Val / 15% Test)",
        "sort_order": ["TransactionDT", "TransactionID"],
        "same_second_boundary_enforced": True,
        "train_max_lt_val_min": bool(split_audit["train_max_dt"] < split_audit["val_min_dt"]),
        "val_max_lt_test_min": bool(split_audit["val_max_dt"] < split_audit["test_min_dt"]),
        "splits": {
            "train": {
                "rows": split_audit["train_rows"],
                "share": float(split_audit["train_rows"] / len(merged)),
                "fraud_count": split_audit["train_fraud"],
                "legit_count": split_audit["train_rows"] - split_audit["train_fraud"],
                "fraud_prevalence": split_audit["train_prevalence"],
                "dt_min": float(train_df["TransactionDT"].min()),
                "dt_max": split_audit["train_max_dt"],
                "relative_day_start": 0.0,
                "relative_day_end": float(
                    (split_audit["train_max_dt"] - validation_summary["dt_min_seconds"]) / 86400.0
                ),
            },
            "validation": {
                "rows": split_audit["val_rows"],
                "share": float(split_audit["val_rows"] / len(merged)),
                "fraud_count": split_audit["val_fraud"],
                "legit_count": split_audit["val_rows"] - split_audit["val_fraud"],
                "fraud_prevalence": split_audit["val_prevalence"],
                "dt_min": split_audit["val_min_dt"],
                "dt_max": split_audit["val_max_dt"],
                "relative_day_start": float(
                    (split_audit["val_min_dt"] - validation_summary["dt_min_seconds"]) / 86400.0
                ),
                "relative_day_end": float(
                    (split_audit["val_max_dt"] - validation_summary["dt_min_seconds"]) / 86400.0
                ),
            },
            "test": {
                "rows": split_audit["test_rows"],
                "share": float(split_audit["test_rows"] / len(merged)),
                "fraud_count": split_audit["test_fraud"],
                "legit_count": split_audit["test_rows"] - split_audit["test_fraud"],
                "fraud_prevalence": split_audit["test_prevalence"],
                "dt_min": split_audit["test_min_dt"],
                "dt_max": float(test_df["TransactionDT"].max()),
                "relative_day_start": float(
                    (split_audit["test_min_dt"] - validation_summary["dt_min_seconds"]) / 86400.0
                ),
                "relative_day_end": float(
                    (float(test_df["TransactionDT"].max()) - validation_summary["dt_min_seconds"]) / 86400.0
                ),
            },
        },
        "entity_proxy_audit": {
            "entity_proxy_definition": "card1|card2|addr1|P_emaildomain (isolated __UNLINKED__<TransactionID> when all 4 missing)",
            "unique_entity_proxies_total": unique_entities,
            "unlinked_cold_start_rows": unlinked_count,
            "unlinked_cold_start_rate": float(unlinked_count / len(merged)),
            "val_entity_overlap_with_train_rate": split_audit["val_entity_overlap_with_train_rate"],
            "test_entity_overlap_with_train_val_rate": split_audit["test_entity_overlap_with_train_val_rate"],
            "train_only_addr2_mode": train_addr2_mode,
            "entity_leakage_warning": split_audit["entity_leakage_warning"],
        },
    }

    with open(artifacts_dir / "dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(dataset_metadata, f, indent=2)
    with open(artifacts_dir / "data_quality_metrics.json", "w", encoding="utf-8") as f:
        json.dump(data_quality_metrics, f, indent=2)
    with open(artifacts_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(split_metadata, f, indent=2)

    return {
        "dataset_metadata": dataset_metadata,
        "data_quality_metrics": data_quality_metrics,
        "split_metadata": split_metadata,
    }


if __name__ == "__main__":
    result = run_inspection(generate_plots=True)
    meta = result["dataset_metadata"]
    dq = result["data_quality_metrics"]
    sp = result["split_metadata"]
    print(f"Transactions: {meta['target_summary']['total_transactions']:,}")
    print(f"Fraud:        {meta['target_summary']['fraud_count']:,} ({meta['target_summary']['fraud_percentage']}%)")
    print(f"Identity cov: {dq['identity_integrity']['identity_join_coverage'] * 100:.2f}%")
    print(f"Merged cols:  {meta['tables']['merged_left_join']['columns']}")
    print(f"Plots saved:  {len(dq['generated_eda_figures'])}")
    print(f"Train/Val/Test rows: {sp['splits']['train']['rows']} / {sp['splits']['validation']['rows']} / {sp['splits']['test']['rows']}")
