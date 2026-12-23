"""
scripts/train_banking_fraud_model.py
─────────────────────────────────────────────────────────────────────────────
Single-source Kaggle IEEE-CIS training script for Detexa Fraud Detection.

Pipeline:
1. Load Kaggle IEEE-CIS (train_transaction.csv + train_identity.csv left join
   on TransactionID), sorted chronologically by (TransactionDT, TransactionID).
2. Time-based split by TransactionDT (70% Train / 15% Validation / 15% Test),
   splitting Validation chronologically into Val-Early (early stopping) and
   Val-Late (decision threshold tuning).
3. Compute strictly causal (< TransactionDT) per-card sliding-window velocity
   features (1m / 5m / 15m / 1h / 24h) matching Redis runtime features.
4. Fit IeeeCisDataPreprocessor strictly on Train (frequency + 5-fold OOF
   smoothed target encoding + ordinal categorical vocabularies).
5. Train XGBoost (early stopping on Val-Early) + Isolation Forest (fitted on
   legitimate train rows only, calibrated min-max on Train).
6. Tune F1 threshold on Val-Late only, then evaluate ONCE on held-out Test for
   both XGBoost-only and the 0.8 / 0.2 XGBoost + Isolation Forest blend.
7. Save pipeline, Isolation Forest artifact, metadata JSONs, and
   evaluation_results.json under backend/app/ml/saved.
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, Optional

import pandas as pd

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ml.pipelines.data_preprocessor import (
    IeeeCisDatasetLoader,
    compute_causal_card_velocity,
    split_by_transaction_dt,
)
from app.ml.pipelines.training_pipeline import IeeeCisTrainingPipeline


def _print_split_table(report: Dict[str, Any]) -> None:
    counts = report["row_counts"]
    frauds = report["fraud_counts"]
    rates = report["fraud_rates"]
    ranges = report["date_ranges"]

    print("\n[Dataset & Chronological Splits]")
    print(f"  Source:   {report['dataset']}")
    print(f"  Strategy: {report['split_strategy']}")
    print(f"  Features: {report['feature_count']}")
    print(f"  Overall:  {counts['total']:,} rows | {frauds['overall']:,} fraud ({rates['overall']:.4%}) | {ranges['overall']}")
    print(f"  Train:    {counts['train']:,} rows ({counts['train_legit_for_if']:,} legit for IF) | {frauds['train']:,} fraud ({rates['train']:.4%}) | {ranges['train']}")
    print(f"  Val:      {counts['validation']:,} rows [early={counts['val_early']:,}, late={counts['val_late']:,}] | {frauds['validation']:,} fraud ({rates['validation']:.4%}) | {ranges['validation']}")
    print(f"  Test:     {counts['test']:,} rows | {frauds['test']:,} fraud ({rates['test']:.4%}) | {ranges['test']}")


def _print_model_block(title: str, metrics: Dict[str, Any]) -> None:
    cm = metrics["confusion_matrix_dict"]
    print(f"\n[{title} — Held-Out Test]")
    print(f"  ROC-AUC:          {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:           {metrics['pr_auc']:.4f}")
    print(f"  Val Threshold:    {metrics['threshold']:.6f}")
    print(f"  Precision:        {metrics['precision']:.4f}")
    print(f"  Recall:           {metrics['recall']:.4f}")
    print(f"  F1 Score:         {metrics['f1']:.4f}")
    print(f"  Specificity:      {metrics['specificity']:.4f} (FPR={metrics['fpr']:.4f}, FNR={metrics['fnr']:.4f})")
    print(f"  Confusion Matrix: TN={cm['tn']:,} | FP={cm['fp']:,} | FN={cm['fn']:,} | TP={cm['tp']:,}")


def train_banking_model(
    data_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    model_version: str = "3.0.0-ieee-cis",
    random_state: int = 42,
    blend_xgb_weight: float = 0.8,
    blend_if_weight: float = 0.2,
) -> Dict[str, Any]:
    resolved_output_dir = Path(output_dir) if output_dir else (BACKEND_DIR / "app" / "ml" / "saved")

    print("=" * 80)
    print(f"DETEXA IEEE-CIS FRAUD TRAINING PIPELINE v{model_version}")
    print("Split: TransactionDT 70% Train / 15% Val (early/late) / 15% Held-out Test")
    print("=" * 80)

    # 1. Load IEEE-CIS merged transaction + identity dataset
    df = IeeeCisDatasetLoader.load_dataset(data_dir=data_dir)

    # 2. Chronological TransactionDT split
    splits = split_by_transaction_dt(df)

    # 3. Strictly causal per-card sliding-window velocity features
    print("\nComputing causal per-card sliding-window velocity features (< TransactionDT)...")
    vel_df = compute_causal_card_velocity(df)
    overlap = [c for c in vel_df.columns if c in df.columns]
    if overlap:
        df = df.drop(columns=overlap)
    df = pd.concat([df, vel_df], axis=1)

    # 4. Train XGBoost + Isolation Forest blend & evaluate on held-out Test
    trainer = IeeeCisTrainingPipeline(
        output_dir=str(resolved_output_dir),
        model_version=model_version,
        random_state=random_state,
        blend_xgb_weight=blend_xgb_weight,
        blend_if_weight=blend_if_weight,
    )
    _, report = trainer.train_and_evaluate(df, splits)
    saved = trainer.save_artifacts()

    # 5. Print verified results
    _print_split_table(report)
    _print_model_block("XGBoost-Only", report["xgboost_only"])
    _print_model_block("XGBoost + Isolation Forest (0.8 / 0.2 Blend)", report["xgb_if_blend_80_20"])

    if_only = report["isolation_forest_only"]
    cmp_info = report["blend_comparison"]
    print("\n[Isolation Forest Standalone — Legit Train Fit Only]")
    print(f"  Test ROC-AUC:     {if_only['test_roc_auc']:.4f}")
    print(f"  Test PR-AUC:      {if_only['test_pr_auc']:.4f}")
    print(f"  Train Score Min:  {if_only['train_min_raw_score']:.6f}")
    print(f"  Train Score Max:  {if_only['train_max_raw_score']:.6f}")

    print("\n[Blend vs XGBoost-Only Comparison (Held-Out Test)]")
    print(f"  ROC-AUC Delta:    {cmp_info['roc_auc_delta']:+.4f} (helps={cmp_info['blend_helps_roc_auc']})")
    print(f"  PR-AUC Delta:     {cmp_info['pr_auc_delta']:+.4f} (helps={cmp_info['blend_helps_pr_auc']})")
    print(f"  F1 Delta:         {cmp_info['f1_delta']:+.4f} (helps={cmp_info['blend_helps_f1']})")
    print(f"  Recommended Mode: {report['recommended_model']}")

    print("\n[Saved Artifacts]")
    for k, v in saved.items():
        print(f"  {k}: {v}")
    print("=" * 80)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Detexa IEEE-CIS Fraud Model")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory containing train_transaction.csv and train_identity.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Artifact output directory (defaults to backend/app/ml/saved)",
    )
    args = parser.parse_args()
    train_banking_model(data_dir=args.data_dir, output_dir=args.output_dir)
