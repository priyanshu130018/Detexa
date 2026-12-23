"""Resolve an immutable banking model release at process startup."""
import json
from pathlib import Path
import re

ARTIFACTS = (
    "banking_fraud_pipeline.pkl",
    "ieee_cis_isolation_forest.joblib",
    "banking_fraud_pipeline_metadata.json",
    "feature_metadata.json",
    "evaluation_results.json",
    "drift_baseline.json",
)


def release_directory(root: Path, name: str) -> Path:
    if name == "original":
        return root
    if not re.fullmatch(r"[a-f0-9]{32}", name):
        raise ValueError("Invalid model release identifier")
    return root / ".releases" / name


def validate_bundle(directory: Path) -> dict:
    for name in ARTIFACTS:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Incomplete release: {name}")
    model, features, report, drift = [
        json.loads((directory / name).read_text(encoding="utf-8")) for name in ARTIFACTS[2:]
    ]
    for document, keys in (
        (model, ("model_version", "expected_feature_names", "optimal_threshold")),
        (features, ("version", "feature_names")),
        (report, ("model_version", "optimal_threshold")),
        (drift, ("model_version",)),
    ):
        if not isinstance(document, dict) or not all(key in document for key in keys):
            raise ValueError("Missing release metadata")
    version = model["model_version"]
    if not version or not version == features["version"] == report["model_version"] == drift["model_version"]:
        raise ValueError("Mixed model versions")
    if not features["feature_names"] or features["feature_names"] != model["expected_feature_names"]:
        raise ValueError("Inconsistent feature order")
    if not 0 <= report["optimal_threshold"] <= 1 or report["optimal_threshold"] != model["optimal_threshold"]:
        raise ValueError("Inconsistent decision threshold")
    return report


def active_directory(root: Path) -> Path:
    pointer = root / ".releases" / "active.json"
    if not pointer.exists():
        return root
    directory = release_directory(root, json.loads(pointer.read_text(encoding="utf-8"))["active"])
    validate_bundle(directory)
    return directory
