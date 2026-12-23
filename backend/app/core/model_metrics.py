"""
app/core/model_metrics.py
─────────────────────────────────────────────────────────────────────────────
Single authoritative loader for saved model evaluation metrics & feature
metadata (`evaluation_results.json` and `feature_metadata.json`).
Eliminates hardcoded placeholder metrics across services, seed scripts, and APIs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.config import settings
from app.core.logging import logger


def _locate_saved_artifact(filename: str) -> Optional[Path]:
    candidates = [
        Path(settings.model_path) / filename,
        Path(__file__).resolve().parents[1] / "ml" / "saved" / filename,
        Path("app/ml/saved") / filename,
        Path("backend/app/ml/saved") / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_evaluation_results() -> Dict[str, Any]:
    """Load `evaluation_results.json` produced by the IEEE-CIS training pipeline."""
    path = _locate_saved_artifact("evaluation_results.json")
    if path is None:
        logger.warning("evaluation_results.json not found in saved artifacts directory.")
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Failed to parse evaluation_results.json ({path}): {exc}")
        return {}
