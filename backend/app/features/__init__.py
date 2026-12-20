"""
app/features/__init__.py
─────────────────────────────────────────────────────────────────────────────
Unified Fraud Feature Building Layer for Detexa Platform.
"""

from app.features.builder import UnifiedFraudFeatureBuilder
from app.features.models import UnifiedFeatureVector
from app.features.schema import (
    CANONICAL_FEATURE_DEFINITIONS,
    CANONICAL_FEATURE_NAMES,
    FEATURE_DEFAULT_MAP,
    FEATURE_SCHEMA_VERSION,
    FeatureDefinition,
    FeatureGroup,
    TOTAL_FEATURE_COUNT,
)
from app.features.shared_features import (
    CAUSAL_VELOCITY_COLUMNS,
    COLD_START_AVG_AMOUNT,
    COLD_START_COUNT,
    COLD_START_SECONDS_SINCE_LAST,
    COLD_START_TIME_SINCE_LAST_HOURS,
    build_runtime_causal_features,
    build_streaming_payload_from_event,
    compute_causal_card_velocity_df,
    validate_feature_alignment,
)

__all__ = [
    "CAUSAL_VELOCITY_COLUMNS",
    "CANONICAL_FEATURE_DEFINITIONS",
    "CANONICAL_FEATURE_NAMES",
    "COLD_START_AVG_AMOUNT",
    "COLD_START_COUNT",
    "COLD_START_SECONDS_SINCE_LAST",
    "COLD_START_TIME_SINCE_LAST_HOURS",
    "FEATURE_DEFAULT_MAP",
    "FEATURE_SCHEMA_VERSION",
    "FeatureDefinition",
    "FeatureGroup",
    "TOTAL_FEATURE_COUNT",
    "UnifiedFeatureVector",
    "UnifiedFraudFeatureBuilder",
    "build_runtime_causal_features",
    "build_streaming_payload_from_event",
    "compute_causal_card_velocity_df",
    "validate_feature_alignment",
]
