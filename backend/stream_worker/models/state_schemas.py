"""
stream_worker/models/state_schemas.py
─────────────────────────────────────────────────────────────────────────────
Data models and state structures for Kafka + Redis stateful stream processing.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid

from app.features.shared_features import COLD_START_AVG_AMOUNT, COLD_START_SECONDS_SINCE_LAST


@dataclass
class TransactionRecord:
    timestamp: float
    amount: float
    merchant: str
    category: str
    country: str
    device_fingerprint: Optional[str]
    ip_address: Optional[str]
    is_failed: bool = False
    customer_id: Optional[str] = None


@dataclass
class WindowMetrics:
    """
    Extracted streaming window features for ML inference and rule evaluation.
    """
    # 1. Velocity & Count Features
    velocity_1m: int = 1
    velocity_5m: int = 1
    velocity_15m: int = 1
    velocity_1h: int = 1
    velocity_24h: int = 1

    # 2. Monetary Features
    rolling_amount_1h: float = 0.0
    avg_amount_1h: float = 0.0
    max_amount_1h: float = 0.0
    rolling_amount_24h: float = 0.0
    avg_amount_24h: float = 0.0
    amount_deviation_ratio: float = 1.0  # current amount / avg_amount_1h

    # 3. Failed Transaction Tracking
    failed_txn_count_5m: int = 0
    failed_txn_count_1h: int = 0

    # 4. Behavioral & Device State
    distinct_devices_15m: int = 1
    device_changed: bool = False
    distinct_ips_15m: int = 1
    ip_changed: bool = False
    distinct_merchants_1h: int = 1
    distinct_categories_1h: int = 1

    # 5. Unusual Timing Metrics
    is_unusual_hour: bool = False  # Diurnal off-peak hours (02:00 - 05:00)
    hour_of_day: float = 12.0
    sin_hour: float = 0.0
    cos_hour: float = 0.0
    seconds_since_last_txn: float = COLD_START_SECONDS_SINCE_LAST

    # 6. Lifetime & Unclamped Causal Priors (Zero Training-Serving Skew)
    prior_txn_count: int = 0
    prior_avg_amount: float = COLD_START_AVG_AMOUNT
    prior_v1m: Optional[int] = None
    prior_v5m: Optional[int] = None
    prior_v15m: Optional[int] = None
    prior_v1h: Optional[int] = None
    prior_v24h: Optional[int] = None
    prior_avg_1h: Optional[float] = None
    prior_avg_24h: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        # All window fields are scalars. Avoid recursive dataclass traversal per payment.
        return vars(self).copy()

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "WindowMetrics":
        if not data:
            return cls()
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class UserStreamState:
    """
    State stored in Kafka + Redis Stream Worker Keyed State (ValueState / ListState) per user/card.
    """
    user_key: str
    total_txns_seen: int = 0
    total_amount_seen: float = 0.0
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    last_txn_amount: float = 0.0
    recent_transactions: List[Dict[str, Any]] = field(default_factory=list)
    recent_devices: List[str] = field(default_factory=list)
    recent_ips: List[str] = field(default_factory=list)
    recent_countries: List[str] = field(default_factory=list)
    failed_attempts: List[float] = field(default_factory=list)


@dataclass
class StreamEnrichedEvent:
    """
    Enriched event ready for fraud scoring and decisioning, carrying
    full Indian Banking transaction context and sliding window telemetry.
    """
    event_id: str
    idempotency_key: str
    transaction_ref: str
    amount: float
    currency: str = "INR"
    merchant: str = "Online Merchant"
    category: str = "Retail"
    country: str = "IN"
    user_id: Optional[str] = None
    customer_id: Optional[str] = None
    device_fingerprint: Optional[str] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None

    # Indian Banking Transaction Attributes (matching PostgreSQL schema + synthetic display fields)
    transaction_amount: Optional[float] = None
    account_type: Optional[str] = None
    transaction_type: Optional[str] = None
    payment_mode: Optional[str] = None
    city: Optional[str] = None
    vpa: Optional[str] = None
    transaction_direction: Optional[str] = None
    account_balance: Optional[float] = None
    merchant_category: Optional[str] = None
    state: Optional[str] = None
    credit_score: Optional[int] = None
    has_loan: Optional[int] = None
    loan_type: Optional[str] = None
    emi_amount: Optional[float] = None
    transaction_status: Optional[str] = None
    channel: Optional[str] = None
    kyc_status: Optional[str] = None
    transaction_hour: Optional[int] = None
    transaction_date: Optional[str] = None
    transaction_time: Optional[str] = None

    # Window Aggregation & Metadata
    window_metrics: WindowMetrics = field(default_factory=WindowMetrics)
    ingestion_ts: float = field(default_factory=lambda: datetime.now(timezone.utc).timestamp())
    ieee_features: Dict[str, Any] = field(default_factory=dict)

    # Deprecated legacy compatibility (empty default; avoids breaking legacy callers expecting .pca_features)
    pca_features: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize dataclass to clean dictionary including nested window metrics."""
        res = asdict(self)
        if isinstance(self.window_metrics, WindowMetrics):
            res["window_metrics"] = self.window_metrics.to_dict()
        return res

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamEnrichedEvent":
        """Deserialize dictionary to StreamEnrichedEvent, restoring WindowMetrics."""
        d = dict(data)
        wm_data = d.pop("window_metrics", None)
        wm = WindowMetrics.from_dict(wm_data) if isinstance(wm_data, dict) else (wm_data or WindowMetrics())
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        filtered["window_metrics"] = wm
        return cls(**filtered)
