"""
app/features/builder.py
─────────────────────────────────────────────────────────────────────────────
Unified Fraud Feature Builder for Detexa Platform.
Delegates all IEEE-CIS monetary, temporal, causal prior-history, and
sliding-window feature calculations to `app.features.shared_features` so
offline training and online/streaming inference share one implementation.
"""

from datetime import datetime, timezone
import time
from typing import Any, Dict, List, Optional, Union
import numpy as np

from app.feature_store.models import HotFeatureVector
from app.features.models import UnifiedFeatureVector
from app.features.schema import (
    CANONICAL_FEATURE_DEFINITIONS,
    FEATURE_DEFAULT_MAP,
    FEATURE_SCHEMA_VERSION,
    FeatureGroup,
)
from app.features.shared_features import (
    build_runtime_causal_features,
    extract_amount,
    extract_hour_of_day,
    extract_ieee_cis_raw_fields,
)
from app.graph.models import GraphRiskFeatures


_NON_CAUSAL_REDIS_KEYS = (
    "distinct_merchants_1h",
    "distinct_categories_1h",
    "distinct_devices_15m",
    "distinct_ips_15m",
    "is_foreign_transaction",
    "failed_auth_5m",
    "failed_auth_1h",
    "consecutive_failures",
    "high_risk_flags_24h",
)

_GRAPH_KEYS = (
    "graph_shared_device_users",
    "graph_shared_ip_users",
    "graph_shared_device_frauds",
    "graph_shared_ip_frauds",
    "graph_fraud_ring_size",
    "graph_is_device_shared",
    "graph_is_ip_shared",
    "graph_risk_score",
)


class UnifiedFraudFeatureBuilder:
    """
    Unified Feature Engineering Engine.
    Ensures deterministic, identical feature vectors across training and inference.
    """

    SCHEMA_VERSION = FEATURE_SCHEMA_VERSION

    @classmethod
    def get_schema_metadata(cls) -> Dict[str, Any]:
        """Return canonical feature schema metadata grouped by FeatureGroup."""
        grouped: Dict[str, List[Dict[str, Any]]] = {group.value: [] for group in FeatureGroup}
        for feat in CANONICAL_FEATURE_DEFINITIONS:
            grouped.setdefault(feat.group.value, []).append({
                "name": feat.name,
                "group": feat.group.value,
                "dtype": feat.dtype,
                "default_value": feat.default_value,
                "description": feat.description,
            })
        return {
            "schema_version": cls.SCHEMA_VERSION,
            "total_features": len(CANONICAL_FEATURE_DEFINITIONS),
            "group_counts": {group_name: len(defs) for group_name, defs in grouped.items()},
            "groups": grouped,
        }

    @classmethod
    def build_realtime_vector(
        cls,
        payload: Dict[str, Any],
        redis_features: Optional[Union[HotFeatureVector, Dict[str, Any]]] = None,
        graph_features: Optional[Union[GraphRiskFeatures, Dict[str, Any]]] = None,
        timestamp: Optional[float] = None,
    ) -> UnifiedFeatureVector:
        """
        Builds a canonical unified feature vector from raw payload + optional Redis and Graph sources.
        """
        ts_raw = timestamp if timestamp is not None else payload.get("timestamp", payload.get("TransactionDT"))
        ts = float(ts_raw) if ts_raw is not None else time.time()
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)

        rf_dict: Optional[Dict[str, Any]]
        if isinstance(redis_features, HotFeatureVector):
            rf_dict = redis_features.to_dict()
        elif isinstance(redis_features, dict):
            rf_dict = redis_features
        else:
            rf_dict = None

        # ── 1. Shared Causal / Monetary / Temporal Features (Single Source of Truth)
        feat_values: Dict[str, float] = build_runtime_causal_features(
            payload=payload,
            redis_features=rf_dict,
            timestamp=ts,
        )

        # ── 2. Account Balance & Legacy Indian Banking Quantitative Rules Fields
        amount_clean = extract_amount(payload)
        raw_balance = payload.get("account_balance", payload.get("balance", 50000.0))
        balance_clean = max(float(raw_balance) if raw_balance is not None else 50000.0, 0.0)
        credit_score = float(payload.get("credit_score", 650.0)) if payload.get("credit_score") is not None else 650.0
        has_loan = float(payload.get("has_loan", 0.0)) if payload.get("has_loan") is not None else 0.0
        raw_emi = payload.get("emi_amount", 0.0)
        emi_clean = max(float(raw_emi) if raw_emi is not None else 0.0, 0.0)

        feat_values["transaction_amount"] = amount_clean
        feat_values["transaction_amount_sq"] = float(amount_clean ** 2)
        feat_values["account_balance"] = balance_clean
        feat_values["log_account_balance"] = float(np.log1p(balance_clean))
        feat_values["amount_to_balance_ratio"] = float(amount_clean / (balance_clean + 1.0))
        feat_values["credit_score"] = credit_score
        feat_values["has_loan"] = has_loan
        feat_values["emi_amount"] = emi_clean
        feat_values["log_emi_amount"] = float(np.log1p(emi_clean))
        feat_values["emi_to_balance_ratio"] = float(emi_clean / (balance_clean + 1.0))
        feat_values["amount_to_emi_ratio"] = float(amount_clean / (emi_clean + 1.0))
        if "transaction_hour" not in feat_values:
            feat_values["transaction_hour"] = extract_hour_of_day(payload, timestamp=ts)

        # ── 3. Behavioral & Biometrics (Rule/Behavior Model Inputs; no fake defaults)
        typing_spd = float(payload.get("typing_speed", 0.0)) if payload.get("typing_speed") is not None else 0.0
        mouse_vel = float(payload.get("mouse_velocity", 0.0)) if payload.get("mouse_velocity") is not None else 0.0
        failed_lg = float(payload.get("failed_logins", 0.0)) if payload.get("failed_logins") is not None else 0.0
        is_vpn = 1.0 if payload.get("is_vpn") in (True, 1, "true", "True") else 0.0
        is_tor = 1.0 if payload.get("is_tor") in (True, 1, "true", "True") else 0.0
        dev_change = 1.0 if payload.get("device_change") in (True, 1, "true", "True") else 0.0

        feat_values["typing_speed"] = typing_spd
        feat_values["mouse_velocity"] = mouse_vel
        feat_values["failed_logins"] = failed_lg
        feat_values["is_vpn"] = is_vpn
        feat_values["is_tor"] = is_tor
        feat_values["device_change"] = dev_change
        feat_values["risk_combo"] = is_vpn + (2.0 * is_tor) + dev_change

        # ── 4. Non-Model Redis Rule Telemetry (Decision Engine Rules)
        for k in _NON_CAUSAL_REDIS_KEYS:
            src_dict = rf_dict if rf_dict is not None else payload
            val = src_dict.get(k)
            if val is not None:
                try:
                    feat_values[k] = float(val)
                except (ValueError, TypeError):
                    feat_values[k] = FEATURE_DEFAULT_MAP[k]
            else:
                feat_values[k] = FEATURE_DEFAULT_MAP[k]

        if payload.get("cust_channel_change") is not None:
            try:
                feat_values["cust_channel_change"] = float(payload["cust_channel_change"])
            except (ValueError, TypeError):
                feat_values["cust_channel_change"] = 0.0
        elif payload.get("channel_changed") or payload.get("device_changed") or (rf_dict and rf_dict.get("device_changed")):
            feat_values["cust_channel_change"] = 1.0
        else:
            feat_values["cust_channel_change"] = 0.0

        if payload.get("cust_type_change") is not None:
            try:
                feat_values["cust_type_change"] = float(payload["cust_type_change"])
            except (ValueError, TypeError):
                feat_values["cust_type_change"] = 0.0
        else:
            feat_values["cust_type_change"] = 0.0

        # ── 5. Neo4j Graph Relationship Features (Rule & Scoring Context)
        if isinstance(graph_features, GraphRiskFeatures):
            gf = graph_features
            feat_values["graph_shared_device_users"] = float(
                getattr(gf, "shared_device_user_count", getattr(gf, "shared_device_users_count", 1))
            )
            feat_values["graph_shared_ip_users"] = float(
                getattr(gf, "shared_ip_user_count", getattr(gf, "shared_ip_users_count", 1))
            )
            feat_values["graph_shared_device_frauds"] = float(
                getattr(gf, "shared_device_fraud_count", getattr(gf, "device_fraud_history_count", 0))
            )
            feat_values["graph_shared_ip_frauds"] = float(
                getattr(gf, "shared_ip_fraud_count", getattr(gf, "ip_fraud_history_count", 0))
            )
            feat_values["graph_fraud_ring_size"] = float(getattr(gf, "fraud_ring_size", 1))
            feat_values["graph_is_device_shared"] = 1.0 if getattr(gf, "is_device_shared", False) else 0.0
            feat_values["graph_is_ip_shared"] = 1.0 if getattr(gf, "is_ip_shared", False) else 0.0
            feat_values["graph_risk_score"] = float(
                getattr(gf, "graph_risk_score", getattr(gf, "composite_graph_risk_score", 0.0))
            )
        elif isinstance(graph_features, dict):
            for k in _GRAPH_KEYS:
                feat_values[k] = float(graph_features.get(k, FEATURE_DEFAULT_MAP[k]))
        else:
            for k in _GRAPH_KEYS:
                val = payload.get(k)
                if val is not None:
                    try:
                        feat_values[k] = float(val)
                    except (ValueError, TypeError):
                        feat_values[k] = FEATURE_DEFAULT_MAP[k]
                else:
                    feat_values[k] = FEATURE_DEFAULT_MAP[k]

        for name, default in FEATURE_DEFAULT_MAP.items():
            if name not in feat_values:
                feat_values[name] = default

        # ── 6. Preserve IEEE-CIS Raw Columns & Categorical Context
        raw_context: Dict[str, Any] = extract_ieee_cis_raw_fields(payload)
        raw_context.update({
            "account_type": str(payload.get("account_type", "Savings")),
            "transaction_type": str(payload.get("transaction_type", "UPI")),
            "transaction_direction": str(payload.get("transaction_direction", "Debit")),
            "merchant_category": str(payload.get("merchant_category") or payload.get("category", "Retail")),
            "state": str(payload.get("state", "Maharashtra")),
            "loan_type": str(payload.get("loan_type", "None")),
            "channel": str(payload.get("channel", "Mobile_App")),
            "kyc_status": str(payload.get("kyc_status", "Verified")),
            "merchant": str(payload.get("merchant", "Online Merchant")),
            "country": str(payload.get("country", "IN")),
            "customer_id": str(payload.get("customer_id") or payload.get("user_id") or ""),
            "transaction_id": str(payload.get("transaction_id") or payload.get("transaction_ref") or ""),
            "transaction_date": str(payload.get("transaction_date") or dt.strftime("%Y-%m-%d")),
            "transaction_time": str(payload.get("transaction_time") or dt.strftime("%H:%M:%S")),
        })

        return UnifiedFeatureVector(
            values=feat_values,
            schema_version=cls.SCHEMA_VERSION,
            timestamp=ts,
            user_id=raw_context["customer_id"],
            transaction_ref=raw_context["transaction_id"],
            raw_context=raw_context,
        )
