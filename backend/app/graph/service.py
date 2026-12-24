"""
app/graph/service.py
─────────────────────────────────────────────────────────────────────────────
High-level Entity Link Graph Service for fraud relationship analysis,
shared entity resolution, and collusion ring detection using Redis Sets + PostgreSQL.
"""

from typing import Any, Dict, List, Optional
from app.graph.models import (
    FraudRingCluster,
    GraphRiskFeatures,
    SubgraphVisualization,
)
from app.graph.repository import EntityLinkRepository


class EntityLinkGraphService:
    """
    Business service encapsulating Redis Sets + PostgreSQL entity link graph
    operations with deterministic in-memory fallback when offline.
    """

    def __init__(self, repo: Optional[EntityLinkRepository] = None):
        self.repo = repo or EntityLinkRepository()
        self._fallback_device_users: Dict[str, set] = {}
        self._fallback_ip_users: Dict[str, set] = {}
        self._fallback_frauds: Dict[str, int] = {}

    def sync_transaction(
        self,
        user_id: str,
        transaction_ref: str,
        amount: float,
        currency: str = "INR",
        merchant_name: str = "Online Merchant",
        merchant_category: str = "General",
        device_fingerprint: Optional[str] = None,
        ip_address: Optional[str] = None,
        country: str = "IN",
        fraud_score: float = 0.0,
        risk_level: str = "Low",
        decision: str = "ALLOW",
        is_fraud: bool = False,
        timestamp: Optional[float] = None,
    ) -> bool:
        """Syncs entity linkages into Redis Sets and local session tracker."""
        if device_fingerprint:
            self._fallback_device_users.setdefault(device_fingerprint, set()).add(user_id)
            if is_fraud or risk_level == "High":
                self._fallback_frauds[device_fingerprint] = self._fallback_frauds.get(device_fingerprint, 0) + 1

        if ip_address and ip_address not in ("0.0.0.0", ""):
            self._fallback_ip_users.setdefault(ip_address, set()).add(user_id)
            if is_fraud or risk_level == "High":
                self._fallback_frauds[ip_address] = self._fallback_frauds.get(ip_address, 0) + 1

        self.repo.record_transaction_graph(
            user_id=user_id,
            transaction_ref=transaction_ref,
            amount=amount,
            currency=currency,
            merchant_name=merchant_name,
            merchant_category=merchant_category,
            device_fingerprint=device_fingerprint,
            ip_address=ip_address,
            country=country,
            fraud_score=fraud_score,
            risk_level=risk_level,
            decision=decision,
            is_fraud=is_fraud,
            timestamp=timestamp,
        )
        return True

    def get_features(
        self,
        user_id: str,
        current_device_fp: Optional[str] = None,
        current_ip: Optional[str] = None,
    ) -> GraphRiskFeatures:
        """Retrieves graph-based identity sharing and risk features from Redis/PostgreSQL + local state."""
        repo_feats = self.repo.get_user_graph_features(
            user_id=user_id,
            current_device_fp=current_device_fp,
            current_ip=current_ip,
        )

        local_dev_users = len(self._fallback_device_users.get(current_device_fp, set())) if current_device_fp else 1
        local_ip_users = len(self._fallback_ip_users.get(current_ip, set())) if current_ip else 1
        local_dev_frauds = self._fallback_frauds.get(current_device_fp, 0) if current_device_fp else 0
        local_ip_frauds = self._fallback_frauds.get(current_ip, 0) if current_ip else 0

        dev_users = max(repo_feats.shared_device_user_count, local_dev_users, 1)
        ip_users = max(repo_feats.shared_ip_user_count, local_ip_users, 1)
        dev_frauds = max(repo_feats.shared_device_fraud_count, local_dev_frauds)
        ip_frauds = max(repo_feats.shared_ip_fraud_count, local_ip_frauds)

        is_dev_shared = dev_users > 1
        is_ip_shared = ip_users > 1
        risk = min(
            1.0,
            (0.3 if is_dev_shared else 0.0)
            + (0.2 if is_ip_shared else 0.0)
            + min(0.4, dev_frauds * 0.2)
            + min(0.2, ip_frauds * 0.1),
        )

        return GraphRiskFeatures(
            user_id=user_id,
            device_fingerprint=current_device_fp,
            ip_address=current_ip,
            shared_device_user_count=dev_users,
            shared_ip_user_count=ip_users,
            shared_device_fraud_count=dev_frauds,
            shared_ip_fraud_count=ip_frauds,
            associated_merchant_count=repo_feats.associated_merchant_count,
            fraud_ring_size=max(dev_users + ip_users - 1, 1) if (is_dev_shared or is_ip_shared) else 0,
            suspicious_neighbors_count=dev_frauds + ip_frauds,
            is_device_shared=is_dev_shared,
            is_ip_shared=is_ip_shared,
            graph_risk_score=max(repo_feats.graph_risk_score, risk),
        )

    def get_fraud_rings(
        self,
        min_users: int = 2,
        limit: int = 20,
    ) -> List[FraudRingCluster]:
        """Discovers multi-user collusion fraud rings from PostgreSQL/Redis and local state."""
        rings = self.repo.detect_fraud_rings(min_users_per_device=min_users, limit=limit)
        seen_entities = {f"{r.primary_entity_type}:{r.entity_key}" for r in rings}

        for dev, users in self._fallback_device_users.items():
            if len(users) >= min_users and f"Device:{dev}" not in seen_entities:
                fraud_cnt = self._fallback_frauds.get(dev, 0)
                rings.append(
                    FraudRingCluster(
                        ring_id=f"RING-DEV-{len(rings)+1:03d}",
                        primary_entity_type="Device",
                        entity_key=dev,
                        associated_users=sorted(users),
                        user_count=len(users),
                        associated_transactions=[],
                        total_fraud_amount=0.0,
                        confirmed_fraud_count=fraud_cnt,
                        risk_level="High" if fraud_cnt > 0 else "Medium",
                        description=f"Device {dev[:12]} shared across {len(users)} accounts.",
                    )
                )
        return rings[:limit]

    def get_subgraph(
        self,
        entity_type: str,
        entity_id: str,
        depth: int = 2,
    ) -> SubgraphVisualization:
        """Retrieves real persisted entity relationship subgraph from PostgreSQL."""
        return self.repo.get_entity_subgraph(
            entity_type=entity_type,
            entity_id=entity_id,
            depth=depth,
        )

    def health(self) -> Dict[str, Any]:
        """Returns Redis Sets + PostgreSQL Entity Linkage health status."""
        return self.repo.health_check()


Neo4jGraphService = EntityLinkGraphService

_graph_service_instance: Optional[EntityLinkGraphService] = None


def get_graph_service() -> EntityLinkGraphService:
    """Returns singleton instance of EntityLinkGraphService."""
    global _graph_service_instance
    if _graph_service_instance is None:
        _graph_service_instance = EntityLinkGraphService()
    return _graph_service_instance
