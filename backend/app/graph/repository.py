"""
app/graph/repository.py
─────────────────────────────────────────────────────────────────────────────
Redis Sets + PostgreSQL Entity Linkage Repository for Detexa Fraud Platform.
Computes shared device/IP entity counts, fraud rings, and multi-hop subgraphs
using Redis O(1) sets (`SADD`/`SCARD`/`SMEMBERS`) backed by PostgreSQL joins.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from app.core.logging import logger
from app.core.redis import get_redis_client
from app.db.models import Device, IPAddress, Merchant, Transaction, User
from app.db.session import SessionLocal
from app.graph.models import (
    FraudRingCluster,
    GraphRiskFeatures,
    SubgraphVisualization,
)


ENTITY_LINK_TTL_SEC = 604800  # 7 days


class EntityLinkRepository:
    """
    Entity linkage & collusion analysis repository using Redis Sets + PostgreSQL.
    """

    def __init__(self, redis_client: Optional[Any] = None):
        self._redis_client = redis_client

    def _get_redis(self) -> Optional[Any]:
        if self._redis_client is not None:
            return self._redis_client
        try:
            return get_redis_client()
        except Exception:
            return None

    @staticmethod
    def _device_users_key(fp: str) -> str:
        return f"entity:device:{fp}:users"

    @staticmethod
    def _device_frauds_key(fp: str) -> str:
        return f"entity:device:{fp}:frauds"

    @staticmethod
    def _ip_users_key(ip: str) -> str:
        return f"entity:ip:{ip}:users"

    @staticmethod
    def _ip_frauds_key(ip: str) -> str:
        return f"entity:ip:{ip}:frauds"

    @staticmethod
    def _user_merchants_key(user_id: str) -> str:
        return f"entity:user:{user_id}:merchants"

    def record_transaction_graph(
        self,
        user_id: str,
        transaction_ref: str,
        amount: float,
        currency: str = "INR",
        merchant_name: str = "Online Merchant",
        merchant_category: str = "Electronics",
        device_fingerprint: Optional[str] = None,
        ip_address: Optional[str] = None,
        country: str = "IN",
        fraud_score: float = 0.0,
        risk_level: str = "Low",
        decision: str = "ALLOW",
        is_fraud: bool = False,
        timestamp: Optional[float] = None,
    ) -> bool:
        """Record entity linkages in Redis Sets (PostgreSQL rows are persisted by service/sink)."""
        client = self._get_redis()
        if client is None:
            return False

        is_high_risk = bool(is_fraud or str(risk_level).lower() == "high" or str(decision).upper() == "BLOCK")
        try:
            pipe = client.pipeline(transaction=False)
            if user_id and merchant_name:
                m_key = self._user_merchants_key(user_id)
                pipe.sadd(m_key, merchant_name)
                pipe.expire(m_key, ENTITY_LINK_TTL_SEC)

            if device_fingerprint:
                du_key = self._device_users_key(device_fingerprint)
                pipe.sadd(du_key, str(user_id))
                pipe.expire(du_key, ENTITY_LINK_TTL_SEC)
                if is_high_risk:
                    df_key = self._device_frauds_key(device_fingerprint)
                    pipe.sadd(df_key, str(transaction_ref))
                    pipe.expire(df_key, ENTITY_LINK_TTL_SEC)

            if ip_address and ip_address not in ("0.0.0.0", ""):
                iu_key = self._ip_users_key(ip_address)
                pipe.sadd(iu_key, str(user_id))
                pipe.expire(iu_key, ENTITY_LINK_TTL_SEC)
                if is_high_risk:
                    if_key = self._ip_frauds_key(ip_address)
                    pipe.sadd(if_key, str(transaction_ref))
                    pipe.expire(if_key, ENTITY_LINK_TTL_SEC)

            pipe.execute()
            return True
        except Exception as exc:
            logger.debug(f"Redis entity link write skipped ({exc})")
            return False

    def get_user_graph_features(
        self,
        user_id: str,
        current_device_fp: Optional[str] = None,
        current_ip: Optional[str] = None,
        db: Optional[Session] = None,
    ) -> GraphRiskFeatures:
        """Compute shared-entity counts & risk score from Redis Sets + PostgreSQL."""
        dev_users = 1
        ip_users = 1
        dev_frauds = 0
        ip_frauds = 0
        merchants_count = 1

        # 1. Fast path: Redis Sets
        client = self._get_redis()
        if client is not None:
            try:
                pipe = client.pipeline(transaction=False)
                keys_order: List[str] = []
                if current_device_fp:
                    pipe.scard(self._device_users_key(current_device_fp))
                    pipe.scard(self._device_frauds_key(current_device_fp))
                    keys_order.extend(["du", "df"])
                if current_ip and current_ip not in ("0.0.0.0", ""):
                    pipe.scard(self._ip_users_key(current_ip))
                    pipe.scard(self._ip_frauds_key(current_ip))
                    keys_order.extend(["iu", "if"])
                if user_id:
                    pipe.scard(self._user_merchants_key(user_id))
                    keys_order.append("um")

                if keys_order:
                    res = dict(zip(keys_order, pipe.execute()))
                    dev_users = max(int(res.get("du", 1) or 1), 1)
                    dev_frauds = int(res.get("df", 0) or 0)
                    ip_users = max(int(res.get("iu", 1) or 1), 1)
                    ip_frauds = int(res.get("if", 0) or 0)
                    merchants_count = max(int(res.get("um", 1) or 1), 1)
            except Exception as exc:
                logger.debug(f"Redis entity link read skipped ({exc})")

        # 2. Relational enrichment / cold-cache hydration from PostgreSQL
        if current_device_fp or (current_ip and current_ip not in ("0.0.0.0", "")):
            own_session = db is None
            session = db or SessionLocal()
            try:
                if current_device_fp:
                    dev_row = session.query(Device).filter(Device.device_fingerprint == current_device_fp).first()
                    if dev_row is not None:
                        db_dev_users = (
                            session.query(func.count(func.distinct(func.coalesce(Transaction.customer_id, Transaction.user_id))))
                            .filter(Transaction.device_id == dev_row.id)
                            .scalar()
                        ) or 1
                        db_dev_frauds = (
                            session.query(func.count(Transaction.id))
                            .filter(Transaction.device_id == dev_row.id, Transaction.is_fraud.is_(True))
                            .scalar()
                        ) or 0
                        dev_users = max(dev_users, int(db_dev_users))
                        dev_frauds = max(dev_frauds, int(db_dev_frauds))

                if current_ip and current_ip not in ("0.0.0.0", ""):
                    ip_row = session.query(IPAddress).filter(IPAddress.ip_address == current_ip).first()
                    if ip_row is not None:
                        db_ip_users = (
                            session.query(func.count(func.distinct(func.coalesce(Transaction.customer_id, Transaction.user_id))))
                            .filter(Transaction.ip_id == ip_row.id)
                            .scalar()
                        ) or 1
                        db_ip_frauds = (
                            session.query(func.count(Transaction.id))
                            .filter(Transaction.ip_id == ip_row.id, Transaction.is_fraud.is_(True))
                            .scalar()
                        ) or 0
                        ip_users = max(ip_users, int(db_ip_users))
                        ip_frauds = max(ip_frauds, int(db_ip_frauds))
            except Exception as exc:
                logger.debug(f"PostgreSQL entity link query skipped ({exc})")
            finally:
                if own_session:
                    session.close()

        is_dev_shared = dev_users > 1
        is_ip_shared = ip_users > 1
        risk_score = min(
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
            associated_merchant_count=merchants_count,
            fraud_ring_size=max(dev_users + ip_users - 1, 1) if (is_dev_shared or is_ip_shared) else 0,
            suspicious_neighbors_count=dev_frauds + ip_frauds,
            is_device_shared=is_dev_shared,
            is_ip_shared=is_ip_shared,
            graph_risk_score=risk_score,
        )

    def detect_fraud_rings(
        self,
        min_users_per_device: int = 2,
        limit: int = 20,
        db: Optional[Session] = None,
    ) -> List[FraudRingCluster]:
        """Detect shared hardware/IP collusion rings from PostgreSQL relational tables + Redis sets."""
        clusters: List[FraudRingCluster] = []
        seen_keys: Set[str] = set()

        own_session = db is None
        session = db or SessionLocal()
        try:
            # Shared devices across distinct customers/users
            dev_txns = (
                session.query(Device.device_fingerprint, Transaction)
                .join(Transaction, Transaction.device_id == Device.id)
                .order_by(Transaction.timestamp.desc())
                .limit(2000)
                .all()
            )
            dev_groups: Dict[str, List[Transaction]] = {}
            for fp, txn in dev_txns:
                if fp:
                    dev_groups.setdefault(fp, []).append(txn)

            for idx, (fp, txns) in enumerate(dev_groups.items()):
                users = {str(t.customer_id or t.user_id) for t in txns if (t.customer_id or t.user_id)}
                if len(users) >= min_users_per_device:
                    fraud_txns = [t for t in txns if t.is_fraud]
                    total_fraud_amt = round(sum(float(t.amount or 0.0) for t in fraud_txns), 2)
                    clusters.append(
                        FraudRingCluster(
                            ring_id=f"RING-DEV-{len(clusters)+1:03d}",
                            primary_entity_type="Device",
                            entity_key=fp,
                            associated_users=sorted(users),
                            user_count=len(users),
                            associated_transactions=[t.transaction_ref for t in txns[:20]],
                            total_fraud_amount=total_fraud_amt,
                            confirmed_fraud_count=len(fraud_txns),
                            risk_level="High" if len(fraud_txns) > 0 else "Medium",
                            description=f"Device {fp[:12]} shared across {len(users)} accounts in PostgreSQL/Redis.",
                        )
                    )
                    seen_keys.add(f"Device:{fp}")

            # Shared IPs across distinct customers/users
            ip_txns = (
                session.query(IPAddress.ip_address, Transaction)
                .join(Transaction, Transaction.ip_id == IPAddress.id)
                .order_by(Transaction.timestamp.desc())
                .limit(2000)
                .all()
            )
            ip_groups: Dict[str, List[Transaction]] = {}
            for ip_addr, txn in ip_txns:
                if ip_addr and ip_addr not in ("0.0.0.0", ""):
                    ip_groups.setdefault(ip_addr, []).append(txn)

            for ip_addr, txns in ip_groups.items():
                users = {str(t.customer_id or t.user_id) for t in txns if (t.customer_id or t.user_id)}
                if len(users) >= min_users_per_device and f"IPAddress:{ip_addr}" not in seen_keys:
                    fraud_txns = [t for t in txns if t.is_fraud]
                    total_fraud_amt = round(sum(float(t.amount or 0.0) for t in fraud_txns), 2)
                    clusters.append(
                        FraudRingCluster(
                            ring_id=f"RING-IP-{len(clusters)+1:03d}",
                            primary_entity_type="IPAddress",
                            entity_key=ip_addr,
                            associated_users=sorted(users),
                            user_count=len(users),
                            associated_transactions=[t.transaction_ref for t in txns[:20]],
                            total_fraud_amount=total_fraud_amt,
                            confirmed_fraud_count=len(fraud_txns),
                            risk_level="High" if len(fraud_txns) > 0 else "Medium",
                            description=f"IP {ip_addr} shared across {len(users)} accounts in PostgreSQL/Redis.",
                        )
                    )
                    seen_keys.add(f"IPAddress:{ip_addr}")
        except Exception as exc:
            logger.debug(f"PostgreSQL detect_fraud_rings skipped ({exc})")
        finally:
            if own_session:
                session.close()

        clusters.sort(key=lambda r: (r.confirmed_fraud_count, r.user_count), reverse=True)
        return clusters[:limit]

    def get_entity_subgraph(
        self,
        entity_type: str,
        entity_id: str,
        depth: int = 2,
        db: Optional[Session] = None,
    ) -> SubgraphVisualization:
        """Build real entity subgraph nodes & edges from persisted PostgreSQL relations."""
        nodes_map: Dict[str, Dict[str, Any]] = {}
        edges_seen: Set[tuple] = set()
        edges_list: List[Dict[str, Any]] = []

        def _add_node(node_id: str, label: str, title: str, props: Dict[str, Any]) -> None:
            if node_id not in nodes_map:
                nodes_map[node_id] = {
                    "id": node_id,
                    "label": label,
                    "title": title,
                    "properties": props,
                }

        def _add_edge(src: str, tgt: str, rel_type: str) -> None:
            key = (src, tgt, rel_type)
            if key not in edges_seen:
                edges_seen.add(key)
                edges_list.append({"source": src, "target": tgt, "type": rel_type, "properties": {}})

        own_session = db is None
        session = db or SessionLocal()
        try:
            q = session.query(Transaction).options(
                joinedload(Transaction.user),
                joinedload(Transaction.device),
                joinedload(Transaction.ip_rel),
                joinedload(Transaction.merchant_rel),
            )

            norm_type = (entity_type or "User").strip().lower()
            txns: List[Transaction] = []
            if norm_type == "device":
                txns = (
                    q.join(Transaction.device)
                    .filter(Device.device_fingerprint == entity_id)
                    .order_by(Transaction.timestamp.desc())
                    .limit(40)
                    .all()
                )
            elif norm_type in ("ip", "ipaddress"):
                txns = (
                    q.join(Transaction.ip_rel)
                    .filter(IPAddress.ip_address == entity_id)
                    .order_by(Transaction.timestamp.desc())
                    .limit(40)
                    .all()
                )
            elif norm_type == "merchant":
                txns = (
                    q.filter((Transaction.merchant == entity_id))
                    .order_by(Transaction.timestamp.desc())
                    .limit(40)
                    .all()
                )
            elif norm_type == "transaction":
                txns = (
                    q.filter(Transaction.transaction_ref == entity_id)
                    .limit(10)
                    .all()
                )
            else:
                txns = (
                    q.filter(
                        (Transaction.customer_id == entity_id)
                        | (Transaction.transaction_ref == entity_id)
                    )
                    .order_by(Transaction.timestamp.desc())
                    .limit(40)
                    .all()
                )
                if not txns:
                    try:
                        import uuid
                        u_uuid = uuid.UUID(entity_id)
                        txns = (
                            q.filter(Transaction.user_id == u_uuid)
                            .order_by(Transaction.timestamp.desc())
                            .limit(40)
                            .all()
                        )
                    except ValueError:
                        pass

            for txn in txns:
                u_key = str(txn.customer_id or txn.user_id or f"usr_{txn.transaction_ref}")
                u_name = txn.user.name if txn.user else u_key
                _add_node(u_key, "User", f"Account: {u_name}", {"customer_id": txn.customer_id, "user_id": str(txn.user_id) if txn.user_id else None})

                t_key = txn.transaction_ref
                _add_node(
                    t_key,
                    "Transaction",
                    f"Txn: ₹{txn.amount:,.2f}",
                    {
                        "amount_inr": txn.amount,
                        "currency": txn.currency,
                        "is_fraud": txn.is_fraud,
                        "fraud_score": txn.fraud_score,
                        "payment_mode": txn.payment_mode,
                        "city": txn.city,
                    },
                )
                _add_edge(u_key, t_key, "PERFORMED")

                if txn.device is not None and txn.device.device_fingerprint:
                    d_key = txn.device.device_fingerprint
                    _add_node(
                        d_key,
                        "Device",
                        f"Device: {d_key}",
                        {"is_trusted": txn.device.is_trusted},
                    )
                    _add_edge(u_key, d_key, "USES_DEVICE")

                if txn.ip_rel is not None and txn.ip_rel.ip_address:
                    ip_key = txn.ip_rel.ip_address
                    _add_node(
                        ip_key,
                        "IP",
                        f"IP: {ip_key}",
                        {
                            "is_vpn": txn.ip_rel.is_vpn,
                            "is_tor": txn.ip_rel.is_tor,
                            "country": txn.ip_rel.geo_country,
                            "city": txn.ip_rel.geo_city,
                        },
                    )
                    _add_edge(u_key, ip_key, "USES_IP")

                m_name = txn.merchant_rel.name if txn.merchant_rel else txn.merchant
                if m_name:
                    m_key = f"mer_{m_name}"
                    _add_node(
                        m_key,
                        "Merchant",
                        f"Merchant: {m_name}",
                        {"category": txn.category or (txn.merchant_rel.category if txn.merchant_rel else None)},
                    )
                    _add_edge(u_key, m_key, "TRANSACTED_WITH")
        except Exception as exc:
            logger.debug(f"PostgreSQL get_entity_subgraph skipped ({exc})")
        finally:
            if own_session:
                session.close()

        return SubgraphVisualization(
            nodes=list(nodes_map.values()),
            edges=edges_list,
            root_id=entity_id,
            entity_type=entity_type,
            depth=depth,
        )

    def health_check(self, db: Optional[Session] = None) -> Dict[str, Any]:
        """Checks Redis Sets and PostgreSQL Entity Linkage readiness and real counts."""
        redis_ok = False
        db_ok = False
        counts: Dict[str, int] = {"users": 0, "devices": 0, "ips": 0, "transactions": 0}

        client = self._get_redis()
        if client is not None:
            try:
                redis_ok = bool(client.ping())
            except Exception:
                redis_ok = False

        own_session = db is None
        session = db or SessionLocal()
        try:
            counts["users"] = int(session.query(func.count(User.id)).scalar() or 0)
            counts["devices"] = int(session.query(func.count(Device.id)).scalar() or 0)
            counts["ips"] = int(session.query(func.count(IPAddress.id)).scalar() or 0)
            counts["transactions"] = int(session.query(func.count(Transaction.id)).scalar() or 0)
            db_ok = True
        except Exception as exc:
            logger.debug(f"Entity link health DB query error: {exc}")
        finally:
            if own_session:
                session.close()

        return {
            "status": "healthy" if db_ok else "degraded",
            "backend": "redis_sets_postgres",
            "connected": db_ok or redis_ok,
            "redis_connected": redis_ok,
            "database_connected": db_ok,
            "counts": counts,
        }


# Backward compatibility alias
Neo4jGraphRepository = EntityLinkRepository
