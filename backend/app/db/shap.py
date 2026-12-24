"""Persistent TreeSHAP jobs. Each row belongs to an API user or a saved prediction."""
import uuid
from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Index, Integer, LargeBinary, String, text

from app.db.models import Base, GUID, JSONType


class ShapJob(Base):
    __tablename__ = "shap_jobs"
    id = Column(GUID(), primary_key=True, default=uuid.uuid4)
    prediction_id = Column(GUID(), ForeignKey("fraud_predictions.id", ondelete="CASCADE"), unique=True)
    owner_id = Column(GUID(), ForeignKey("users.id", ondelete="CASCADE"))
    model_version = Column(String(64), nullable=False)
    feature_schema = Column(String(64), nullable=False)
    features = Column(LargeBinary)
    state = Column(String(12), nullable=False, default="queued")
    attempts = Column(Integer, nullable=False, default=0)
    available_at = Column(DateTime(timezone=True), nullable=False)
    lease = Column(GUID())
    error = Column(String(100))
    result = Column(JSONType())
    expires_at = Column(DateTime(timezone=True))
    __table_args__ = (
        CheckConstraint("(prediction_id IS NULL) <> (owner_id IS NULL)", name="ck_shap_target"),
        CheckConstraint("state IN ('queued','running','ready','failed')", name="ck_shap_state"),
        Index("ix_shap_available", "available_at", "id",
              postgresql_where=text("expires_at IS NULL")),
        Index("ix_shap_expiry", "expires_at"),
    )
