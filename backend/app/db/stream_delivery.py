"""Outbound messages retained until acknowledged by Kafka."""
from sqlalchemy import Column, ForeignKey, String

from app.db.models import Base, JSONType


class StreamDelivery(Base):
    __tablename__ = "stream_deliveries"
    transaction_ref = Column(String(64), ForeignKey("transactions.transaction_ref",
                                                    ondelete="CASCADE"), primary_key=True)
    messages = Column(JSONType(), nullable=False)
    dashboard = Column(JSONType(), nullable=False)
