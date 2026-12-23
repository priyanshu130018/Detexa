"""Add alert_feedback table for analyst feedback labels

Revision ID: 0003_alert_feedback_table
Revises: 0002_banking_schema
Create Date: 2026-12-07 17:15:00.000000
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

revision = "0003_alert_feedback_table"
down_revision = "0002_banking_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    uuid_type = PG_UUID(as_uuid=True) if bind.dialect.name == "postgresql" else sa.CHAR(36)

    op.create_table(
        "alert_feedback",
        sa.Column("id", uuid_type, primary_key=True),
        sa.Column(
            "alert_id",
            uuid_type,
            sa.ForeignKey("fraud_alerts.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "transaction_id",
            uuid_type,
            sa.ForeignKey("transactions.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "analyst_id",
            uuid_type,
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("label", sa.String(length=32), nullable=False),
        sa.CheckConstraint("label IN ('confirmed_fraud', 'false_positive')", name="ck_alert_feedback_label"),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_alert_feedback_alert_id", "alert_feedback", ["alert_id"])
    op.create_index("ix_alert_feedback_transaction_id", "alert_feedback", ["transaction_id"])
    op.create_index("ix_alert_feedback_analyst_id", "alert_feedback", ["analyst_id"])
    op.create_index("ix_alert_feedback_label", "alert_feedback", ["label"])
    op.create_index("ix_alert_feedback_created_at", "alert_feedback", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_alert_feedback_created_at", table_name="alert_feedback")
    op.drop_index("ix_alert_feedback_label", table_name="alert_feedback")
    op.drop_index("ix_alert_feedback_analyst_id", table_name="alert_feedback")
    op.drop_index("ix_alert_feedback_transaction_id", table_name="alert_feedback")
    op.drop_index("ix_alert_feedback_alert_id", table_name="alert_feedback")
    op.drop_table("alert_feedback")
