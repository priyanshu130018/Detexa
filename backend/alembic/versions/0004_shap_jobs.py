"""Durable explanation outbox and leased work queue."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0004_shap_jobs"
down_revision = "0003_alert_feedback_table"
branch_labels = None
depends_on = None


def upgrade():
    pg = op.get_bind().dialect.name == "postgresql"
    guid = postgresql.UUID(as_uuid=True) if pg else sa.CHAR(36)
    op.create_table(
        "shap_jobs",
        sa.Column("id", guid, primary_key=True),
        sa.Column("prediction_id", guid, sa.ForeignKey("fraud_predictions.id", ondelete="CASCADE"), unique=True),
        sa.Column("owner_id", guid, sa.ForeignKey("users.id", ondelete="CASCADE")),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("feature_schema", sa.String(64), nullable=False),
        sa.Column("features", sa.LargeBinary()),
        sa.Column("state", sa.String(12), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("lease", guid),
        sa.Column("error", sa.String(100)),
        sa.Column("result", postgresql.JSONB() if pg else sa.JSON()),
        sa.Column("expires_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("(prediction_id IS NULL) <> (owner_id IS NULL)", name="ck_shap_target"),
        sa.CheckConstraint("state IN ('queued','running','ready','failed')", name="ck_shap_state"),
    )
    op.create_index("ix_shap_available", "shap_jobs", ["available_at", "id"],
                    postgresql_where=sa.text("expires_at IS NULL"))
    op.create_index("ix_shap_expiry", "shap_jobs", ["expires_at"])


def downgrade():
    op.drop_table("shap_jobs")
