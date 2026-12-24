"""Keep pending stream output with the transaction that produced it."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005_stream_delivery"
down_revision = "0004_shap_jobs"
branch_labels = None
depends_on = None


def upgrade():
    data = sa.JSON().with_variant(JSONB(), "postgresql")
    op.create_table(
        "stream_deliveries",
        sa.Column("transaction_ref", sa.String(64),
                  sa.ForeignKey("transactions.transaction_ref", ondelete="CASCADE"), primary_key=True),
        sa.Column("messages", data, nullable=False),
        sa.Column("dashboard", data, nullable=False),
    )


def downgrade():
    op.drop_table("stream_deliveries")
