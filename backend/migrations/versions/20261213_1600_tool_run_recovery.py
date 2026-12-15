"""tool run recovery fields

Revision ID: b81c4f92a3e1
Revises: fa850313b768
"""

import sqlalchemy as sa
from alembic import op

revision = "b81c4f92a3e1"
down_revision = "fa850313b768"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tool_runs", sa.Column("failure_kind", sa.String(length=32), nullable=True))
    op.add_column("tool_runs", sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("tool_runs", "recorded_at")
    op.drop_column("tool_runs", "failure_kind")
