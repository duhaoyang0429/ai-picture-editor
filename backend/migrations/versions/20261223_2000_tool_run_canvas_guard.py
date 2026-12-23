"""Persist the dispatch-time canvas precondition on each edit."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "e52ab9b03741"
down_revision = "c42d9e81f70a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tool_runs", sa.Column("canvas_guard", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("tool_runs", "canvas_guard")
