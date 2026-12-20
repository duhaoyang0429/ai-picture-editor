"""agent_runs goal_state column for Phase 2.2 multimodal goal-driven execution

Revision ID: c42d9e81f70a
Revises: b81c4f92a3e1
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "c42d9e81f70a"
down_revision = "b81c4f92a3e1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "agent_runs",
        sa.Column("goal_state", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("agent_runs", "goal_state")
