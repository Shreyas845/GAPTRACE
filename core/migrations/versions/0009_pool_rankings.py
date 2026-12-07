"""pool rankings (stored closure-pool passage rankings, D-186)

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-07 21:00:00.000000
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0009'
down_revision: str | None = '0008'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('pool_rankings',
    sa.Column('ranking_id', sa.String(length=32), nullable=False),
    sa.Column('pool_id', sa.String(length=32), nullable=False),
    sa.Column('condition_id', sa.String(length=64), nullable=False),
    sa.Column('as_of', sa.Date(), nullable=False),
    sa.Column('k', sa.Integer(), nullable=False),
    sa.Column('ranking_version', sa.String(length=32), nullable=False),
    sa.Column('embedder_model', sa.String(length=128), nullable=False),
    sa.Column('reranker_model', sa.String(length=128), nullable=False),
    sa.Column('dense_ids', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('ranked', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('run_id', sa.String(length=64), nullable=False),
    sa.Column('is_mock', sa.Boolean(), nullable=False),
    sa.PrimaryKeyConstraint('ranking_id', name=op.f('pk_pool_rankings'))
    )
    op.create_index(op.f('ix_pool_rankings_pool_id'), 'pool_rankings', ['pool_id'],
                    unique=False)
    op.create_index(op.f('ix_pool_rankings_run_id'), 'pool_rankings', ['run_id'], unique=False)
    op.execute("CREATE TRIGGER pool_rankings_append_only BEFORE UPDATE OR DELETE ON "
               "pool_rankings FOR EACH ROW EXECUTE FUNCTION gaptrace_forbid_mutation()")


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS pool_rankings_append_only ON pool_rankings")
    op.drop_index(op.f('ix_pool_rankings_run_id'), table_name='pool_rankings')
    op.drop_index(op.f('ix_pool_rankings_pool_id'), table_name='pool_rankings')
    op.drop_table('pool_rankings')
