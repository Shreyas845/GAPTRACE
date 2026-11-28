"""assessment details (E6, E7 internal records)

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-28 18:00:00.000000
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = '0008'
down_revision: str | None = '0007'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table('assessment_details',
    sa.Column('detail_id', sa.String(length=32), nullable=False),
    sa.Column('engine', sa.String(length=32), nullable=False),
    sa.Column('subject_id', sa.String(length=64), nullable=False),
    sa.Column('label', sa.String(length=40), nullable=True),
    sa.Column('rules_version', sa.String(length=32), nullable=True),
    sa.Column('details', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('run_id', sa.String(length=64), nullable=False),
    sa.Column('is_mock', sa.Boolean(), nullable=False),
    sa.PrimaryKeyConstraint('detail_id', name=op.f('pk_assessment_details'))
    )
    op.create_index(op.f('ix_assessment_details_run_id'), 'assessment_details', ['run_id'],
                    unique=False)
    op.create_index(op.f('ix_assessment_details_subject_id'), 'assessment_details',
                    ['subject_id'], unique=False)
    op.execute("CREATE TRIGGER assessment_details_append_only BEFORE UPDATE OR DELETE ON "
               "assessment_details FOR EACH ROW EXECUTE FUNCTION gaptrace_forbid_mutation()")


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS assessment_details_append_only ON assessment_details")
    op.drop_index(op.f('ix_assessment_details_subject_id'), table_name='assessment_details')
    op.drop_index(op.f('ix_assessment_details_run_id'), table_name='assessment_details')
    op.drop_table('assessment_details')
