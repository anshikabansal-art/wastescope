"""create municipal alert digest and audit log tables

Revision ID: 019_municipal_alert_tables
Revises: 018_recompute_momentum_pct
Create Date: 2026-11-20

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '019_municipal_alert_tables'
down_revision: Union[str, None] = '018_recompute_momentum_pct'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'municipal_alert_digest',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('alert_reference', sa.String(length=100), nullable=False),
        sa.Column('reporting_period', sa.String(length=7), nullable=False),
        sa.Column('recipient', sa.String(length=255), nullable=False),
        sa.Column('channel_type', sa.String(length=50), nullable=False, server_default='EMAIL'),
        sa.Column('status', sa.String(length=50), nullable=False, server_default='Draft'),
        sa.Column('status_reason', sa.Text(), nullable=True),
        sa.Column('content_json', sa.Text(), nullable=False),
        sa.Column('approved_by', sa.String(length=100), nullable=True),
        sa.Column('approved_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('dispatched_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('retry_count', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('max_retries', sa.Integer(), nullable=False, server_default='3'),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('alert_reference', name='uq_municipal_alert_reference'),
        sa.UniqueConstraint('reporting_period', 'recipient', name='uq_municipal_alert_period_recipient')
    )
    op.create_index(op.f('ix_municipal_alert_digest_reporting_period'), 'municipal_alert_digest', ['reporting_period'], unique=False)
    op.create_index(op.f('ix_municipal_alert_digest_status'), 'municipal_alert_digest', ['status'], unique=False)

    op.create_table(
        'municipal_alert_audit_log',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('digest_id', sa.Integer(), nullable=False),
        sa.Column('action', sa.String(length=50), nullable=False),
        sa.Column('actor', sa.String(length=100), nullable=False),
        sa.Column('from_status', sa.String(length=50), nullable=True),
        sa.Column('to_status', sa.String(length=50), nullable=True),
        sa.Column('provider_response', sa.Text(), nullable=True),
        sa.Column('details', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['digest_id'], ['municipal_alert_digest.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_municipal_alert_audit_log_digest_id'), 'municipal_alert_audit_log', ['digest_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_municipal_alert_audit_log_digest_id'), table_name='municipal_alert_audit_log')
    op.drop_table('municipal_alert_audit_log')
    op.drop_index(op.f('ix_municipal_alert_digest_status'), table_name='municipal_alert_digest')
    op.drop_index(op.f('ix_municipal_alert_digest_reporting_period'), table_name='municipal_alert_digest')
    op.drop_table('municipal_alert_digest')
