"""standardize ward name suffix capitalization (ward -> Ward)

Revision ID: 017_standardize_ward_names
Revises: 016_category_policy_and_metadata
Create Date: 2026-09-29

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '017_standardize_ward_names'
down_revision: Union[str, None] = '016_category_policy_and_metadata'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

WARD_STANDARDIZATION = [
    ("Maruthi Mandir ward", "Maruthi Mandir Ward"),
    ("Jnana Bharathi ward", "Jnana Bharathi Ward"),
    ("Gali Anjenaya Temple ward", "Gali Anjenaya Temple Ward"),
    ("Vidyapeeta ward", "Vidyapeeta Ward"),
    ("Ganesh Mandir ward", "Ganesh Mandir Ward"),
    ("Banashankari Temple ward", "Banashankari Temple Ward"),
]

def upgrade() -> None:
    conn = op.get_bind()

    # Pre-check verification
    pre_joined = conn.execute(
        sa.text("SELECT count(*) FROM grievance g JOIN ward w ON g.ward_name_canonical = w.ward_name;")
    ).scalar()
    pre_null = conn.execute(
        sa.text("SELECT count(*) FROM grievance WHERE ward_name_canonical IS NULL;")
    ).scalar()

    if pre_joined != 320671 or pre_null != 5485:
        raise RuntimeError(
            f"Pre-migration join count failure! Expected joined=320671, null=5485. Got joined={pre_joined}, null={pre_null}."
        )

    # In same transaction: update ward, grievance, ward_features
    for old_name, new_name in WARD_STANDARDIZATION:
        conn.execute(
            sa.text("UPDATE ward SET ward_name = :new_name WHERE ward_name = :old_name;"),
            {"new_name": new_name, "old_name": old_name}
        )
        conn.execute(
            sa.text("UPDATE grievance SET ward_name_canonical = :new_name WHERE ward_name_canonical = :old_name;"),
            {"new_name": new_name, "old_name": old_name}
        )
        conn.execute(
            sa.text("UPDATE ward_features SET ward_name = :new_name WHERE ward_name = :old_name;"),
            {"new_name": new_name, "old_name": old_name}
        )

    # Post-check verification in SAME transaction
    post_joined = conn.execute(
        sa.text("SELECT count(*) FROM grievance g JOIN ward w ON g.ward_name_canonical = w.ward_name;")
    ).scalar()
    post_null = conn.execute(
        sa.text("SELECT count(*) FROM grievance WHERE ward_name_canonical IS NULL;")
    ).scalar()

    if post_joined != 320671 or post_null != 5485:
        raise RuntimeError(
            f"Post-migration join count mismatch! STOP IMMEDIATELY. Expected joined=320671, null=5485. Got joined={post_joined}, null={post_null}."
        )

def downgrade() -> None:
    conn = op.get_bind()

    for old_name, new_name in WARD_STANDARDIZATION:
        conn.execute(
            sa.text("UPDATE ward SET ward_name = :old_name WHERE ward_name = :new_name;"),
            {"new_name": new_name, "old_name": old_name}
        )
        conn.execute(
            sa.text("UPDATE grievance SET ward_name_canonical = :old_name WHERE ward_name_canonical = :new_name;"),
            {"new_name": new_name, "old_name": old_name}
        )
        conn.execute(
            sa.text("UPDATE ward_features SET ward_name = :old_name WHERE ward_name = :new_name;"),
            {"new_name": new_name, "old_name": old_name}
        )
