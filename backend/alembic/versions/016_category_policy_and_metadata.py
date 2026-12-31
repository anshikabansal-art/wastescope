"""create grievance_category_policy and boundary_metadata tables

Revision ID: 016_category_policy_and_metadata
Revises: 015_clean_backlog_trend
Create Date: 2026-09-29

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '016_category_policy_and_metadata'
down_revision: Union[str, None] = '015_clean_backlog_trend'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

CATEGORIES = [
    ("Solid Waste (Garbage) Related", True, "ALLOW", "Primary municipal solid waste, garbage dumping, and sweeping grievances."),
    ("Electrical", False, "DENY", "Street lighting, pole issues, electrical distribution infrastructure."),
    ("Road Maintenance(Engg)", False, "DENY", "Road engineering, potholes, drains, construction debris."),
    ("Health Dept", False, "DENY", "Vector control, dengue, public health clinic inspections."),
    ("Forest", False, "DENY", "Tree falls, pruning, horticultural maintenance."),
    ("veterinary", False, "DENY", "Stray animal management, cattle, pigs, dogs."),
    ("Road Infrastructure", False, "DENY", "Road construction and capital engineering works."),
    ("Others", False, "DENY", "Unclassified generic citizen submissions."),
    ("Town Planning", False, "DENY", "Building plan approvals, zoning violations."),
    ("Storm  Water Drain(SWD)", False, "DENY", "Stormwater primary and secondary drain desilting."),
    ("Parks and Play grounds", False, "DENY", "Park play equipment, walking track maintenance."),
    ("Revenue Department", False, "DENY", "Property tax collection, revenue records."),
    ("Advertisement", False, "DENY", "Illegal hoardings, flex banners."),
    ("Sanitation", False, "DENY", "Public toilet maintenance and open urination complaints."),
    ("Lakes", False, "DENY", "Lake encroachment, rejuvenation, water quality."),
    ("Water Crisis", False, "DENY", "Potable water supply scarcity, tanker operations."),
    ("E khata / Khata services", False, "DENY", "Digital land ownership records."),
    ("Traffic Engineer Cell (TEC)", False, "DENY", "Traffic signal timing, lane marking, road signage."),
    ("Markets", False, "DENY", "City market stalls and vendor licensing."),
    ("Optical Fiber Cables (OFC)", False, "DENY", "Telecom cable trenching and overhead wires."),
    ("Information Technology", False, "DENY", "BBMP IT portal and software services."),
    ("Indira Canteen", False, "DENY", "Subsidized food canteen operational issues."),
    ("Plastic", False, "DENY", "Commercial trade ban enforcement on single-use plastic."),
    ("Call Center", False, "DENY", "Sahaaya helpline operator issues."),
    ("Projects Central", False, "DENY", "Major flyover and elevated corridor infrastructure."),
    ("CORONA COVID19", False, "DENY", "Pandemic response and containment protocols."),
    ("Estate", False, "DENY", "Municipal property and civic amenity site management."),
    ("Welfare Schemes", False, "DENY", "Social welfare subsidy disbursement."),
    ("BBMP Election Branch", False, "DENY", "Electoral rolls and polling station administration."),
    ("Education", False, "DENY", "Municipal school maintenance and supplies."),
    ("Property Tax services", False, "DENY", "SAS property tax payment grievances."),
    ("Major Roads", False, "DENY", "Arterial road surface repairs.")
]

def upgrade() -> None:
    # 1. Create grievance_category_policy table
    category_table = op.create_table(
        'grievance_category_policy',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('category_name', sa.String(255), unique=True, nullable=False),
        sa.Column('is_waste_signal', sa.Boolean(), nullable=False, server_default='false'),
        sa.Column('policy_action', sa.String(50), nullable=False),
        sa.Column('rationale', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False)
    )

    # 2. Populate grievance_category_policy
    insert_records = [
        {
            "category_name": cat,
            "is_waste_signal": is_waste,
            "policy_action": action,
            "rationale": rat
        }
        for cat, is_waste, action, rat in CATEGORIES
    ]
    op.bulk_insert(category_table, insert_records)

    # 3. Create boundary_metadata table
    boundary_table = op.create_table(
        'boundary_metadata',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('dataset_name', sa.String(100), unique=True, nullable=False),
        sa.Column('delimitation_year', sa.Integer(), nullable=False),
        sa.Column('total_wards', sa.Integer(), nullable=False),
        sa.Column('source_file', sa.String(255), nullable=False),
        sa.Column('version_tag', sa.String(50), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False)
    )

    # 4. Populate boundary_metadata
    op.bulk_insert(boundary_table, [
        {
            "dataset_name": "bbmp_wards",
            "delimitation_year": 2015,
            "total_wards": 198,
            "source_file": "bbmp_198_wards_2015.kml",
            "version_tag": "BBMP-198-2015",
            "description": "Official 198-ward boundary delimitation for Bruhat Bengaluru Mahanagara Palike (2015/2009-2010 notification). All 198 wards mapped with validated polygons."
        }
    ])

def downgrade() -> None:
    op.drop_table('boundary_metadata')
    op.drop_table('grievance_category_policy')
