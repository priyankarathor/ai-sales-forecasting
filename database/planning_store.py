"""Tenant-scoped CRM and operations tables for the planning MVP."""
from sqlalchemy import (Column, Date, DateTime, Float, ForeignKeyConstraint, Index,
                        Integer, String, Table)

from database.forecast_store import metadata, tenants


leads = Table(
    "business_leads", metadata,
    Column("lead_id", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("lead_name", String, nullable=False),
    Column("customer_id", String),
    Column("is_existing_customer", Integer, nullable=False),
    Column("source", String, nullable=False),
    Column("owner", String, nullable=False),
    Column("stage", String, nullable=False),
    Column("expected_value", Float, nullable=False),
    Column("expected_close_date", Date),
    Column("win_reason", String),
    Column("loss_reason", String),
    Column("event_id", String),
    Column("notes", String),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    ForeignKeyConstraint(["tenant_id"], [tenants.c.tenant_id]),
)
Index("idx_business_leads_tenant_stage", leads.c.tenant_id, leads.c.stage)

events = Table(
    "business_events", metadata,
    Column("event_id", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("title", String, nullable=False),
    Column("event_type", String, nullable=False),
    Column("start_date", Date, nullable=False),
    Column("end_date", Date),
    Column("budget", Float, nullable=False),
    Column("leads_generated", Integer, nullable=False),
    Column("revenue", Float, nullable=False),
    Column("notes", String),
    Column("created_at", DateTime(timezone=True), nullable=False),
    ForeignKeyConstraint(["tenant_id"], [tenants.c.tenant_id]),
)
Index("idx_business_events_tenant_date", events.c.tenant_id, events.c.start_date)

sales_activity = Table(
    "business_sales_activity", metadata,
    Column("sale_id", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("sale_date", Date, nullable=False),
    Column("product_id", String, nullable=False),
    Column("region", String, nullable=False),
    Column("units", Float, nullable=False),
    Column("revenue", Float, nullable=False),
    Column("customer_id", String),
    Column("salesperson", String, nullable=False),
    Column("event_id", String),
    Column("created_at", DateTime(timezone=True), nullable=False),
    ForeignKeyConstraint(["tenant_id"], [tenants.c.tenant_id]),
)
Index("idx_business_sales_tenant_date", sales_activity.c.tenant_id, sales_activity.c.sale_date)

production_inputs = Table(
    "production_inputs", metadata,
    Column("input_id", String, primary_key=True),
    Column("tenant_id", String, nullable=False),
    Column("as_of_date", Date, nullable=False),
    Column("product_id", String, nullable=False),
    Column("region", String, nullable=False),
    Column("usable_stock", Float, nullable=False),
    Column("safety_stock", Float, nullable=False),
    Column("incoming_stock", Float, nullable=False),
    Column("capacity", Float),
    Column("created_at", DateTime(timezone=True), nullable=False),
    ForeignKeyConstraint(["tenant_id"], [tenants.c.tenant_id]),
)
