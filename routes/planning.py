"""Tenant-scoped CRM, commercial activity, and production planning APIs."""
from datetime import date, datetime, timezone
from math import ceil
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func, insert, select, update

from database.forecast_store import forecasts, model_runs
from database.planning_store import events, leads, production_inputs, sales_activity
from routes.tenant_forecasts import tenant_store

router = APIRouter(prefix="/sql/tenants/{tenant_id}/planning", tags=["Business planning"])


class LeadInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    lead_name: str = Field(min_length=1, max_length=200)
    customer_id: str | None = Field(default=None, max_length=200)
    is_existing_customer: bool
    source: str = Field(min_length=1, max_length=100)
    owner: str = Field(min_length=1, max_length=200)
    stage: Literal["new", "contacted", "qualified", "proposal", "won", "lost"] = "new"
    expected_value: float = Field(default=0, ge=0)
    expected_close_date: date | None = None
    win_reason: str | None = Field(default=None, max_length=1000)
    loss_reason: str | None = Field(default=None, max_length=1000)
    event_id: str | None = Field(default=None, max_length=64)
    notes: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def require_loss_reason(self):
        if self.stage == "lost" and not (self.loss_reason or "").strip():
            raise ValueError("Record a loss_reason when stage is lost")
        if self.stage == "won" and not (self.win_reason or "").strip():
            raise ValueError("Record a win_reason when stage is won")
        return self


class EventInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=200)
    event_type: str = Field(min_length=1, max_length=100)
    start_date: date
    end_date: date | None = None
    budget: float = Field(default=0, ge=0)
    leads_generated: int = Field(default=0, ge=0)
    revenue: float = Field(default=0, ge=0)
    notes: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def date_order(self):
        if self.end_date and self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        return self


class SaleInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    sale_date: date
    product_id: str = Field(min_length=1, max_length=200)
    region: str = Field(min_length=1, max_length=200)
    units: float = Field(gt=0)
    revenue: float = Field(ge=0)
    customer_id: str | None = Field(default=None, max_length=200)
    salesperson: str = Field(min_length=1, max_length=200)
    event_id: str | None = Field(default=None, max_length=64)


class ProductionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    target_date: date
    as_of_date: date
    product_id: str = Field(min_length=1, max_length=200)
    region: str = Field(min_length=1, max_length=200)
    usable_stock: float = Field(ge=0)
    safety_stock: float = Field(ge=0)
    incoming_stock: float = Field(ge=0)
    capacity: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def inventory_date_before_target(self):
        if self.target_date < date.today():
            raise ValueError("target_date is in the past; upload current sales history before production planning")
        if self.as_of_date > self.target_date:
            raise ValueError("as_of_date must be on or before target_date")
        return self


def _list(store, table, tenant_id, sort_column, limit):
    with store.engine.connect() as connection:
        rows = connection.execute(select(table).where(table.c.tenant_id == tenant_id)
                                  .order_by(sort_column.desc()).limit(limit)).mappings()
        return [dict(row) for row in rows]


@router.get("/overview")
def overview(tenant_id: str, store=Depends(tenant_store)):
    with store.engine.connect() as connection:
        lead_rows = connection.execute(select(leads.c.stage, func.count().label("count"))
                                       .where(leads.c.tenant_id == tenant_id)
                                       .group_by(leads.c.stage)).all()
        sale_summary = connection.execute(select(func.count().label("count"),
                                                 func.coalesce(func.sum(sales_activity.c.revenue), 0).label("revenue"),
                                                 func.coalesce(func.sum(sales_activity.c.units), 0).label("units"))
                                          .where(sales_activity.c.tenant_id == tenant_id)).mappings().one()
        open_pipeline = connection.execute(select(func.coalesce(func.sum(leads.c.expected_value), 0))
                                           .where(leads.c.tenant_id == tenant_id,
                                                  leads.c.stage.notin_(["won", "lost"]))).scalar_one()
        event_count = connection.execute(select(func.count()).select_from(events)
                                         .where(events.c.tenant_id == tenant_id)).scalar_one()
        forecast_rows = [dict(row) for row in connection.execute(
            select(forecasts).where(forecasts.c.tenant_id == tenant_id)
            .order_by(forecasts.c.target_date, forecasts.c.product_id, forecasts.c.region)
            .limit(1000)).mappings()]
        recent_leads = [dict(row) for row in connection.execute(
            select(leads).where(leads.c.tenant_id == tenant_id)
            .order_by(leads.c.updated_at.desc()).limit(8)).mappings()]
        recent_events = [dict(row) for row in connection.execute(
            select(events).where(events.c.tenant_id == tenant_id)
            .order_by(events.c.start_date.desc()).limit(5)).mappings()]
        outcome_rows = connection.execute(select(leads.c.is_existing_customer, leads.c.stage,
                                                  func.count().label("count"))
                                          .where(leads.c.tenant_id == tenant_id,
                                                 leads.c.stage.in_(["won", "lost"]))
                                          .group_by(leads.c.is_existing_customer, leads.c.stage)).all()
        source_rows = connection.execute(select(leads.c.source, leads.c.stage,
                                                func.count().label("count"))
                                         .where(leads.c.tenant_id == tenant_id,
                                                leads.c.stage.in_(["won", "lost"]))
                                         .group_by(leads.c.source, leads.c.stage)).all()
        reason_rows = connection.execute(select(leads.c.stage, leads.c.win_reason,
                                                 leads.c.loss_reason, func.count().label("count"))
                                         .where(leads.c.tenant_id == tenant_id,
                                                leads.c.stage.in_(["won", "lost"]))
                                         .group_by(leads.c.stage, leads.c.win_reason, leads.c.loss_reason)).all()
    stages = {row.stage: row.count for row in lead_rows}
    outcomes = stages.get("won", 0) + stages.get("lost", 0)
    return {
        "lead_count": sum(stages.values()), "lead_stages": stages,
        "win_rate": stages.get("won", 0) / outcomes if outcomes else None,
        "open_pipeline_value": float(open_pipeline),
        "sales_count": sale_summary["count"], "sales_revenue": float(sale_summary["revenue"]),
        "sales_units": float(sale_summary["units"]), "event_count": event_count,
        "customer_outcomes": [{"customer_type": "existing" if row.is_existing_customer else "new",
                               "stage": row.stage, "count": row.count} for row in outcome_rows],
        "source_outcomes": [{"source": row.source, "stage": row.stage, "count": row.count}
                            for row in source_rows],
        "outcome_reasons": [{"stage": row.stage, "reason": row.win_reason if row.stage == "won" else row.loss_reason,
                             "count": row.count} for row in reason_rows
                            if (row.win_reason if row.stage == "won" else row.loss_reason)],
        "forecast_count": len(forecast_rows), "forecasts": forecast_rows,
        "recent_leads": recent_leads, "recent_events": recent_events,
    }


@router.get("/leads")
def list_leads(tenant_id: str, limit: int = Query(100, ge=1, le=1000), store=Depends(tenant_store)):
    return _list(store, leads, tenant_id, leads.c.updated_at, limit)


@router.post("/leads", status_code=201)
def create_lead(tenant_id: str, request: LeadInput, store=Depends(tenant_store)):
    now = datetime.now(timezone.utc)
    with store.engine.begin() as connection:
        known_customer = bool(request.customer_id and connection.execute(select(sales_activity.c.sale_id).where(
            sales_activity.c.tenant_id == tenant_id,
            sales_activity.c.customer_id == request.customer_id).limit(1)).first())
        record = {**request.model_dump(), "lead_id": uuid4().hex, "tenant_id": tenant_id,
                  "is_existing_customer": int(known_customer or request.is_existing_customer),
                  "created_at": now, "updated_at": now}
        connection.execute(insert(leads).values(**record))
    return record


@router.put("/leads/{lead_id}")
def update_lead(tenant_id: str, lead_id: str, request: LeadInput, store=Depends(tenant_store)):
    record = {**request.model_dump(), "is_existing_customer": int(request.is_existing_customer),
              "updated_at": datetime.now(timezone.utc)}
    with store.engine.begin() as connection:
        result = connection.execute(update(leads).where(leads.c.tenant_id == tenant_id,
            leads.c.lead_id == lead_id).values(**record))
    if not result.rowcount:
        raise HTTPException(404, "Lead not found for this tenant")
    return {"lead_id": lead_id, "tenant_id": tenant_id, **record}


@router.get("/events")
def list_events(tenant_id: str, limit: int = Query(100, ge=1, le=1000), store=Depends(tenant_store)):
    return _list(store, events, tenant_id, events.c.start_date, limit)


@router.post("/events", status_code=201)
def create_event(tenant_id: str, request: EventInput, store=Depends(tenant_store)):
    record = {**request.model_dump(), "event_id": uuid4().hex, "tenant_id": tenant_id,
              "created_at": datetime.now(timezone.utc)}
    with store.engine.begin() as connection:
        connection.execute(insert(events).values(**record))
    return record


@router.get("/sales")
def list_sales(tenant_id: str, limit: int = Query(100, ge=1, le=1000), store=Depends(tenant_store)):
    return _list(store, sales_activity, tenant_id, sales_activity.c.sale_date, limit)


@router.post("/sales", status_code=201)
def create_sale(tenant_id: str, request: SaleInput, store=Depends(tenant_store)):
    record = {**request.model_dump(), "sale_id": uuid4().hex, "tenant_id": tenant_id,
              "created_at": datetime.now(timezone.utc)}
    with store.engine.begin() as connection:
        connection.execute(insert(sales_activity).values(**record))
    return record


@router.get("/forecasts")
def planning_forecasts(tenant_id: str, product_id: str | None = None, region: str | None = None,
                       limit: int = Query(500, ge=1, le=1000), store=Depends(tenant_store)):
    query = select(forecasts).where(forecasts.c.tenant_id == tenant_id)
    if product_id:
        query = query.where(forecasts.c.product_id == product_id)
    if region:
        query = query.where(forecasts.c.region == region)
    with store.engine.connect() as connection:
        return [dict(row) for row in connection.execute(query.order_by(
            forecasts.c.target_date, forecasts.c.product_id, forecasts.c.region).limit(limit)).mappings()]


@router.post("/production/calculate")
def calculate_production(tenant_id: str, request: ProductionInput, store=Depends(tenant_store)):
    with store.engine.begin() as connection:
        forecast = connection.execute(select(forecasts).join(model_runs,
            (model_runs.c.tenant_id == forecasts.c.tenant_id) &
            (model_runs.c.run_id == forecasts.c.run_id)).where(
            forecasts.c.tenant_id == tenant_id,
            forecasts.c.target_date == request.target_date,
            forecasts.c.product_id == request.product_id,
            forecasts.c.region == request.region,
        ).order_by(model_runs.c.trained_at.desc()).limit(1)).mappings().first()
        if forecast is None:
            raise HTTPException(404, "No saved forecast for this product, region and target date")
        gross_need = float(forecast["predicted_units"]) + request.safety_stock
        net_need = max(0.0, gross_need - request.usable_stock - request.incoming_stock)
        planned_units = ceil(net_need)
        capacity = request.capacity
        record = {"input_id": uuid4().hex, "tenant_id": tenant_id, **request.model_dump(),
                  "created_at": datetime.now(timezone.utc)}
        connection.execute(insert(production_inputs).values(**record))
    return {
        "tenant_id": tenant_id, "product_id": request.product_id, "region": request.region,
        "target_date": request.target_date, "forecast_units": float(forecast["predicted_units"]),
        "safety_stock": request.safety_stock, "usable_stock": request.usable_stock,
        "incoming_stock": request.incoming_stock, "production_units": planned_units,
        "capacity": capacity,
        "capacity_shortfall": max(0, planned_units - capacity) if capacity is not None else None,
        "run_id": forecast["run_id"],
    }
