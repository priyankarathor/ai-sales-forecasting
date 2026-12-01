"""Tenant registration and SQL snapshot APIs; model training stays in the worker."""
from dataclasses import asdict
import hmac
from io import BytesIO
import json
import logging
import os
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.security import APIKeyHeader
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ml.forecasting.config import TenantConfig

router = APIRouter(prefix="/sql", tags=["PostgreSQL forecasting"])
api_key = APIKeyHeader(name="X-Tenant-Key", auto_error=False)
super_admin_key = APIKeyHeader(name="X-Super-Admin-Key", auto_error=False)
logger = logging.getLogger(__name__)


class CompanyRegistration(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    tenant_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    company_name: str = Field(min_length=1, max_length=200)


class CSVOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mapping: dict[str, str] = Field(default_factory=lambda: {
        "date": "sale_date", "product": "product_id", "region": "region", "quantity": "quantity_sold"})
    frequency: Literal["D", "MS"] = "MS"
    horizon: int = Field(default=3, ge=1, le=30)
    backtest_folds: int = Field(default=2, ge=2, le=5)
    candidate_models: list[Literal["linear", "ridge", "random_forest", "hist_gb", "xgboost", "ensemble"]] = Field(
        default_factory=lambda: ["linear", "ridge", "random_forest", "hist_gb", "xgboost", "ensemble"], min_length=1)
    returns_policy: Literal["reject", "exclude", "subtract"] = "reject"
    source_grain: Literal["period", "transaction"] = "period"

    @field_validator("mapping")
    @classmethod
    def validate_mapping(cls, value):
        if set(value) - {"date", "product", "region", "quantity", "record_id"}:
            raise ValueError("Unknown mapping fields")
        if any(not column.strip() for column in value.values()) or len(set(value.values())) != len(value):
            raise ValueError("Mapping requires distinct, nonblank source columns")
        return value

    def worker_config(self, tenant_id):
        return TenantConfig(tenant_id=tenant_id, source={"type": "csv"}, **self.model_dump())


class SavedMapping(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    mapping_name: str = Field(min_length=1, max_length=100)
    options: CSVOptions


class ProductCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    product_id: str = Field(min_length=1, max_length=200)
    product_name: str = Field(min_length=1, max_length=300)
    details: dict = Field(default_factory=dict)


def get_store():
    store = None
    try:
        from database.forecast_store import ForecastStore
        from sqlalchemy.exc import SQLAlchemyError
        store = ForecastStore()
    except (ImportError, ValueError):
        raise HTTPException(503, "Configure FORECAST_DATABASE_URL and install the forecast-worker extra") from None
    try:
        yield store
    except SQLAlchemyError:
        logger.exception("SQL forecasting request failed")
        raise HTTPException(503, "Database unavailable; check connection and run the worker init command") from None
    finally:
        store.engine.dispose()


def tenant_store(tenant_id: str, key: Annotated[str | None, Depends(api_key)],
                 store=Depends(get_store)):
    if not key or not store.authenticate(tenant_id, key):
        raise HTTPException(401, "Invalid tenant ID or X-Tenant-Key")
    return store


def require_super_admin(key: Annotated[str | None, Depends(super_admin_key)]):
    from dotenv import load_dotenv
    load_dotenv()
    expected = os.getenv("SUPER_ADMIN_API_KEY", "").strip()
    if not expected:
        raise HTTPException(503, "Super-admin access is not configured")
    if not key or not hmac.compare_digest(key, expected):
        raise HTTPException(401, "Invalid super-admin key")


@router.post("/tenants", status_code=201)
def register_company(request: CompanyRegistration, _: Annotated[None, Depends(require_super_admin)],
                     store=Depends(get_store)):
    from sqlalchemy.exc import IntegrityError
    try:
        return store.register_tenant(request.tenant_id, request.company_name)
    except IntegrityError:
        raise HTTPException(409, "Tenant ID already exists; choose a different ID") from None


@router.get("/tenants")
def list_companies(_: Annotated[None, Depends(require_super_admin)], store=Depends(get_store)):
    """List companies for the super-admin company selector."""
    return store.list_tenants()


@router.post("/tenants/{tenant_id}/upload-csv", status_code=201)
def upload_csv(tenant_id: str, file: Annotated[UploadFile, File()],
               options: Annotated[str, Form()] = "{}",
               mapping_name: Annotated[str | None, Form()] = None,
               store=Depends(tenant_store)):
    suffix = file.filename.lower().rsplit(".", 1)[-1] if file.filename and "." in file.filename else ""
    if suffix not in {"csv", "xlsx"}:
        raise HTTPException(400, "Upload a UTF-8 .csv or .xlsx file")
    try:
        options_data = json.loads(options)
        if not isinstance(options_data, dict):
            raise ValueError("options must be a JSON object")
        if mapping_name:
            saved = store.get_mapping(tenant_id, mapping_name)
            if saved is None:
                raise ValueError("Saved mapping not found for this company")
            # Per-upload options can override mapping defaults when supplied.
            options_data = {**saved, **options_data}
        cfg = CSVOptions.model_validate(options_data).worker_config(tenant_id)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from None
    content = file.file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "CSV upload exceeds 10 MiB")
    try:
        frame = (pd.read_csv(BytesIO(content), dtype=str, keep_default_na=False, encoding="utf-8-sig")
                 if suffix == "csv" else pd.read_excel(BytesIO(content), dtype=str, keep_default_na=False))
    except (ValueError, UnicodeError, pd.errors.ParserError, ImportError) as exc:
        raise HTTPException(422, "Invalid or empty CSV/XLSX file") from None
    if frame.empty:
        raise HTTPException(422, "CSV contains no data rows")
    load_id = uuid4().hex
    job_id = uuid4().hex
    # All columns are preserved, including fields unused by the demand model.
    from ml.forecasting.worker import clean_load
    try:
        with store.tenant_lock(tenant_id):
            store.save_raw(tenant_id, load_id, frame.to_dict("records"), config=asdict(cfg))
            quality = clean_load(cfg, store, load_id)
            store.enqueue_training(tenant_id, load_id, job_id)
    except ValueError as exc:
        raise HTTPException(422, {"load_id": load_id, "message": str(exc),
                                  "raw_data_preserved": True}) from None
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None
    return {"tenant_id": tenant_id, "load_id": load_id, "status": "clean", "quality": quality,
            "mapping_name": mapping_name, "training_job_id": job_id, "training_status": "queued"}


@router.post("/tenants/{tenant_id}/mappings", status_code=200)
def save_mapping(tenant_id: str, request: SavedMapping, store=Depends(tenant_store)):
    return store.save_mapping(tenant_id, request.mapping_name, request.options.model_dump())


@router.get("/tenants/{tenant_id}/mappings")
def list_mappings(tenant_id: str, store=Depends(tenant_store)):
    return store.list_mappings(tenant_id)


@router.post("/tenants/{tenant_id}/products", status_code=201)
def add_product(tenant_id: str, request: ProductCreate, store=Depends(tenant_store)):
    from sqlalchemy.exc import IntegrityError
    try:
        return store.add_product(tenant_id, request.product_id, request.product_name, request.details)
    except IntegrityError:
        raise HTTPException(409, "Product ID already exists for this company") from None


@router.get("/tenants/{tenant_id}/products")
def list_products(tenant_id: str, limit: int = Query(100, ge=1, le=1000),
                  offset: int = Query(0, ge=0), store=Depends(tenant_store)):
    return store.list_products(tenant_id, limit, offset)


@router.get("/tenants/{tenant_id}/loads")
def list_loads(tenant_id: str, limit: int = Query(100, ge=1, le=1000),
               offset: int = Query(0, ge=0), store=Depends(tenant_store)):
    return store.list_loads(tenant_id, limit, offset)


@router.get("/tenants/{tenant_id}/runs")
def list_runs(tenant_id: str, limit: int = Query(100, ge=1, le=1000),
              offset: int = Query(0, ge=0), store=Depends(tenant_store)):
    return store.list_runs(tenant_id, limit, offset)


@router.get("/tenants/{tenant_id}/training-jobs/{job_id}")
def training_job(tenant_id: str, job_id: str, store=Depends(tenant_store)):
    result = store.get_training_job(tenant_id, job_id)
    if result is None:
        raise HTTPException(404, "Training job not found for this tenant")
    return result


@router.get("/tenants/{tenant_id}/loads/{load_id}/raw")
def raw_details(tenant_id: str, load_id: str, limit: int = Query(100, ge=1, le=1000),
                offset: int = Query(0, ge=0), store=Depends(tenant_store)):
    rows = store.read_raw_page(tenant_id, load_id, limit, offset)
    if rows is None:
        raise HTTPException(404, "Load not found for this tenant")
    return rows


@router.get("/tenants/{tenant_id}/predictions")
def predictions(tenant_id: str, run_id: str | None = None,
                limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                store=Depends(tenant_store)):
    return store.read_forecasts(tenant_id, run_id, limit, offset)
