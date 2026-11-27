"""File-driven monthly sales forecasting and raw-material planning.

Run with ``python -m ml.sales_file_pipeline --input-dir data/uploads``. The
pipeline profiles every CSV/Excel table first, asks before resolving ambiguous
dates/gaps/wastage, and writes a multi-sheet workbook without altering inputs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SUPPORTED = {".csv", ".xlsx", ".xls", ".xlsm"}
CHUNK_ROWS = 100_000
RANDOM_STATE = 42
HOLDOUT_MONTHS = 3
MAX_VALIDATION_ORIGINS = 6
ID_ALIASES = {
    "product": ("product_id", "productid", "sku", "item_id", "product_code", "finished_good_id"),
    "market": ("country_id", "country", "region", "market", "market_id", "store_id", "location"),
    "material": ("rm_id", "raw_material_id", "raw_material", "material_id", "component_id", "ingredient_id"),
    "date": ("month", "sale_date", "date", "period", "order_date", "transaction_date"),
    "target": ("units_sold", "sold_units", "sales_qty", "quantity_sold", "qty_sold", "units", "quantity", "demand_units"),
    "bom_qty": ("qty_per_unit", "quantity_per_unit", "usage_per_unit", "recipe_qty", "component_qty", "material_qty_per_product", "quantity_per_finished_unit", "qty_unit", "qty"),
    "stock": ("current_stock", "stock_on_hand", "on_hand", "available_stock", "stock_qty", "quantity_on_hand", "stock"),
    "minimum_stock": ("minimum_stock", "min_stock", "safety_stock", "reorder_level", "minimum_level"),
    "capacity": ("capacity_per_month", "monthly_capacity", "capacity_units_month", "max_monthly_units", "capacity"),
}
ROLE_WORDS = {
    "sales": ("sales", "sale", "demand", "transaction", "orders"),
    "product_master": ("product", "sku", "finished_good"),
    "bom": ("bom", "recipe", "bill_of_material", "component"),
    "inventory": ("stock", "inventory", "warehouse", "on_hand"),
    "raw_materials": ("raw_material", "material_master", "materials"),
    "currency_rates": ("currency", "exchange_rate", "fx_rate"),
    "shipping_duty": ("shipping", "duty", "tariff", "freight"),
    "fixed_costs": ("fixed_cost", "overhead", "labour_cost", "labor_cost"),
    "countries": ("country", "market", "region"),
    "festival_calendar": ("festival", "holiday", "calendar"),
}


class NeedsInput(ValueError):
    """A concise question the caller must answer before assumptions are made."""


@dataclass
class Table:
    name: str
    source: str
    sheet: str | None
    frame: pd.DataFrame
    role: str = "unknown"
    columns: dict[str, str] | None = None


def _safe_sample(frame: pd.DataFrame) -> list[dict[str, Any]]:
    sample = frame.head(3).copy()
    private = re.compile(r"(name|email|phone|mobile|address|person|customer.?id|employee.?id|contact|ssn)", re.I)
    for col in sample.columns:
        if private.search(str(col)):
            sample[col] = "<redacted>"
    return json.loads(sample.to_json(orient="records", date_format="iso", default_handler=str))


def _read_csv(path: Path) -> pd.DataFrame:
    errors = []
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            chunks = pd.read_csv(path, encoding=encoding, dtype="string", chunksize=CHUNK_ROWS,
                                 low_memory=False)
            return pd.concat(chunks, ignore_index=True) if not isinstance(chunks, pd.DataFrame) else chunks
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
            errors.append(f"{encoding}: {exc}")
    raise ValueError(f"Could not read {path.name}: {'; '.join(errors)}")


def load_tables(paths: list[Path]) -> list[Table]:
    tables: list[Table] = []
    for path in paths:
        if path.suffix.lower() == ".csv":
            tables.append(Table(path.stem, str(path), None, _read_csv(path)))
        else:
            book = pd.ExcelFile(path)
            for sheet in book.sheet_names:
                frame = pd.read_excel(book, sheet_name=sheet, dtype=object)
                tables.append(Table(f"{path.stem}::{sheet}", str(path), sheet, frame))
    if not tables:
        raise ValueError("No readable CSV or Excel sheets were found")
    return tables


def _norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _find_column(frame: pd.DataFrame, semantic: str, *, required: bool = False) -> str | None:
    aliases = {_norm(item): item for item in ID_ALIASES[semantic]}
    cols = list(frame.columns)
    normalized = {_norm(col): col for col in cols}
    exact = [normalized[a] for a in aliases if a in normalized]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise NeedsInput(f"Which column is the {semantic} field? Candidates: {', '.join(map(str, exact))}")
    partial = [col for norm, col in normalized.items()
               if any(len(alias) > 3 and (alias in norm or norm in alias) for alias in aliases)]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise NeedsInput(f"Which column is the {semantic} field? Candidates: {', '.join(map(str, partial))}")
    if required:
        raise NeedsInput(f"Which column is the {semantic} field in {', '.join(map(str, cols))}?")
    return None


def _prompt_column(frame: pd.DataFrame, semantic: str, *, required: bool = False) -> str | None:
    try:
        return _find_column(frame, semantic, required=required)
    except NeedsInput as exc:
        answer = input(f"{exc} ").strip()
        selected = [col for col in frame.columns if str(col).casefold() == answer.casefold()]
        if len(selected) != 1:
            raise NeedsInput(f"Please enter one exact column name from: {', '.join(map(str, frame.columns))}")
        return str(selected[0])


def detect_roles(tables: list[Table]) -> list[dict[str, Any]]:
    for table in tables:
        name = _norm(table.name)
        columns = {_norm(col) for col in table.frame.columns}
        matches = [role for role, words in ROLE_WORDS.items()
                   if any(_norm(word) in name for word in words)]
        has = lambda *words: any(_norm(word) in columns for word in words)
        if has("product_id", "sku", "item_id") and has("capacity_per_month", "monthly_capacity", "capacity"):
            table.role = "product_master"
        elif has("product_id", "sku", "item_id") and has("qty_per_unit", "quantity_per_unit", "usage_per_unit") and has("rm_id", "raw_material_id", "material_id"):
            table.role = "bom"
        elif has("rm_id", "raw_material_id", "material_id") and has("current_stock", "stock_on_hand", "available_stock", "stock_qty", "stock"):
            table.role = "inventory"
        elif has("currency") and has("rate_to_inr", "exchange_rate", "fx_rate"):
            table.role = "currency_rates"
        elif has("shipping_per_unit", "freight_per_unit") or (has("shipping", "freight") and has("import_duty", "import_duty_pct", "duty_pct")):
            table.role = "shipping_duty"
        elif "fixed" in name or "overhead" in name or (has("cost_type", "cost_name") and has("amount", "cost_amount")):
            table.role = "fixed_costs"
        elif has("festival", "holiday") and has("date", "month", "festival_date"):
            table.role = "festival_calendar"
        elif has("rm_id", "raw_material_id", "material_id") and has("currency"):
            table.role = "raw_materials"
        elif has("country_id", "country_code") and has("country_name", "country"):
            table.role = "countries"
        try:
            date_col = _find_column(table.frame, "date")
            target_col = _find_column(table.frame, "target")
            product_col = _find_column(table.frame, "product")
        except NeedsInput:
            date_col = target_col = product_col = None
            dateish = any(any(alias in col or col in alias for alias in map(_norm, ID_ALIASES["date"])) for col in columns)
            productish = any(any(alias in col or col in alias for alias in map(_norm, ID_ALIASES["product"])) for col in columns)
            targetish = any(any(alias in col or col in alias for alias in map(_norm, ID_ALIASES["target"])) for col in columns)
            if dateish and productish and targetish:
                table.role = "sales"
        if date_col and target_col and product_col:
            table.role = "sales"
            table.columns = {"date": str(date_col), "target": str(target_col), "product": str(product_col)}
            try:
                market = _find_column(table.frame, "market")
            except NeedsInput:
                market = None
            if market:
                table.columns["market"] = str(market)
        elif table.role == "unknown" and matches:
            table.role = matches[0]
        table.columns = table.columns or {}
    return [{"table": t.name, "role": t.role, "rows": len(t.frame),
             "columns": ", ".join(map(str, t.frame.columns)), "detected_fields": json.dumps(t.columns)}
            for t in tables]


def table_profiles(tables: list[Table]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary, columns = [], []
    for table in tables:
        frame = table.frame
        summary.append({"table": table.name, "source": Path(table.source).name, "sheet": table.sheet,
                        "role": table.role, "rows": len(frame), "columns": len(frame.columns),
                        "duplicate_rows": int(frame.duplicated().sum()),
                        "sample_3_rows": json.dumps(_safe_sample(frame), ensure_ascii=False)})
        for col in frame.columns:
            series = frame[col]
            inferred = str(series.dtype)
            if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
                numeric = pd.to_numeric(series, errors="coerce")
                present = int(series.notna().sum())
                if present and int(numeric.notna().sum()) == present:
                    inferred = "numeric-int64" if np.equal(np.mod(numeric.dropna(), 1), 0).all() else "numeric-float64"
            columns.append({"table": table.name, "column": str(col), "dtype": str(series.dtype),
                            "inferred_dtype": inferred,
                            "missing_count": int(frame[col].isna().sum()),
                            "missing_pct": round(float(frame[col].isna().mean() * 100), 3),
                            "unique_values": int(frame[col].nunique(dropna=True))})
    return pd.DataFrame(summary), pd.DataFrame(columns)


def _ambiguous_date_order(values: pd.Series) -> bool:
    strings = values.dropna().astype(str).head(100)
    for value in strings:
        match = re.match(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})$", value.strip())
        if match:
            first, second = int(match.group(1)), int(match.group(2))
            if first <= 12 and second <= 12:
                return True
    return False


def _coerce_dates(values: pd.Series, day_first: bool | None) -> pd.Series:
    if day_first is None and _ambiguous_date_order(values):
        answer = input("I found dates such as 03/04/2025. Is this day/month/year? (yes/no): ").strip().casefold()
        if answer not in {"yes", "y", "no", "n"}:
            raise NeedsInput("Please answer yes or no for day-first date format.")
        day_first = answer in {"yes", "y"}
    return pd.to_datetime(values, errors="coerce", format="mixed", dayfirst=bool(day_first))


def _resolve_day_first(values: pd.Series, day_first: bool | None) -> bool:
    if day_first is not None:
        return day_first
    if _ambiguous_date_order(values):
        answer = input("I found dates such as 03/04/2025. Is this day/month/year? (yes/no): ").strip().casefold()
        if answer not in {"yes", "y", "no", "n"}:
            raise NeedsInput("Please answer yes or no for day-first date format.")
        return answer in {"yes", "y"}
    return False


def _print_profiles(role_frame: pd.DataFrame, summary: pd.DataFrame, columns: pd.DataFrame) -> None:
    print("\nDetected tables:")
    print(role_frame.to_string(index=False))
    print("\nTable profiles (shape / duplicate rows / sample rows):")
    print(summary[["table", "rows", "columns", "duplicate_rows", "sample_3_rows"]].to_string(index=False))
    print("\nColumns, dtypes, missing %, and unique counts:")
    print(columns.to_string(index=False))


def _find_sales(tables: list[Table]) -> Table:
    candidates = [t for t in tables if t.role == "sales"]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        choices = ", ".join(t.name for t in candidates)
        answer = input(f"I found multiple sales tables ({choices}). Which one should be forecast? ").strip()
        selected = [t for t in candidates if t.name.casefold() == answer.casefold()]
        if len(selected) == 1:
            return selected[0]
        raise NeedsInput(f"Please specify one exact sales table name: {choices}")
    choices = ", ".join(t.name for t in tables)
    answer = input(f"I could not identify sales by columns. Which table contains date, product, and units sold? ({choices}): ").strip()
    selected = [t for t in tables if t.name.casefold() == answer.casefold()]
    if len(selected) == 1:
        selected[0].role = "sales"
        return selected[0]
    raise NeedsInput(f"Please choose one exact table name from: {choices}")


def _sales_frame(sales: Table, day_first: bool | None, returns_policy: str | None,
                 quality: list[dict[str, Any]]) -> tuple[pd.DataFrame, list[str], str]:
    frame = sales.frame.copy()
    fields = sales.columns or {}
    date_col = fields.get("date") or _prompt_column(frame, "date", required=True)
    target_col = fields.get("target") or _prompt_column(frame, "target", required=True)
    strong_unit_targets = {"unitssold", "soldunits", "salesunits", "demandunits"}
    if _norm(target_col) not in strong_unit_targets:
        answer = input(f"Does '{target_col}' mean count of finished-product units sold (not revenue or weight)? (yes/no): ").strip().casefold()
        if answer not in {"yes", "y"}:
            raise NeedsInput("Please identify a sales target column measured in finished-product units.")
    product_col = fields.get("product") or _prompt_column(frame, "product", required=True)
    market_col = fields.get("market") or _prompt_column(frame, "market")
    relevant = [date_col, product_col, target_col] + ([market_col] if market_col else [])
    out = frame[relevant].copy()
    out.columns = ["date", "product", "units"] + (["market"] if market_col else [])
    out["date"] = _coerce_dates(out["date"], day_first)
    out["product"] = out["product"].astype("string").str.strip()
    if "market" in out:
        missing_market = int(out.market.isna().sum() + out.market.astype("string").str.strip().eq("").sum())
        out["market"] = out["market"].fillna("Unknown").astype("string").str.strip().replace("", "Unknown")
        if missing_market:
            quality.append({"check": "market set to Unknown", "table": sales.name, "count": missing_market,
                            "details": "Blank market values grouped under Unknown and reported"})
    out["units"] = pd.to_numeric(out["units"], errors="coerce")
    if out.empty:
        raise ValueError("Sales table has no data rows")
    invalid = out.date.isna() | out.product.isna() | out.product.eq("") | ~np.isfinite(out.units.to_numpy(dtype=float, na_value=np.nan))
    invalid_count = int(invalid.sum())
    zero_count = int(out.units.eq(0).sum())
    negative_count = int(out.units.lt(0).sum())
    exact_duplicates = int(out.duplicated().sum())
    quality.extend([
        {"check": "sales rows", "table": sales.name, "count": len(out), "details": "Rows read for forecast"},
        {"check": "invalid required fields", "table": sales.name, "count": invalid_count, "details": "Bad/missing date, product, or units; retained in source and blocks model run"},
        {"check": "zero units", "table": sales.name, "count": zero_count, "details": "Reported, not removed"},
        {"check": "negative units", "table": sales.name, "count": negative_count, "details": "Returns/adjustments require a business rule"},
        {"check": "exact duplicate sales rows", "table": sales.name, "count": exact_duplicates, "details": "Potential duplicate loads; never silently removed"},
    ])
    if invalid_count:
        quality.extend({"check": "invalid sales row", "table": sales.name, "count": int(idx),
                        "details": "Fix date/product/units before training"} for idx in out.index[invalid][:100])
        print(f"Invalid source row indexes (first 100): {out.index[invalid][:100].tolist()}")
        raise ValueError(f"Found {invalid_count} invalid sales rows. See Data_Quality; no rows were dropped.")
    if negative_count:
        if returns_policy is None:
            answer = input("I found negative units. Should they be excluded or subtracted as returns? (exclude/subtract): ").strip().casefold()
            returns_policy = answer
        if returns_policy not in {"exclude", "subtract"}:
            raise NeedsInput("Choose returns policy 'exclude' or 'subtract' for negative sales.")
        if returns_policy == "exclude":
            before = len(out)
            out = out.loc[out.units.ge(0)].copy()
            print(f"Returns exclusion rows before/after: {before} -> {len(out)}")
            quality.append({"check": "returns excluded", "table": sales.name, "count": negative_count,
                            "details": "Negative rows removed after explicit returns-policy choice"})
        else:
            quality.append({"check": "returns subtracted", "table": sales.name, "count": negative_count,
                            "details": "Negative units retained and netted in monthly demand"})
    if exact_duplicates:
        answer = input(f"I found {exact_duplicates} identical sales rows. Keep them as separate transactions? (yes/no): ").strip().casefold()
        if answer not in {"yes", "y", "no", "n"}:
            raise NeedsInput("Please answer yes or no for identical sales rows.")
        if answer in {"no", "n"}:
            before = len(out)
            out = out.drop_duplicates().copy()
            print(f"Duplicate removal rows before/after: {before} -> {len(out)}")
            quality.append({"check": "exact duplicates removed", "table": sales.name, "count": exact_duplicates,
                            "details": "Removed only after explicit user choice"})
        else:
            quality.append({"check": "identical sales rows retained", "table": sales.name, "count": exact_duplicates,
                            "details": "Kept as distinct transactions after explicit user choice"})
    quality.append({"check": "date range", "table": sales.name, "count": len(out),
                    "details": f"{out.date.min().date()} to {out.date.max().date()}"})
    return out, ["product"] + (["market"] if market_col else []), str(target_col)


def _monthly_panel(sales: pd.DataFrame, keys: list[str], gap_fill: str | None,
                   quality: list[dict[str, Any]]) -> tuple[pd.DataFrame, str]:
    source_rows = len(sales)
    sales["date"] = sales.date.dt.to_period("M").dt.to_timestamp()
    monthly = sales.groupby([*keys, "date"], as_index=False, dropna=False).units.sum()
    if monthly.units.lt(0).any():
        raise ValueError("Returns produced negative net monthly demand; resolve returns or correction policy before training")
    print(f"Sales aggregation rows before/after: {source_rows} -> {len(monthly)}")
    if monthly.groupby(keys + ["date"], dropna=False).size().gt(1).any():
        raise ValueError("A sales period key is duplicated after aggregation; resolve ambiguous keys.")
    dates = pd.date_range(monthly.date.min(), monthly.date.max(), freq="MS")
    unique_series = monthly[keys].drop_duplicates()
    grid = unique_series.assign(_join=1).merge(pd.DataFrame({"date": dates, "_join": 1}), on="_join").drop(columns="_join")
    before = len(grid)
    print(f"Merge sales/month grid rows before: {len(grid)}; right-side rows: {len(monthly)}")
    panel = grid.merge(monthly, on=[*keys, "date"], how="left", validate="one_to_one", indicator=True)
    print(f"Merge sales/month grid rows after: {len(panel)}")
    if len(panel) != len(grid):
        raise ValueError("Sales/month merge changed row count; a key is duplicated.")
    missing = int(panel._merge.eq("left_only").sum())
    panel = panel.drop(columns="_merge")
    quality.append({"check": "calendar gaps", "table": "sales", "count": missing,
                    "details": "Missing series-months; not filled until user confirms"})
    print(f"Calendar rows before/after: {before} -> {len(panel)}; missing months: {missing}")
    if missing and gap_fill is None:
        answer = input(f"There are {missing} missing product/month observations. Treat them as zero sales? (yes/no): ").strip().casefold()
        if answer not in {"yes", "y", "no", "n"}:
            raise NeedsInput("Please answer yes or no for filling missing months with zero sales.")
        gap_fill = "zero" if answer in {"yes", "y"} else "stop"
    if missing and gap_fill != "zero":
        raise ValueError("Calendar gaps remain. Provide --gap-fill zero only if a missing month means zero sales.")
    if missing:
        panel["units"] = panel.units.fillna(0.0)
        quality.append({"check": "calendar fill", "table": "sales", "count": missing,
                        "details": "Filled missing months with zero after explicit user confirmation"})
    return panel.sort_values([*keys, "date"]).reset_index(drop=True), (gap_fill or "none")


def _feature_frame(panel: pd.DataFrame, keys: list[str], festival_months: set[int] | None = None) -> tuple[pd.DataFrame, list[str]]:
    frame = panel.sort_values([*keys, "date"]).copy()
    grouped = frame.groupby(keys, sort=False).units
    for lag in (1, 2, 12):
        frame[f"lag_{lag}"] = grouped.shift(lag)
    frame["rolling_3"] = grouped.transform(lambda values: values.shift(1).rolling(3, min_periods=3).mean())
    frame["rolling_6"] = grouped.transform(lambda values: values.shift(1).rolling(6, min_periods=6).mean())
    frame["month"] = frame.date.dt.month.astype("int16")
    frame["season_flag"] = frame.month.isin([10, 11, 12]).astype("int8")
    frame["trend"] = ((frame.date.dt.year - frame.date.dt.year.min()) * 12 + frame.month).astype("int32")
    frame["festival_flag"] = frame.month.isin(festival_months or set()).astype("int8")
    numeric = ["lag_1", "lag_2", "lag_12", "rolling_3", "rolling_6", "month", "season_flag", "trend", "festival_flag"]
    return frame.dropna(subset=["lag_1", "lag_2", "lag_12", "rolling_3", "rolling_6"]), numeric


def _make_estimator(name: str, category_cols: list[str], numeric_cols: list[str]):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    preprocessing = ColumnTransformer([
        ("ids", OneHotEncoder(handle_unknown="ignore", sparse_output=False), category_cols),
        ("numeric", "passthrough", numeric_cols),
    ])
    if name == "linear":
        model = LinearRegression(n_jobs=None)
    elif name == "hist_gb":
        model = HistGradientBoostingRegressor(max_iter=100, max_depth=3, min_samples_leaf=5,
                                               early_stopping=False, random_state=RANDOM_STATE)
    elif name == "random_forest":
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, n_jobs=-1,
                                      random_state=RANDOM_STATE)
    elif name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError:
            return None
        model = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05,
                             objective="reg:squarederror", n_jobs=-1, random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("features", preprocessing), ("model", model)])


def _predict_one_step(model, features: pd.DataFrame, xcols: list[str], keys: list[str]) -> pd.DataFrame:
    predictions = features.copy()
    predictions["prediction"] = np.maximum(0, model.predict(features[[*keys, *xcols]]))
    return predictions[[*keys, "date", "units", "prediction"]]


def _metrics(actual: pd.DataFrame, predicted: pd.DataFrame, keys: list[str]) -> dict[str, Any]:
    from sklearn.metrics import r2_score
    print(f"Merge evaluation rows before: {len(actual)} actual + {len(predicted)} predicted")
    merged = actual[[*keys, "date", "units"]].merge(
        predicted[[*keys, "date", "prediction"]], on=[*keys, "date"], how="outer",
        validate="one_to_one", indicator=True)
    print(f"Merge evaluation rows after: {len(merged)}")
    if len(merged) != len(actual) or len(merged) != len(predicted):
        raise ValueError("Evaluation merge changed row count; a key is duplicated or missing.")
    if not merged._merge.eq("both").all():
        raise ValueError("Actual/prediction key mismatch; evaluation stopped")
    y = merged.units.to_numpy(dtype=float)
    p = merged.prediction.to_numpy(dtype=float)
    err = p - y
    nonzero = y != 0
    return {"r2": float(r2_score(y, p)) if len(y) > 1 else None,
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "mape_pct": float(np.mean(np.abs(err[nonzero] / y[nonzero])) * 100) if nonzero.any() else None,
            "bias": float(np.mean(err)), "wape": float(np.sum(np.abs(err)) / np.sum(np.abs(y))) if np.sum(np.abs(y)) else None}


def _fit_diagnostic(train_r2: float | None, test_r2: float | None) -> str:
    if train_r2 is None or test_r2 is None:
        return "R2 unavailable"
    if train_r2 - test_r2 > 0.15:
        return "possible overfit"
    if train_r2 < 0.5 and test_r2 < 0.5:
        return "possible underfit"
    return ""


def _recursive_baseline(history: pd.DataFrame, future_dates: pd.DatetimeIndex,
                        keys: list[str], lag: int) -> pd.DataFrame:
    working = history[[*keys, "date", "units"]].copy()
    output = []
    for date in future_dates:
        future = working[keys].drop_duplicates().copy()
        future["date"] = date
        future["units"] = np.nan
        staged = pd.concat([working, future], ignore_index=True).sort_values([*keys, "date"])
        staged["prediction"] = staged.groupby(keys, sort=False).units.shift(lag)
        current = staged.loc[staged.date.eq(date)].copy()
        if current.prediction.isna().any():
            raise ValueError("Not enough history for baseline lag")
        current["prediction"] = np.maximum(0, current.prediction.to_numpy(dtype=float))
        output.append(current[[*keys, "date", "prediction"]])
        append = current[[*keys, "date", "prediction"]].rename(columns={"prediction": "units"})
        working = pd.concat([working, append], ignore_index=True)
    return pd.concat(output, ignore_index=True)


def _join_no_growth(left: pd.DataFrame, right: pd.DataFrame, on: list[str], *, how: str = "left",
                    validate: str = "many_to_one", label: str = "data") -> pd.DataFrame:
    print(f"Merge {label} rows before: {len(left)} + {len(right)}")
    result = left.merge(right, on=on, how=how, validate=validate)
    print(f"Merge {label} rows after: {len(result)}")
    if len(result) > len(left):
        raise ValueError(f"{label} merge increased rows; duplicated keys found.")
    if how == "left" and len(result) != len(left):
        raise ValueError(f"{label} merge changed the left row count.")
    return result


def _find_role(tables: list[Table], role: str) -> Table | None:
    matches = [table for table in tables if table.role == role]
    if len(matches) > 1:
        choices = ", ".join(t.name for t in matches)
        answer = input(f"I found multiple {role} tables ({choices}). Which one should I use? ").strip()
        selected = [t for t in matches if t.name.casefold() == answer.casefold()]
        if len(selected) != 1:
            raise NeedsInput(f"Please specify one exact {role} table name: {choices}")
        return selected[0]
    return matches[0] if matches else None


def _outlier_report(panel: pd.DataFrame, keys: list[str]) -> list[dict[str, Any]]:
    grouped = panel.groupby(keys, sort=False).units
    median = grouped.transform("median")
    deviation = (panel.units - median).abs()
    mad = deviation.groupby([panel[col] for col in keys], sort=False).transform("median")
    mask = deviation > 6 * mad.clip(lower=1.0)
    flagged = panel.loc[mask, [*keys, "date", "units"]].copy()
    flagged["date"] = flagged.date.dt.date.astype(str)
    return flagged.to_dict(orient="records")


def _product_master(tables: list[Table], forecast: pd.DataFrame, quality: list[dict[str, Any]]) -> tuple[pd.DataFrame, bool]:
    master = _find_role(tables, "product_master")
    if master is None:
        return forecast, False
    pid = _prompt_column(master.frame, "product")
    cap = _prompt_column(master.frame, "capacity")
    if pid is None or cap is None:
        quality.append({"check": "capacity cap", "table": master.name, "count": 0,
                        "details": "No product capacity field detected; forecast left uncapped"})
        return forecast, False
    products = master.frame[[pid, cap]].copy()
    products.columns = ["product", "capacity"]
    products.product = products.product.astype("string").str.strip()
    products.capacity = pd.to_numeric(products.capacity, errors="coerce")
    if products.product.isna().any() or products.capacity.isna().any() or (products.capacity < 0).any():
        raise ValueError(f"Invalid product capacity values in {master.name}")
    if products.product.duplicated().any():
        raise ValueError(f"Duplicate product IDs in {master.name}; capacity mapping is ambiguous")
    forecast = forecast.copy()
    forecast["capacity"] = forecast.product.map(products.set_index("product").capacity)
    missing = forecast.capacity.isna()
    if missing.any():
        raise ValueError("Capacity master is missing forecast products")
    capped = pd.Series(False, index=forecast.index)
    for col in ("low", "expected", "high"):
        totals = forecast.groupby("product")[col].transform("sum")
        scale = np.minimum(1.0, np.divide(forecast.capacity, totals,
                                           out=np.ones(len(forecast)), where=totals > 0))
        capped |= scale < 1
        forecast[col] *= scale
    forecast["capped"] = capped
    forecast["capacity"] = forecast.capacity
    quality.append({"check": "capacity-capped products", "table": master.name,
                    "count": int(forecast.loc[forecast.capped, "product"].nunique()),
                    "details": "Forecast quantities scaled down to monthly product capacity"})
    return forecast, True


def _raw_material_plan(tables: list[Table], forecast: pd.DataFrame, wastage_mode: str | None,
                       wastage_value: float | None, quality: list[dict[str, Any]],
                       validation_bias: float = 0.0,
                       wastage_by_material: dict[str, float] | None = None) -> tuple[pd.DataFrame, list[str]]:
    bom = _find_role(tables, "bom")
    if bom is None:
        quality.append({"check": "raw material plan", "table": "BOM", "count": 0,
                        "details": "No BOM/recipe file detected; raw material order not calculated"})
        return pd.DataFrame(), []
    product_col = _prompt_column(bom.frame, "product", required=True)
    material_col = _prompt_column(bom.frame, "material", required=True)
    qty_col = _prompt_column(bom.frame, "bom_qty", required=True)
    recipe = bom.frame[[product_col, material_col, qty_col]].copy()
    recipe.columns = ["product", "material", "qty_per_unit"]
    for col in ("product", "material"):
        recipe[col] = recipe[col].astype("string").str.strip()
    recipe["qty_per_unit"] = pd.to_numeric(recipe.qty_per_unit, errors="coerce")
    if recipe.isna().any().any() or (recipe.qty_per_unit < 0).any() or recipe.product.eq("").any() or recipe.material.eq("").any():
        raise ValueError("BOM has missing or negative product/material quantities")
    if recipe.duplicated(["product", "material"]).any():
        raise ValueError("BOM has duplicate product/material keys; resolve duplicates before planning")
    if wastage_mode is None:
        if wastage_by_material:
            wastage_mode = input("Per-material wastage values provided. Are they percent or per_unit? ").strip().casefold()
        else:
            mode = input("Raw-material wastage is required. Use percent or per_unit, and what value? (example: percent 5): ").strip().split()
            if len(mode) != 2:
                raise NeedsInput("Please provide wastage mode and value, for example: percent 5")
            wastage_mode, wastage_value = mode[0].casefold(), float(mode[1])
    if wastage_mode not in {"percent", "per_unit"}:
        raise ValueError("Wastage must be percent >=0 or per_unit >=0")
    if not wastage_by_material:
        if wastage_value is None:
            raise NeedsInput("Provide WASTAGE_VALUE or a wastage map for every raw material.")
        wastage_value = float(wastage_value)
        if not np.isfinite(wastage_value) or wastage_value < 0 or (wastage_mode == "percent" and wastage_value > 100):
            raise ValueError("Wastage must be percent 0-100 or per_unit >=0")
        if wastage_mode == "per_unit":
            answer = input("Does this per-unit wastage amount use compatible units for every material? (yes/no): ").strip().casefold()
            if answer not in {"yes", "y"}:
                raise NeedsInput("Provide --wastage-by-material JSON with a value for every BOM material.")
    products = forecast.groupby("product", as_index=False)[["low", "expected", "high"]].sum()
    missing_recipe = set(products.product) - set(recipe.product)
    if missing_recipe:
        raise ValueError(f"BOM is missing forecast products: {', '.join(sorted(missing_recipe))}")
    recipe = recipe.loc[recipe.product.isin(products.product)].copy()
    matrix = recipe.pivot(index="product", columns="material", values="qty_per_unit").fillna(0)
    if wastage_by_material:
        wastage_by_material = {str(key).strip(): float(value) for key, value in wastage_by_material.items()}
        missing_waste = set(matrix.columns) - set(wastage_by_material)
        unknown_waste = set(wastage_by_material) - set(matrix.columns)
        if missing_waste or unknown_waste:
            raise ValueError(f"Material wastage map mismatch; missing={sorted(missing_waste)}, unknown={sorted(unknown_waste)}")
        waste_values = np.array([wastage_by_material[material] for material in matrix.columns], dtype=float)
        if not np.isfinite(waste_values).all() or (waste_values < 0).any() or (wastage_mode == "percent" and (waste_values > 100).any()):
            raise ValueError("Material wastage must be percent 0-100 or per_unit >=0")
    else:
        waste_values = np.full(len(matrix.columns), wastage_value, dtype=float)
    products = products.set_index("product").reindex(matrix.index)
    if products[["low", "expected", "high"]].isna().any().any():
        raise ValueError("Could not align BOM and forecast product keys")
    expected_need = products.expected.to_numpy() @ matrix.to_numpy()
    low_need = products.low.to_numpy() @ matrix.to_numpy()
    high_need = products.high.to_numpy() @ matrix.to_numpy()
    material_ids = list(matrix.columns)
    output = pd.DataFrame({"material": material_ids, "requirement_low": low_need,
                           "requirement_expected": expected_need, "requirement_high": high_need})
    use_high = validation_bias < 0
    order_requirement = output.requirement_high if use_high else output.requirement_expected
    if wastage_mode == "percent":
        output["wastage"] = order_requirement.to_numpy() * waste_values / 100.0
        output["wastage_mode"] = "percent by material" if wastage_by_material else f"percent:{wastage_value:g}%"
    else:
        product_units = (products.high if use_high else products.expected).to_numpy()
        uses_material = (matrix.to_numpy() > 0).astype(float)
        output["wastage"] = product_units @ uses_material * waste_values
        output["wastage_mode"] = "per_unit by material" if wastage_by_material else f"per_unit:{wastage_value:g}"
    inventory = _find_role(tables, "inventory")
    if inventory is not None:
        mid = _prompt_column(inventory.frame, "material", required=True)
        stock_col = _prompt_column(inventory.frame, "stock", required=True)
        min_col = _prompt_column(inventory.frame, "minimum_stock")
        stock = inventory.frame[[mid, stock_col] + ([min_col] if min_col else [])].copy()
        stock.columns = ["material", "current_stock"] + (["minimum_stock"] if min_col else [])
        stock.material = stock.material.astype("string").str.strip()
        stock.current_stock = pd.to_numeric(stock.current_stock, errors="coerce")
        if min_col:
            stock.minimum_stock = pd.to_numeric(stock.minimum_stock, errors="coerce")
        else:
            answer = input("Inventory has no minimum-stock column. Use zero minimum stock for all materials? (yes/no): ").strip().casefold()
            if answer not in {"yes", "y"}:
                raise NeedsInput("Please provide a minimum-stock column or confirm zero minimum stock.")
            stock["minimum_stock"] = 0.0
            quality.append({"check": "minimum stock defaulted", "table": inventory.name,
                            "count": len(stock), "details": "Set to zero after explicit confirmation"})
        if stock.isna().any().any() or stock.material.duplicated().any():
            raise ValueError(f"Inventory in {inventory.name} has missing values or duplicate material keys")
        output = _join_no_growth(output, stock, ["material"], validate="one_to_one", label="inventory")
        if output.current_stock.isna().any():
            missing_stock = output.loc[output.current_stock.isna(), "material"].astype(str).tolist()
            raise ValueError(f"Inventory is missing BOM materials: {', '.join(missing_stock)}")
    else:
        output["current_stock"] = np.nan
        output["minimum_stock"] = 0.0
    output["recommended_order"] = np.maximum(
        0.0, order_requirement + output.wastage + output.minimum_stock - output.current_stock.fillna(0.0))
    output["order_basis"] = "high estimate (negative validation bias)" if use_high else "expected estimate"
    output["low_stock"] = output.current_stock.notna() & (output.current_stock < output.minimum_stock)
    waste_description = "per-material map" if wastage_by_material else f"{wastage_value:g}"
    quality.append({"check": "raw material output", "table": bom.name, "count": len(output),
                    "details": f"Wastage mode {wastage_mode}; value {waste_description}"})
    return output.sort_values("material").reset_index(drop=True), [
        f"Wastage mode: {wastage_mode}; value: {waste_description}",
        f"Raw-material order uses {'high' if use_high else 'expected'} demand estimate; validation bias: {validation_bias:.4f}.",
        "BOM demand calculated by product-material matrix; no row-expanding join used.",
    ]


def _score_folds(predictions: list[pd.DataFrame], panel: pd.DataFrame,
                 keys: list[str]) -> tuple[list[dict[str, Any]], float, float]:
    rows = []
    for fold, predicted in enumerate(predictions, 1):
        date = pd.Timestamp(predicted.date.iloc[0])
        actual = panel.loc[panel.date.eq(date)]
        rows.append({"fold": fold, "date": date.date().isoformat(), **_metrics(actual, predicted, keys)})
    values = [row["wape"] for row in rows if row["wape"] is not None]
    return rows, (float(np.mean(values)) if values else float("inf")), (float(np.std(values)) if values else float("nan"))


def _average_folds(models: list[str], predictions: dict[str, list[pd.DataFrame]],
                   keys: list[str]) -> list[pd.DataFrame]:
    fold_counts = {len(predictions[name]) for name in models}
    if len(fold_counts) != 1 or not fold_counts or next(iter(fold_counts)) == 0:
        raise ValueError("Ensemble members do not have matching validation folds")
    output = []
    id_cols = [*keys, "date"]
    for fold_idx in range(next(iter(fold_counts))):
        base = predictions[models[0]][fold_idx].sort_values(id_cols).reset_index(drop=True)
        stack = []
        for name in models:
            candidate = predictions[name][fold_idx].sort_values(id_cols).reset_index(drop=True)
            if not base[id_cols].equals(candidate[id_cols]):
                raise ValueError("Ensemble predictions have mismatched product/market/date keys")
            stack.append(candidate.prediction.to_numpy(dtype=float))
        combined = base[id_cols + ["units"]].copy()
        combined["prediction"] = np.mean(np.vstack(stack), axis=0)
        output.append(combined)
    return output


def _product_total_mape(actual: pd.DataFrame, predicted: pd.DataFrame) -> tuple[float | None, pd.DataFrame]:
    actual_totals = actual.groupby("product", as_index=False).units.sum().rename(columns={"units": "actual_units"})
    predicted_totals = predicted.groupby("product", as_index=False).prediction.sum().rename(columns={"prediction": "predicted_units"})
    table = actual_totals.merge(predicted_totals, on="product", how="outer", validate="one_to_one", indicator=True)
    print(f"Merge product totals rows before: {len(actual_totals)} + {len(predicted_totals)}; after: {len(table)}")
    if len(table) != len(actual_totals) or len(table) != len(predicted_totals) or not table._merge.eq("both").all():
        raise ValueError("Product-total evaluation merge changed row count or keys")
    table["mape_pct"] = np.where(table.actual_units.ne(0),
                                   (table.predicted_units - table.actual_units).abs() / table.actual_units.abs() * 100,
                                   np.nan)
    return (float(table.mape_pct.mean()) if table.mape_pct.notna().any() else None,
            table.drop(columns="_merge"))


def _cache_fingerprint(paths: list[Path], gap_fill: str | None) -> str:
    digest = hashlib.sha256()
    digest.update(str(gap_fill).encode())
    for path in sorted(paths):
        digest.update(str(path.resolve()).encode())
        digest.update(str(path.stat().st_size).encode())
        digest.update(str(path.stat().st_mtime_ns).encode())
    return digest.hexdigest()[:24]


def _cache_panel(panel: pd.DataFrame, paths: list[Path], gap_fill: str | None,
                 quality: list[dict[str, Any]]) -> None:
    cache = Path(".cache/sales_file_pipeline") / f"{_cache_fingerprint(paths, gap_fill)}.parquet"
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        panel.to_parquet(cache, index=False)
        quality.append({"check": "parquet cache", "table": "sales", "count": len(panel),
                        "details": f"Clean monthly panel cached at {cache}"})
    except (ImportError, ModuleNotFoundError) as exc:
        quality.append({"check": "parquet cache", "table": "sales", "count": 0,
                        "details": f"Parquet engine unavailable ({exc}); install pyarrow to enable caching"})


def _load_panel_cache(paths: list[Path], gap_fill: str | None,
                      quality: list[dict[str, Any]]) -> pd.DataFrame | None:
    if gap_fill is None:
        return None
    cache = Path(".cache/sales_file_pipeline") / f"{_cache_fingerprint(paths, gap_fill)}.parquet"
    if not cache.exists():
        return None
    try:
        panel = pd.read_parquet(cache)
        quality.append({"check": "parquet cache", "table": "sales", "count": len(panel),
                        "details": f"Loaded cleaned monthly panel from {cache}"})
        return panel
    except (ImportError, ModuleNotFoundError, OSError, ValueError):
        return None


def _festival_months(tables: list[Table], day_first: bool | None) -> set[int]:
    calendar = _find_role(tables, "festival_calendar")
    if calendar is None:
        return set()
    date_col = _prompt_column(calendar.frame, "date", required=True)
    dates = _coerce_dates(calendar.frame[date_col], day_first)
    return set(dates.dropna().dt.month.astype(int).unique())


def _write_workbook(output_path: Path, sheets: dict[str, pd.DataFrame], chart_values: pd.DataFrame) -> None:
    from openpyxl.chart import LineChart, Reference

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            (frame if not frame.empty else pd.DataFrame({"info": ["No data available for this sheet"]})).to_excel(
                writer, sheet_name=name[:31], index=False)
        workbook = writer.book
        if "Actual_vs_Predicted" in workbook.sheetnames and not chart_values.empty:
            ws = workbook["Actual_vs_Predicted"]
            start_row = 1
            for col_no, col in enumerate(chart_values.columns, 1):
                ws.cell(row=start_row, column=col_no, value=col)
            for row_no, row in enumerate(chart_values.itertuples(index=False, name=None), start_row + 1):
                for col_no, value in enumerate(row, 1):
                    ws.cell(row=row_no, column=col_no, value=value)
            chart = LineChart()
            chart.title = "Actual vs Predicted Sales (Holdout)"
            chart.y_axis.title = "Units"
            chart.x_axis.title = "Month"
            data = Reference(ws, min_col=2, max_col=3, min_row=start_row, max_row=start_row + len(chart_values))
            cats = Reference(ws, min_col=1, min_row=start_row + 1, max_row=start_row + len(chart_values))
            chart.add_data(data, titles_from_data=True)
            chart.set_categories(cats)
            ws.add_chart(chart, "E2")
        for ws in workbook.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for column_cells in ws.columns:
                values = [len(str(cell.value)) for cell in list(column_cells)[:100] if cell.value is not None]
                if values:
                    width = min(max(max(values) + 2, 12), 48)
                    ws.column_dimensions[column_cells[0].column_letter].width = width


def run_pipeline(input_paths: list[Path], output_path: Path, *, day_first: bool | None = None,
                 gap_fill: str | None = None, wastage_mode: str | None = None,
                 wastage_value: float | None = None, returns_policy: str | None = None,
                 wastage_by_material: dict[str, float] | None = None) -> dict[str, Any]:
    if not input_paths:
        raise ValueError("Provide at least one CSV or Excel file")
    paths = [Path(p) for p in input_paths]
    for path in paths:
        if not path.exists() or path.suffix.lower() not in SUPPORTED:
            raise ValueError(f"Unsupported or missing input file: {path}")
    tables = load_tables(paths)
    detected = detect_roles(tables)
    summary, column_profiles = table_profiles(tables)
    _print_profiles(pd.DataFrame(detected), summary, column_profiles)
    quality: list[dict[str, Any]] = []
    sales_table = _find_sales(tables)
    for row in detected:
        if row["table"] == sales_table.name:
            row["role"] = "sales"
            row["detected_fields"] = json.dumps(sales_table.columns or {})
    summary.loc[summary.table.eq(sales_table.name), "role"] = "sales"
    print(f"Selected sales table: {sales_table.name}")
    try:
        sales_fields = sales_table.columns or {}
        date_col = sales_fields.get("date") or _prompt_column(sales_table.frame, "date", required=True)
        sales_table.columns = {**sales_fields, "date": str(date_col)}
        day_first = _resolve_day_first(sales_table.frame[date_col], day_first)
        sales, keys, target_col = _sales_frame(sales_table, day_first, returns_policy, quality)
        panel = _load_panel_cache(paths, gap_fill or "none", quality)
        if panel is None:
            panel, resolved_gap_fill = _monthly_panel(sales, keys, gap_fill, quality)
            _cache_panel(panel, paths, resolved_gap_fill, quality)
    except (NeedsInput, ValueError) as exc:
        partial = {"Detected_Roles": pd.DataFrame(detected), "Table_Summary": summary,
                   "Column_Profiles": column_profiles, "Data_Quality": pd.DataFrame(quality),
                   "Assumptions": pd.DataFrame({"status": [f"Forecast stopped: {exc}"]})}
        _write_workbook(output_path, partial, pd.DataFrame())
        raise
    outliers = _outlier_report(panel, keys)
    quality.extend({"check": "outlier", "table": "sales", "count": 1,
                    "details": json.dumps(row, ensure_ascii=False)} for row in outliers)
    if len(pd.DatetimeIndex(panel.date.unique())) < HOLDOUT_MONTHS + 15:
        raise ValueError("Need at least 18 monthly observations for seasonal features, rolling validation, and holdout")
    festival_months = _festival_months(tables, day_first)
    supervised, numeric_cols = _feature_frame(panel, keys, festival_months)
    if supervised.empty:
        raise ValueError("Not enough history after lag/rolling features")
    candidates = ["linear", "hist_gb", "xgboost", "random_forest"]
    available = [name for name in candidates if name != "xgboost" or _make_estimator(name, keys, numeric_cols) is not None]
    validation_predictions, baseline_validation = _rolling_validation(
        supervised, panel, keys, numeric_cols, available, festival_months)
    available = [name for name in available if len(validation_predictions.get(name, [])) >= 2]
    validation_scores: dict[str, dict[str, Any]] = {}
    validation_rows: dict[str, list[dict[str, Any]]] = {}
    for name in available:
        fold_rows, mean_wape, std_wape = _score_folds(validation_predictions[name], panel, keys)
        validation_scores[name] = {"mean_wape": mean_wape, "std_wape": std_wape}
        validation_rows[name] = fold_rows
    if not validation_scores:
        raise ValueError("No model completed rolling-origin validation")
    baseline_validation_summary = {}
    if not baseline_validation.empty:
        for name, group in baseline_validation.groupby("model"):
            values = group.wape.dropna().to_numpy(dtype=float)
            baseline_validation_summary[name] = {
                "mean_wape": float(values.mean()) if len(values) else np.nan,
                "std_wape": float(values.std()) if len(values) else np.nan,
            }
    best_single = min(validation_scores, key=lambda name: validation_scores[name]["mean_wape"])
    best_members = sorted(available, key=lambda name: validation_scores[name]["mean_wape"])[:3]
    ensemble_folds = _average_folds(best_members, validation_predictions, keys) if len(best_members) >= 2 else []
    ensemble_mean, ensemble_std = float("inf"), float("nan")
    if ensemble_folds:
        ensemble_rows, ensemble_mean, ensemble_std = _score_folds(ensemble_folds, panel, keys)
        validation_rows["ensemble"] = ensemble_rows
        validation_scores["ensemble"] = {"mean_wape": ensemble_mean, "std_wape": ensemble_std}
    ensemble_kept = bool(ensemble_folds and ensemble_mean < validation_scores[best_single]["mean_wape"])
    selected_name = "ensemble" if ensemble_kept else best_single
    selected_validation_folds = ensemble_folds if ensemble_kept else validation_predictions[best_single]
    validation_all = pd.concat(selected_validation_folds, ignore_index=True)
    validation_bias = float((validation_all.prediction - validation_all.units).mean())

    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    test_dates = dates[-HOLDOUT_MONTHS:]
    test_start = test_dates[0]
    history = panel.loc[panel.date < test_start].copy()
    train = supervised.loc[supervised.date < test_start]
    actual_test = panel.loc[panel.date.isin(test_dates)]
    fitted: dict[str, Any] = {}
    test_predictions: dict[str, pd.DataFrame] = {}
    train_scores: dict[str, float | None] = {}
    for name in available:
        model = _make_estimator(name, keys, numeric_cols)
        if model is None:
            continue
        model.fit(train[[*keys, *numeric_cols]], train.units)
        fitted[name] = model
        train_scores[name] = float(model.score(train[[*keys, *numeric_cols]], train.units)) if len(train) > 1 else None
        test_predictions[name] = _recursive_predict(model, history, test_dates, keys, numeric_cols,
                                                    festival_months=festival_months)
    ensemble_test = _recursive_predict([fitted[name] for name in best_members], history, test_dates,
                                        keys, numeric_cols, ensemble=True, festival_months=festival_months) if ensemble_kept else None
    comparison_rows = []
    product_metrics: dict[str, pd.DataFrame] = {}
    for name in available:
        pred = test_predictions[name]
        metrics = _metrics(actual_test, pred, keys)
        product_mape, product_table = _product_total_mape(actual_test, pred)
        product_table["model"] = name
        product_metrics[name] = product_table
        comparison_rows.append({"model": name, "validation_mean_wape_pct": validation_scores[name]["mean_wape"] * 100,
                                "validation_wape_std_pct": validation_scores[name]["std_wape"] * 100,
                                "train_r2": train_scores[name], "test_r2": metrics["r2"],
                                "r2_gap": (train_scores[name] - metrics["r2"] if train_scores[name] is not None and metrics["r2"] is not None else None),
                                "test_mae": metrics["mae"], "test_rmse": metrics["rmse"], "test_mape_pct": metrics["mape_pct"],
                                "test_bias": metrics["bias"], "test_wape_pct": metrics["wape"] * 100 if metrics["wape"] is not None else None,
                                "product_total_mape_pct": product_mape,
                                "diagnostic": _fit_diagnostic(train_scores[name], metrics["r2"])})
    if ensemble_folds:
        ens_pred = ensemble_test if ensemble_test is not None else _recursive_predict(
            [fitted[name] for name in best_members], history, test_dates, keys, numeric_cols,
            ensemble=True, festival_months=festival_months)
        ens_metrics = _metrics(actual_test, ens_pred, keys)
        ens_product_mape, ens_product_table = _product_total_mape(actual_test, ens_pred)
        ens_product_table["model"] = "ensemble"
        product_metrics["ensemble"] = ens_product_table
        train_ensemble = np.mean([fitted[name].predict(train[[*keys, *numeric_cols]]) for name in best_members], axis=0)
        from sklearn.metrics import r2_score
        ensemble_train_r2 = float(r2_score(train.units, train_ensemble)) if len(train) > 1 else None
        comparison_rows.append({"model": "ensemble", "validation_mean_wape_pct": ensemble_mean * 100,
                                "validation_wape_std_pct": ensemble_std * 100, "train_r2": ensemble_train_r2,
                                "test_r2": ens_metrics["r2"],
                                "r2_gap": ensemble_train_r2 - ens_metrics["r2"] if ensemble_train_r2 is not None and ens_metrics["r2"] is not None else None,
                                "test_mae": ens_metrics["mae"], "test_rmse": ens_metrics["rmse"], "test_mape_pct": ens_metrics["mape_pct"],
                                "test_bias": ens_metrics["bias"], "test_wape_pct": ens_metrics["wape"] * 100 if ens_metrics["wape"] is not None else None,
                                "product_total_mape_pct": ens_product_mape,
                                "diagnostic": _fit_diagnostic(ensemble_train_r2, ens_metrics["r2"]) or ("kept" if ensemble_kept else "validation did not beat best single")})
    for baseline_name, lag in (("Baseline: last month", 1), ("Baseline: same month last year", 12)):
        pred = _recursive_baseline(history, test_dates, keys, lag)
        metrics = _metrics(actual_test, pred, keys)
        product_mape, product_table = _product_total_mape(actual_test, pred)
        product_table["model"] = baseline_name
        product_metrics[baseline_name] = product_table
        val = baseline_validation_summary.get(baseline_name, {})
        comparison_rows.append({"model": baseline_name,
                                "validation_mean_wape_pct": val.get("mean_wape", np.nan) * 100 if pd.notna(val.get("mean_wape", np.nan)) else np.nan,
                                "validation_wape_std_pct": val.get("std_wape", np.nan) * 100 if pd.notna(val.get("std_wape", np.nan)) else np.nan,
                                "train_r2": np.nan, "test_r2": metrics["r2"],
                                "r2_gap": np.nan, "test_mae": metrics["mae"], "test_rmse": metrics["rmse"], "test_mape_pct": metrics["mape_pct"],
                                "test_bias": metrics["bias"], "test_wape_pct": metrics["wape"] * 100 if metrics["wape"] is not None else None,
                                "product_total_mape_pct": product_mape, "diagnostic": "baseline"})
    comparison = pd.DataFrame(comparison_rows).sort_values("validation_mean_wape_pct", na_position="last").reset_index(drop=True)
    comparison["selected"] = comparison.model.eq(selected_name)
    comparison.loc[comparison.model.eq("ensemble"), "ensemble_kept"] = ensemble_kept
    selected_test = ensemble_test if selected_name == "ensemble" else test_predictions[selected_name]
    selected_metrics = _metrics(actual_test, selected_test, keys)
    baseline_wapes = [row.get("test_wape_pct") for row in comparison_rows if str(row["model"]).startswith("Baseline") and row.get("test_wape_pct") is not None]
    beats_baseline = bool(baseline_wapes and selected_metrics["wape"] is not None and selected_metrics["wape"] * 100 < min(baseline_wapes))
    gap = next((row["r2_gap"] for row in comparison_rows if row["model"] == selected_name), None)
    if not beats_baseline:
        trust = "Baseline se behtar nahi; production order ke liye forecast ko review karein."
    elif gap is not None and gap > 0.15:
        trust = "Baseline se behtar, par train/test R2 gap bada hai; ehtiyaat se use karein."
    else:
        trust = "Holdout mein baseline se behtar; phir bhi demand changes aur capacity verify karein."

    # Refit the selected model on all observed months only after the final test is recorded.
    final_supervised, _ = _feature_frame(panel, keys, festival_months)
    future_models = []
    for name in best_members if selected_name == "ensemble" else [selected_name]:
        fitted_model = _make_estimator(name, keys, numeric_cols)
        fitted_model.fit(final_supervised[[*keys, *numeric_cols]], final_supervised.units)
        future_models.append(fitted_model)
    next_month = pd.DatetimeIndex([dates[-1] + pd.offsets.MonthBegin(1)])
    raw_forecast = _recursive_predict(future_models if selected_name == "ensemble" else future_models[0],
                                      panel, next_month, keys, numeric_cols,
                                      ensemble=selected_name == "ensemble", festival_months=festival_months)
    errors = validation_all.assign(abs_error=(validation_all.prediction - validation_all.units).abs())
    global_band = float(errors.abs_error.quantile(0.9))
    product_bands = errors.groupby("product").abs_error.quantile(0.9)
    forecast_table = raw_forecast.rename(columns={"prediction": "expected"})
    band = forecast_table.product.map(product_bands).fillna(global_band).astype(float)
    forecast_table["low"] = np.maximum(0, forecast_table.expected - band)
    forecast_table["high"] = forecast_table.expected + band
    forecast_table["validation_error_p90"] = band
    forecast_table["forecast_date"] = forecast_table.pop("date")
    forecast_table, capacity_used = _product_master(tables, forecast_table, quality)
    if "capped" not in forecast_table:
        forecast_table["capped"] = False
    if "capacity" not in forecast_table:
        forecast_table["capacity"] = np.nan
    forecast_table["model"] = selected_name
    raw_material, wastage_assumptions = _raw_material_plan(
        tables, forecast_table, wastage_mode, wastage_value, quality, validation_bias,
        wastage_by_material=wastage_by_material)

    chosen_validation = validation_rows[selected_name]
    summary_rows = [
        {"item": "Summary (Hinglish)", "value": f"{selected_name} model ne test MAPE {selected_metrics['mape_pct']:.2f}% diya; baseline comparison: {'behtar' if beats_baseline else 'behtar nahi'}. {trust}" if selected_metrics["mape_pct"] is not None else f"{selected_name} model ka MAPE undefined hai; actuals mein non-zero values nahi hain."},
        {"item": "Selected model", "value": selected_name},
        {"item": "Test period", "value": f"{test_dates.min().date()} to {test_dates.max().date()}"},
        {"item": "Test MAPE", "value": f"{selected_metrics['mape_pct']:.2f}%" if selected_metrics["mape_pct"] is not None else "undefined (zero actuals)"},
        {"item": "Test MAE", "value": selected_metrics["mae"]},
        {"item": "Test bias (prediction - actual)", "value": selected_metrics["bias"]},
        {"item": "Test WAPE", "value": f"{selected_metrics['wape'] * 100:.2f}%" if selected_metrics["wape"] is not None else "undefined"},
        {"item": "Beats both naive baselines", "value": beats_baseline},
        {"item": "Trust / risk", "value": trust},
        {"item": "Next forecast month", "value": next_month[0].date().isoformat()},
        {"item": "Festival calendar", "value": f"months {sorted(festival_months)}" if festival_months else "not supplied; festival flag is zero"},
        {"item": "Target column", "value": target_col},
    ]
    assumptions = [
        "Monthly unit demand is the target; currency/revenue targets are not inferred.",
        "Price and discount features are excluded because future values were not supplied.",
        "Season flag marks October–December; it is a broad Q4 season proxy, not a country-specific festival calendar.",
        "Forecast uncertainty band is the 90th percentile of absolute rolling-validation errors, with product-level fallback.",
        "Ridge is skipped; comparison candidates are Linear, HistGB, XGBoost when installed, and Random Forest.",
        f"Ensemble members: {', '.join(best_members)}; kept: {ensemble_kept} (must beat best single on rolling validation).",
        "Fixed costs, currency, countries, shipping and duty tables are profiled; they do not change physical material quantities.",
        "Monthly capacity is applied when a product master capacity column is detected.",
        *wastage_assumptions,
    ]
    if validation_bias < 0:
        assumptions.append(f"Validation bias is negative ({validation_bias:.3f}); recommended raw-material order uses high demand estimate.")
    if not capacity_used:
        assumptions.append("No usable monthly capacity was found; forecasts are uncapped.")
    if not any(table.role == "inventory" for table in tables):
        assumptions.append("No stock file was supplied; current available stock is treated as zero for the suggested order.")
    if outliers:
        assumptions.append(f"{len(outliers)} sales outlier(s) flagged; values were retained, not changed.")
    actual_pred = actual_test[[*keys, "date", "units"]].merge(
        selected_test[[*keys, "date", "prediction"]], on=[*keys, "date"], how="outer", validate="one_to_one")
    print(f"Merge final output rows before: {len(actual_test)} actual + {len(selected_test)} predicted; after: {len(actual_pred)}")
    if len(actual_pred) != len(actual_test):
        raise ValueError("Final output merge changed row count")
    plot_data = actual_pred.groupby("date", as_index=False)[["units", "prediction"]].sum().rename(
        columns={"units": "actual_total", "prediction": "predicted_total"})
    sheets = {
        "Summary": pd.DataFrame(summary_rows),
        "Detected_Roles": pd.DataFrame(detected),
        "Table_Summary": summary,
        "Column_Profiles": column_profiles,
        "Data_Quality": pd.DataFrame(quality),
        "Model_Comparison": comparison,
        "Product_Metrics": pd.concat(product_metrics.values(), ignore_index=True) if product_metrics else pd.DataFrame(),
        "Forecast_Next_Month": forecast_table,
        "Raw_Material_Order": raw_material,
        "Test_Predictions": actual_pred.rename(columns={"units": "actual", "prediction": "predicted"}),
        "Actual_vs_Predicted": pd.DataFrame(),
        "Assumptions": pd.DataFrame({"assumption": assumptions}),
    }
    _write_workbook(output_path, sheets, plot_data)
    return {"output": str(output_path), "selected_model": selected_name,
            "test_metrics": selected_metrics, "beats_baselines": beats_baseline,
            "forecast_month": next_month[0].date().isoformat(), "quality": quality,
            "model_comparison": comparison.to_dict(orient="records")}


def _paths_from_args(files: list[str] | None, input_dir: str | None) -> list[Path]:
    paths = [Path(value) for value in (files or [])]
    if input_dir:
        paths.extend(sorted(path for path in Path(input_dir).rglob("*")
                            if path.is_file() and path.suffix.lower() in SUPPORTED))
    unique = list(dict.fromkeys(paths))
    if not unique:
        raise ValueError("Provide --files or --input-dir with CSV/Excel files")
    return unique


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Profile sales files, forecast demand, and plan raw materials.")
    parser.add_argument("--files", nargs="*", help="Input CSV and/or Excel workbook paths")
    parser.add_argument("--input-dir", help="Recursively load CSV and Excel files from a directory")
    parser.add_argument("--output", default="artifacts/sales_plan.xlsx", help="Output Excel workbook")
    parser.add_argument("--day-first", choices=("yes", "no"), help="Resolve ambiguous day/month date strings")
    parser.add_argument("--gap-fill", choices=("zero", "stop"), help="Use zero for absent months only if they mean no sales")
    parser.add_argument("--wastage-mode", choices=("percent", "per_unit"))
    parser.add_argument("--wastage-value", type=float, help="Percent number (e.g. 5 means 5%%), or raw-material units per finished unit")
    parser.add_argument("--wastage-by-material", help="JSON file mapping every BOM material ID to its wastage value")
    parser.add_argument("--returns-policy", choices=("exclude", "subtract"), help="How negative units represent returns")
    args = parser.parse_args(argv)
    try:
        inputs = _paths_from_args(args.files, args.input_dir)
        day_first = None if args.day_first is None else args.day_first == "yes"
        wastage_by_material = None
        if args.wastage_by_material:
            wastage_by_material = json.loads(Path(args.wastage_by_material).read_text(encoding="utf-8"))
            if not isinstance(wastage_by_material, dict):
                raise ValueError("--wastage-by-material JSON must be an object of material IDs to numbers")
        result = run_pipeline(inputs, Path(args.output), day_first=day_first,
                              gap_fill=args.gap_fill, wastage_mode=args.wastage_mode,
                              wastage_value=args.wastage_value, returns_policy=args.returns_policy,
                              wastage_by_material=wastage_by_material)
        print("\nHinglish summary:")
        print(f"{result['selected_model']} model select hua; test MAPE {result['test_metrics']['mape_pct']:.2f}%." if result["test_metrics"]["mape_pct"] is not None else f"{result['selected_model']} select hua; test MAPE undefined hai.")
        print(f"Workbook saved: {result['output']}")
        return 0
    except (NeedsInput, ValueError, OSError, ImportError) as exc:
        print(f"Pipeline stopped: {exc}", file=sys.stderr)
        return 2


def _rolling_validation(supervised: pd.DataFrame, panel: pd.DataFrame, keys: list[str], xcols: list[str],
                        model_names: list[str], festival_months: set[int] | None = None) -> tuple[dict[str, list[pd.DataFrame]], pd.DataFrame]:
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    holdout_start = dates[-HOLDOUT_MONTHS]
    earlier_dates = dates[dates < holdout_start]
    origins = earlier_dates[-MAX_VALIDATION_ORIGINS - 1:-1]
    if len(origins) < 2:
        raise ValueError("Need more monthly history for at least two rolling-origin validation folds")
    validation_predictions: dict[str, list[pd.DataFrame]] = {name: [] for name in model_names}
    baseline_predictions: dict[str, list[pd.DataFrame]] = {"last_month": [], "same_month_last_year": []}
    for origin in origins:
        target_date = origin + pd.offsets.MonthBegin(1)
        train = supervised.loc[supervised.date <= origin]
        test = supervised.loc[supervised.date == target_date]
        actual = panel.loc[panel.date == target_date]
        if train.empty or test.empty or actual.empty:
            continue
        for name in model_names:
            model = _make_estimator(name, keys, xcols)
            if model is None:
                continue
            model.fit(train[[*keys, *xcols]], train.units)
            validation_predictions[name].append(_predict_one_step(model, test, xcols, keys))
        for name, lag in (("last_month", "lag_1"), ("same_month_last_year", "lag_12")):
            frame = test[[*keys, "date", "units", lag]].rename(columns={lag: "prediction"}).copy()
            frame.prediction = np.maximum(0, frame.prediction)
            baseline_predictions[name].append(frame[[*keys, "date", "units", "prediction"]])
    if not validation_predictions or not any(validation_predictions.values()):
        raise ValueError("No models produced rolling-origin predictions")
    baseline_rows = []
    for name, folds in baseline_predictions.items():
        for fold_no, pred in enumerate(folds, 1):
            actual = panel.loc[panel.date == pred.date.iloc[0]]
            baseline_rows.append({"model": f"Baseline: {name}", "fold": fold_no, **_metrics(actual, pred, keys)})
    return validation_predictions, pd.DataFrame(baseline_rows)


def _recursive_predict(model_or_models: Any, history: pd.DataFrame, future_dates: pd.DatetimeIndex,
                       keys: list[str], xcols: list[str], ensemble: bool = False,
                       festival_months: set[int] | None = None) -> pd.DataFrame:
    # Loop only over forecast months; feature construction and inference are vectorized
    # across all product/market series for each recursive step.
    working = history[[*keys, "date", "units"]].copy()
    all_keys = working[keys].drop_duplicates().reset_index(drop=True)
    result = []
    for date in future_dates:
        future = all_keys.copy()
        future["date"] = date
        future["units"] = np.nan
        staged = pd.concat([working, future], ignore_index=True)
        feat, _ = _feature_frame(staged, keys, festival_months)
        rows = feat.loc[feat.date.eq(date)]
        x = rows[[*keys, *xcols]]
        if ensemble:
            prediction = np.mean([model.predict(x) for model in model_or_models], axis=0)
        else:
            prediction = model_or_models.predict(x)
        prediction = np.maximum(0, prediction)
        current = rows[[*keys, "date"]].copy()
        current["prediction"] = prediction
        current["units"] = prediction
        result.append(current[[*keys, "date", "prediction"]])
        working = pd.concat([working, current[[*keys, "date", "units"]]], ignore_index=True)
    return pd.concat(result, ignore_index=True) if result else pd.DataFrame(columns=[*keys, "date", "prediction"])


if __name__ == "__main__":
    raise SystemExit(main())

