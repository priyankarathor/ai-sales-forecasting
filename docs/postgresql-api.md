# Local PostgreSQL: company registration, products, uploads and predictions

The SQL API uses the existing forecasting worker. MongoDB APIs remain separate.
SQLAlchemy and psycopg are installed by the `forecast-worker` extra. Run from
the repository root using Python 3.13 and the project virtual environment.

## Configure the local database

In pgAdmin, create a new dedicated database named `forecasting`. Add this value
to your existing `.env`, using your local PostgreSQL user and password:

```dotenv
FORECAST_DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/forecasting
```

URL-encode special characters in credentials. Do not paste passwords into chat
or commit `.env`. An example is available in `.env.example`.

```powershell
uv sync --extra forecast-worker
.\.venv\Scripts\python.exe -m ml.forecasting.worker check
.\.venv\Scripts\python.exe -m ml.forecasting.worker init
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

`check` executes `SELECT 1`. `init` explicitly creates missing tables; requests
never initialize the schema. The new `tenant_profiles` and `upload_configs`
tables are additive. `init` does not migrate or alter existing table definitions.
Keep the API process running and use another terminal for training.

Open `http://127.0.0.1:8000/docs` and find **PostgreSQL forecasting**.
For local development, use `127.0.0.1` in the browser. `0.0.0.0` is a
server listen address and is not a valid browser destination.

## Super-admin creates a tenant account

Set a long random `SUPER_ADMIN_API_KEY` in `.env` before starting the API. The
super-admin calls the provisioning API with `X-Super-Admin-Key`; the value is
never returned by an endpoint. Keep this key on the admin server and do not
put it in the React app or commit it.

`GET /sql/tenants` lists registered companies for the company selector.
It uses the same `X-Super-Admin-Key` header. When the API returns one company,
the setup page can select that company automatically; with multiple companies,
show the list for the admin to choose from.

`POST /sql/tenants` creates a company with JSON:

```json
{"tenant_id": "acme", "company_name": "Acme Ltd"}
```

```http
POST /sql/tenants
Content-Type: application/json
X-Super-Admin-Key: <SUPER_ADMIN_API_KEY>
```

The response returns the new tenant's `api_key` once. Deliver it securely to
that user and save it; only its SHA-256 hash is stored. This key is the tenant
login credential: send it as `X-Tenant-Key` on that tenant's Excel/CSV upload
and data requests. A different tenant's key cannot access the data. Tenant IDs
already created by the CLI cannot be claimed. This provisions a tenant/company
account with an API key; it does not create email/password accounts or provide
password login and key recovery.

## Add products and reusable column mappings

Use authenticated tenant endpoints to maintain the company's catalog:

```http
POST /sql/tenants/acme/products
Content-Type: application/json
X-Tenant-Key: ...

{"product_id":"P-001","product_name":"Widget","details":{"category":"Tools"}}
```

`GET /sql/tenants/acme/products` lists only that company's products. Product IDs
are scoped to a tenant, so different companies may use the same ID.

Save a column mapping with `POST /sql/tenants/acme/mappings`:

```json
{"mapping_name":"Hindi monthly sales","options":{"mapping":{"date":"तारीख","product":"उत्पाद कोड","region":"क्षेत्र","quantity":"बिकी मात्रा"},"frequency":"MS","candidate_models":["random_forest"]}}
```

Retrieve mappings with `GET /sql/tenants/acme/mappings`. Mapping values must
match spreadsheet headers exactly; the mapping does not translate product IDs.

## Upload a complete sales CSV or XLSX sheet

`POST /sql/tenants/acme/upload-csv` is multipart form-data:

- `file`: a UTF-8 `.csv` or `.xlsx` file, at most 10 MiB. XLSX reads the first worksheet.
- `options`: JSON text, default `{}`.
- `mapping_name`: optional saved mapping name. Per-upload options override saved settings.

Default columns are `sale_date`, `product_id`, `region`, `quantity_sold`.
Dates may be daily (`frequency: D`) or monthly (`frequency: MS`, the default).
The default source grain is one row per period/product/region.

For the existing monthly column names, use:

```json
{
  "mapping": {
    "date": "Month",
    "product": "Product_ID",
    "region": "Country_ID",
    "quantity": "Units_Sold"
  },
  "frequency": "MS",
  "horizon": 3,
  "candidate_models": ["random_forest", "hist_gb", "xgboost"],
  "source_grain": "period",
  "returns_policy": "reject"
}
```

For transaction CSVs, use `source_grain: transaction` and add a stable unique
transaction column through `mapping.record_id`, for example `sale_id`.
Duplicates with conflicting transaction IDs fail. Returns require an explicit
`returns_policy`: `reject`, `exclude`, or `subtract`.

Every upload is a **full snapshot**. Successful cleaning replaces only that
company's current clean sales. Upload the full history, not just new rows.
All original columns and string values, including leading-zero IDs and optional
business details, are retained in `raw_sales.raw_payload`. Only demand fields
are normalized into `sales`; extra columns are not automatically model inputs.

Invalid rows or missing periods return 422 with a `load_id`; raw data and the
failure report remain saved, and previous clean sales remain intact.

## Run the persistent training worker

Start a persistent worker process against the same PostgreSQL database and
model artifact storage as the API:

```powershell
\.venv\Scripts\python.exe -m ml.forecasting.worker work
```

Each valid upload queues a tenant-scoped training job. Check it using
`GET /sql/tenants/acme/training-jobs/JOB_ID` with the company's API key. The
worker reads the saved upload configuration and snapshot. It evaluates the
configured models, including sklearn `HistGradientBoostingRegressor` (`hist_gb`).
Monthly defaults require at least 27 complete observed months per series, with
aligned histories; daily defaults require at least 22 complete days.
Only a model beating the seasonal baseline on the final holdout is promoted.
When the selected model fails that gate, its forecast is still saved for review
and the run is marked `unvalidated`, not promoted. The predictions endpoint
returns forecasts from both promoted and unvalidated runs, so check run status
before relying on a forecast. Runs save models under `backend/models/acme/VERSION/`
and versioned predictions in the SQL `forecasts` table. Training is a CLI/worker
operation, not an HTTP request or an in-process background task.

## Read all details and predictions

All these endpoints require the company's `X-Tenant-Key` header:

| Endpoint | Result |
| --- | --- |
| `GET /sql/tenants/acme/loads` | Upload history, status and quality reports |
| `GET /sql/tenants/acme/loads/LOAD_ID/raw` | Original CSV rows with every column |
| `GET /sql/tenants/acme/runs` | Training runs and evaluation metadata |
| `GET /sql/tenants/acme/predictions` | Saved versioned predictions |
| `GET /sql/tenants/acme/training-jobs/JOB_ID` | Status/result for one queued training job |

Lists accept `limit` (1–1000, default 100) and `offset` (default 0).
Predictions also accept `run_id` to select one model version. An empty list means
no matching saved predictions. A running persistent worker is required to
process queued training jobs; use one worker process for this initial version.

## Verify offline

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_tenant_forecasts.py -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_forecasting_worker.py -v
```

These tests use isolated SQLite databases. They cover registration, duplicate
tenant conflicts, access keys, cross-tenant isolation, CSV preservation, quality
failures, worker training and prediction readback. They do not prove a live
PostgreSQL connection; run `check` and `init` against your configured local DB.
