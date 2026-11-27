# Tenant business-planning API

The backend adds tenant-scoped CRM and operations endpoints to the existing
FastAPI/PostgreSQL service. Every endpoint requires the tenant's
`X-Tenant-Key` header. It adds tables to the application's forecasting
database; schema creation remains an explicit worker command.

## Initialize and run

From the repository root, create the additive tables and start the API:

```powershell   
.\.venv\Scripts\python.exe -m ml.forecasting.worker init
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Existing forecast, sales-load and tenant tables are not altered by this step.

## Endpoints

Base path: `/sql/tenants/{tenant_id}/planning`

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/overview` | Lead stages, conversion, sales totals, events, saved forecasts and outcome summaries |
| `GET` / `POST` | `/leads` | List and create leads |
| `PUT` | `/leads/{lead_id}` | Update lead stage and outcome |
| `GET` / `POST` | `/events` | List and record events/campaigns |
| `GET` / `POST` | `/sales` | List and record sales activity |
| `GET` | `/forecasts` | Read saved forecasts with optional product/region filters |
| `POST` | `/production/calculate` | Calculate volume from a saved forecast and stock/capacity inputs |

Lead fields include `lead_name`, optional `customer_id`,
`is_existing_customer`, `source`, `owner`, `stage`, `expected_value`,
`expected_close_date`, optional `event_id`, notes, and outcome reasons. `won`
leads require `win_reason`; `lost` leads require `loss_reason`. A customer ID
matching a previously logged sales activity is marked as an existing customer.

Events record `title`, `event_type`, start/end date, budget, leads generated,
revenue and notes. Sales activity records date, product, region, units,
revenue, customer ID, salesperson and an optional linked event.

Production calculation accepts `target_date`, `as_of_date`, `product_id`,
`region`, `usable_stock`, `safety_stock`, `incoming_stock` and optional
`capacity`. The output is the rounded-up volume requirement and optional
capacity shortfall. It is a quantity estimate; it does not schedule materials,
shifts or production lines.

## Data boundaries

Demand model training still uses the complete mapped sales CSV/XLSX snapshot
uploaded to `/sql/tenants/{tenant_id}/upload-csv`. Sales activity records,
events and lead outcomes are stored separately for reporting and do not become
model features automatically. Outcome summaries count entered reasons and
stages; they do not establish causal explanations. Sales owners are stored as
names; the API does not implement user accounts or automatic lead routing.
