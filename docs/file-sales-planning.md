# File-based sales forecasting and raw-material plan

The standalone `ml.sales_file_pipeline` command reads CSV and Excel files,
profiles every CSV and every workbook sheet, detects likely table roles, fits
time-based monthly demand models, plans next-month raw-material needs from a
BOM, and writes one Excel workbook. It does not read from or write to MongoDB.

## Run it

Put the input files in one folder, then run from the repository root:

```powershell
python -m ml.sales_file_pipeline --input-dir data/uploads --output artifacts/sales_plan.xlsx
```

Install optional Parquet cache support with `python -m pip install pyarrow`.

The program reports detected roles, shapes, columns, imported/inferred dtypes,
missing percentages, duplicate counts, and up to three sample rows per table.
Potentially personal columns such as names, email, phone, and addresses are
redacted in printed samples. If there are ambiguous column names, dates, returns,
or missing calendar months, it asks in the terminal and stops rather than
guessing.

For unattended runs, supply explicit choices:

```powershell
python -m ml.sales_file_pipeline --input-dir data/uploads `
  --output artifacts/sales_plan.xlsx --day-first no --gap-fill zero `
  --returns-policy subtract --wastage-mode percent --wastage-value 5
```

Only use `--gap-fill zero` when an absent product/month row means no sales.
`--wastage-value 5` means 5 percent when the mode is `percent`; in `per_unit`
mode it means raw-material quantity wasted per finished-product unit.

If each material has a different wastage amount, create a JSON object keyed by
the material IDs used in the BOM. Every material must have a value:

```json
{"RM-01": 5, "RM-02": 2.5}
```

Pass it with `--wastage-mode percent --wastage-by-material data/wastage.json`.
For `per_unit`, the values are quantity wasted per finished-product unit that
uses that material. Use a per-material map if materials use different units.

## Data expectations and behavior

- Sales needs a date, product identifier, and units/quantity target. A market or
  region column is used when detected. Historical prices and discounts are not
  used unless future values are explicitly provided in a later extension.
- BOM/recipe needs product ID, raw-material ID, and quantity per finished unit.
- A product master can cap the forecast using a monthly capacity column.
- An inventory table can provide current and minimum stock. Without inventory,
  the workbook reports demand plus wastage as the order quantity.
- Currency, shipping/duty, fixed-cost, country, and raw-material master tables
  are profiled. Physical demand planning does not convert their monetary values.
- Exact duplicate sales rows, invalid required values, duplicate BOM keys, and
  unsafe inventory mappings are reported and stop the run; rows are never
  silently discarded. Outliers are reported and retained.
- Missing product/month observations require explicit confirmation before they
  are filled with zero. The seasonal feature is a Q4 flag unless a festival
  calendar is supplied; it is not a country-specific festival model.
- Linear, HistGradientBoosting, XGBoost when installed, and Random Forest are
  compared on rolling one-month-ahead validation. The top 2–3 validation models
  are averaged; the ensemble is selected only when it beats the best single
  model on rolling validation. Ridge is omitted.
- The final three observed months are held out for one final report. The chosen
  model is compared with last-month and same-month-last-year baselines. A 90th
  percentile rolling-validation absolute error supplies low/high bands.
- If rolling-validation bias is negative, the raw-material order uses the high
  forecast estimate. Otherwise it uses expected demand. Stock order is never
  negative and flags stock below minimum.
- The workbook has Summary, detected roles, table/column profiles, data quality,
  model comparison, product metrics, test predictions/plot, next-month forecast,
  raw-material order, and assumptions sheets.
- A cleaned monthly panel is cached as Parquet under `.cache/sales_file_pipeline`
  when a Parquet engine is installed. Install `pyarrow` to enable this cache.

The current repository contains no uploaded sales/BOM files, so no workbook or
model-performance claims are generated until the command is run on supplied
data.
