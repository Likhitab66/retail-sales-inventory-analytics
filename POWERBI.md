# Rebuilding the Dashboard in Power BI

The pipeline exports a star schema to `exports/` (run `python -m src.export_powerbi`
after the other modules). This guide walks through loading it into Power BI Desktop,
modeling the relationships, and recreating the WISP / risk / forecast views with DAX.

## 1. Load the data (Get Data -> Folder)

1. Open Power BI Desktop -> **Get Data** -> **Folder**.
2. Browse to this repository's `exports/` folder -> **OK** -> **Transform Data**.
3. In Power Query, you will see one row per CSV. Instead of combining them into one
   table (they have different schemas), load each file as its own query:
   - Right-click the `Content` cell of `fact_sales.csv` -> **Add as New Query**,
     then **CSV** to parse it. Rename the query `fact_sales`.
   - Repeat for `dim_sku.csv`, `fact_wisp.csv`, `fact_forecasts.csv`, `fact_risk.csv`.
   - (Alternative: use **Get Data -> Text/CSV** five times — same result.)
4. Check column types: `week_start` should be **Date**, unit/score columns **Decimal
   Number** or **Whole Number**, ids **Text**. Fix any misdetected types.
5. **Close & Apply**.

## 2. Create a Date dimension

In **Modeling -> New Table**:

```DAX
dim_date =
ADDCOLUMNS (
    CALENDAR ( MIN ( fact_sales[week_start] ), MAX ( fact_sales[week_start] ) ),
    "Year", YEAR ( [Date] ),
    "Month", FORMAT ( [Date], "YYYY-MM" ),
    "WeekOfYear", WEEKNUM ( [Date], 21 )
)
```

Mark it as a date table (**Table tools -> Mark as date table** -> `Date`).

## 3. Model relationships (star schema)

In **Model view**, create single-direction one-to-many relationships:

| From (one side)    | To (many side)              | Cardinality |
| ------------------ | --------------------------- | ----------- |
| `dim_sku[sku_id]`  | `fact_sales[sku_id]`        | 1 -> many   |
| `dim_sku[sku_id]`  | `fact_forecasts[sku_id]`    | 1 -> many   |
| `dim_sku[sku_id]`  | `fact_risk[sku_id]`         | 1 -> many   |
| `dim_date[Date]`   | `fact_sales[week_start]`    | 1 -> many   |
| `dim_date[Date]`   | `fact_wisp[week_start]`     | 1 -> many   |
| `dim_date[Date]`   | `fact_forecasts[week_start]`| 1 -> many   |

`fact_wisp` is at category grain, so it links only to `dim_date`; filter it with its
own `category` column (or a slicer synced with `dim_sku[category]`).

## 4. DAX measures

Create these on the relevant fact tables (**Modeling -> New Measure**).

WISP recomputed from the raw facts — weight each SKU-week's in-stock flag by its
trailing velocity. The exported `fact_sales` already has weekly grain, so an
8-week trailing velocity per SKU is:

```DAX
Trailing Velocity =
AVERAGEX (
    DATESINPERIOD ( dim_date[Date], MAX ( dim_date[Date] ) - 7, -56, DAY ),
    CALCULATE ( SUM ( fact_sales[sales_units] ) )
)
```

```DAX
WISP =
VAR BySku =
    ADDCOLUMNS (
        VALUES ( dim_sku[sku_id] ),
        "@v", [Trailing Velocity],
        "@instock", CALCULATE ( AVERAGE ( fact_sales[stockout] ) ) -- 1 = out
    )
RETURN
    DIVIDE (
        SUMX ( BySku, [@v] * ( 1 - [@instock] ) ),
        SUMX ( BySku, [@v] )
    )
```

(For a lighter-weight report, skip the recomputation and use the precomputed
`AVERAGE ( fact_wisp[wisp] )` filtered to the category you need.)

Stockout-risk KPIs on `fact_risk`:

```DAX
High Risk SKUs = CALCULATE ( DISTINCTCOUNT ( fact_risk[sku_id] ), fact_risk[stockout_risk] >= 0.5 )

Avg Stockout Risk = AVERAGE ( fact_risk[stockout_risk] )
```

Sales / availability KPIs on `fact_sales`:

```DAX
Units Sold = SUM ( fact_sales[sales_units] )

Lost Demand Share = DIVIDE ( SUM ( fact_sales[lost_sales_units] ), SUM ( fact_sales[demand_units] ) )

Plain In-Stock % = 1 - AVERAGE ( fact_sales[stockout] )
```

Forecast accuracy on `fact_forecasts`:

```DAX
WAPE = DIVIDE ( SUMX ( fact_forecasts, ABS ( fact_forecasts[actual] - fact_forecasts[predicted] ) ), SUM ( fact_forecasts[actual] ) )
```

## 5. Suggested report pages

1. **Executive overview** — KPI cards (`WISP`, `Lost Demand Share`, `High Risk SKUs`,
   `Units Sold`), line chart of `AVERAGE ( fact_wisp[wisp] )` by `week_start` with
   `category` as legend (filter out `OVERALL` or show it as a reference line).
2. **Availability deep-dive** — matrix of `Plain In-Stock %` vs `WISP` by category;
   decomposition tree on `Lost Demand Share` by category -> supplier -> SKU.
3. **Stockout risk** — table of `fact_risk` sorted by `stockout_risk` descending with
   data bars; scatter of `stockout_risk` vs `cover_weeks` colored by `lead_time_weeks`.
4. **Forecast explorer** — line chart of `actual` vs `predicted` from `fact_forecasts`
   with a `sku_id` slicer; card showing `WAPE` responding to the slicer.

Format the WISP and risk measures as percentages (1 decimal) for readability.
