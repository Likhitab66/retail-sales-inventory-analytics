"""Export a Power BI-ready star schema from the pipeline outputs.

Writes tidy fact/dimension CSVs to ``exports/`` so the whole analysis can
be rebuilt in Power BI (see POWERBI.md at the repo root for the
click-by-click guide, model relationships, and DAX measures).

Outputs
-------
exports/fact_sales.csv      sku_id, week_start, demand/sales/lost units, inventory, promo
exports/dim_sku.csv         SKU dimension (category, supplier, lead time, price)
exports/fact_wisp.csv       weekly WISP per category + OVERALL
exports/fact_forecasts.csv  backtest actual vs predicted per SKU x week
exports/fact_risk.csv       latest stockout-risk score per SKU

Run as::

    python -m src.export_powerbi --data-dir data --outputs-dir outputs --export-dir exports
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

EXPORT_FILES = [
    "fact_sales.csv",
    "dim_sku.csv",
    "fact_wisp.csv",
    "fact_forecasts.csv",
    "fact_risk.csv",
]


def export_all(data_dir: Path, outputs_dir: Path, export_dir: Path) -> list[Path]:
    """Write all star-schema CSVs and return their paths."""
    export_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    facts = pd.read_csv(data_dir / "sales_inventory.csv", parse_dates=["week_start"])
    fact_sales = facts[
        [
            "sku_id", "week_start", "on_promo", "demand_units", "sales_units",
            "lost_sales_units", "inventory_end", "stockout",
        ]
    ]
    written.append(_write(fact_sales, export_dir / "fact_sales.csv"))

    dim_sku = pd.read_csv(data_dir / "sku_master.csv")
    written.append(_write(dim_sku, export_dir / "dim_sku.csv"))

    wisp = pd.read_csv(outputs_dir / "wisp_weekly.csv", parse_dates=["week_start"])
    written.append(_write(wisp, export_dir / "fact_wisp.csv"))

    forecasts = pd.read_csv(outputs_dir / "forecasts.csv", parse_dates=["week_start"])
    written.append(_write(forecasts, export_dir / "fact_forecasts.csv"))

    risk = pd.read_csv(outputs_dir / "stockout_risk_scores.csv", parse_dates=["week_start"])
    written.append(_write(risk, export_dir / "fact_risk.csv"))

    return written


def _write(df: pd.DataFrame, path: Path) -> Path:
    """Write one CSV with ISO dates and no index."""
    df.to_csv(path, index=False, date_format="%Y-%m-%d")
    return path


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--export-dir", type=Path, default=Path("exports"))
    args = parser.parse_args(argv)

    written = export_all(args.data_dir, args.outputs_dir, args.export_dir)
    for p in written:
        print(f"wrote {p}")
    print("Next: open POWERBI.md for the Power BI rebuild guide.")


if __name__ == "__main__":
    main()
