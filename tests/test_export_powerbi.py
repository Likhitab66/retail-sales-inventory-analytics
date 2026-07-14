"""Power BI export: all star-schema files are produced with expected columns."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.export_powerbi import EXPORT_FILES, export_all


def test_export_produces_all_files(
    small_dataset: tuple[pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    sku_master, facts = small_dataset
    data_dir = tmp_path / "data"
    outputs_dir = tmp_path / "outputs"
    export_dir = tmp_path / "exports"
    data_dir.mkdir()
    outputs_dir.mkdir()

    facts.to_csv(data_dir / "sales_inventory.csv", index=False)
    sku_master.to_csv(data_dir / "sku_master.csv", index=False)
    # Minimal stand-ins for the upstream module outputs.
    pd.DataFrame(
        {"week_start": ["2024-01-01"], "category": ["OVERALL"], "wisp": [0.98],
         "plain_in_stock_pct": [0.97], "n_skus": [30]}
    ).to_csv(outputs_dir / "wisp_weekly.csv", index=False)
    pd.DataFrame(
        {"fold": [1], "sku_id": ["SKU-0001"], "category": ["Grocery"],
         "week_start": ["2025-06-01"], "actual": [10], "predicted": [9.5]}
    ).to_csv(outputs_dir / "forecasts.csv", index=False)
    pd.DataFrame(
        {"sku_id": ["SKU-0001"], "category": ["Grocery"], "week_start": ["2025-06-01"],
         "stockout_risk": [0.42], "cover_weeks": [2.5], "velocity": [12.0],
         "lead_time_weeks": [2]}
    ).to_csv(outputs_dir / "stockout_risk_scores.csv", index=False)

    written = export_all(data_dir, outputs_dir, export_dir)

    assert sorted(p.name for p in written) == sorted(EXPORT_FILES)
    for name in EXPORT_FILES:
        assert (export_dir / name).exists()

    fact_sales = pd.read_csv(export_dir / "fact_sales.csv")
    assert {"sku_id", "week_start", "demand_units", "sales_units", "stockout"} <= set(
        fact_sales.columns
    )
    dim_sku = pd.read_csv(export_dir / "dim_sku.csv")
    assert dim_sku["sku_id"].is_unique
