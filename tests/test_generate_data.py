"""Schema and invariant tests for the synthetic data generator."""

from __future__ import annotations

import pandas as pd

from src.generate_data import CATEGORIES, SUPPLIERS, SimConfig, generate

FACT_COLUMNS = {
    "sku_id", "week_start", "week_idx", "on_promo", "demand_units", "sales_units",
    "lost_sales_units", "inventory_start", "inventory_end", "units_received",
    "units_ordered", "stockout",
}


def test_shapes_and_schema(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    sku_master, facts = small_dataset
    assert len(sku_master) == 30
    assert len(facts) == 30 * 80
    assert FACT_COLUMNS <= set(facts.columns)
    assert set(sku_master["category"]) <= set(CATEGORIES)
    assert set(sku_master["supplier"]) <= set(SUPPLIERS)


def test_sales_never_exceed_demand_or_stock(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    _, facts = small_dataset
    assert (facts["sales_units"] <= facts["demand_units"]).all()
    assert (facts["sales_units"] <= facts["inventory_start"]).all()
    assert (facts["lost_sales_units"] == facts["demand_units"] - facts["sales_units"]).all()


def test_inventory_balance(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    _, facts = small_dataset
    assert (facts["inventory_end"] == facts["inventory_start"] - facts["sales_units"]).all()
    assert (facts["inventory_end"] >= 0).all()
    assert (facts["stockout"] == (facts["inventory_end"] == 0).astype(int)).all()


def test_lost_sales_only_when_stocked_out(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    _, facts = small_dataset
    lost = facts[facts["lost_sales_units"] > 0]
    assert (lost["inventory_end"] == 0).all()


def test_lead_times_match_supplier(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    sku_master, _ = small_dataset
    expected = sku_master["supplier"].map(SUPPLIERS)
    assert (sku_master["lead_time_weeks"] == expected).all()


def test_determinism() -> None:
    cfg = SimConfig(n_skus=5, n_weeks=20, seed=42)
    m1, f1 = generate(cfg)
    m2, f2 = generate(cfg)
    pd.testing.assert_frame_equal(m1, m2)
    pd.testing.assert_frame_equal(f1, f2)
