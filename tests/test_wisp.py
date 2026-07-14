"""WISP math verified against a tiny hand-computed fixture.

Fixture (trailing window = 2 weeks, both SKUs in category "Grocery"):

  SKU A sales [10, 10, 0], in stock weeks 0-1, stocked out week 2
  SKU B sales [ 2,  2, 2], always in stock

Velocity (trailing mean shifted 1 week; week 0 falls back to the SKU mean):

  A: [20/3, 10, 10]      B: [2, 2, 2]

Expected WISP:

  week 0: (20/3 + 2) / (20/3 + 2)  = 1.0
  week 1: (10 + 2) / (10 + 2)      = 1.0
  week 2: (0 + 2) / (10 + 2)       = 1/6
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.wisp import compute_velocity, compute_wisp, summarize


@pytest.fixture()
def tiny_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    weeks = pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-15"])
    facts = pd.DataFrame(
        {
            "sku_id": ["A"] * 3 + ["B"] * 3,
            "week_start": list(weeks) * 2,
            "week_idx": [0, 1, 2] * 2,
            "sales_units": [10, 10, 0, 2, 2, 2],
            "inventory_end": [5, 5, 0, 1, 1, 1],
        }
    )
    sku_master = pd.DataFrame({"sku_id": ["A", "B"], "category": ["Grocery", "Grocery"]})
    return facts, sku_master


def test_velocity_hand_computed(tiny_fixture: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    facts, _ = tiny_fixture
    velocity = compute_velocity(facts, trailing_weeks=2)
    expected = np.array([20 / 3, 10.0, 10.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(velocity.to_numpy(), expected)


def test_wisp_hand_computed(tiny_fixture: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    facts, sku_master = tiny_fixture
    wisp = compute_wisp(facts, sku_master, trailing_weeks=2)
    overall = wisp[wisp["category"] == "OVERALL"].sort_values("week_start")
    np.testing.assert_allclose(overall["wisp"].to_numpy(), [1.0, 1.0, 1 / 6])
    np.testing.assert_allclose(overall["plain_in_stock_pct"].to_numpy(), [1.0, 1.0, 0.5])
    # Single category -> category rows must equal the overall rows.
    grocery = wisp[wisp["category"] == "Grocery"].sort_values("week_start")
    np.testing.assert_allclose(grocery["wisp"].to_numpy(), overall["wisp"].to_numpy())


def test_wisp_bounded_on_simulated_data(
    small_dataset: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    sku_master, facts = small_dataset
    wisp = compute_wisp(facts, sku_master)
    assert wisp["wisp"].between(0.0, 1.0).all()
    assert wisp["plain_in_stock_pct"].between(0.0, 1.0).all()
    assert (wisp["category"] == "OVERALL").any()
    summary = summarize(wisp)
    assert {"category", "wisp", "plain_in_stock_pct"} <= set(summary.columns)
