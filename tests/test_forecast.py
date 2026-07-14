"""Forecast backtest: it runs, respects time order, and reports sane errors."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecast import FOLD_WEEKS, N_FOLDS, backtest, build_features, mape, metrics_table, wape


def test_error_metrics() -> None:
    actual = np.array([10.0, 20.0, 0.0])
    predicted = np.array([8.0, 22.0, 1.0])
    # WAPE = (2 + 2 + 1) / 30
    assert np.isclose(wape(actual, predicted), 5 / 30)
    # MAPE ignores the zero-actual week: mean(0.2, 0.1)
    assert np.isclose(mape(actual, predicted), 0.15)


def test_backtest_runs(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    sku_master, facts = small_dataset
    df = build_features(facts, sku_master)
    assert df[["lag_1", "rmean_4", "rmean_8", "lag_52"]].notna().all().all()

    results = backtest(df)
    assert set(results["fold"]) == set(range(1, N_FOLDS + 1))
    assert (results["predicted"] >= 0).all()
    # Each fold covers exactly FOLD_WEEKS distinct weeks.
    weeks_per_fold = results.groupby("fold")["week_start"].nunique()
    assert (weeks_per_fold == FOLD_WEEKS).all()
    # Backtest weeks are the tail of the series only.
    n_weeks = facts["week_idx"].nunique()
    tail_weeks = pd.to_datetime(facts["week_start"]).sort_values().unique()[
        n_weeks - N_FOLDS * FOLD_WEEKS :
    ]
    assert set(results["week_start"]) == set(tail_weeks)

    table = metrics_table(results)
    assert "OVERALL" in set(table["category"])
    assert (table["WAPE"] >= 0).all()
