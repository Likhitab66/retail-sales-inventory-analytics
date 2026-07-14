"""Stockout risk model: features, split hygiene, and probability outputs."""

from __future__ import annotations

import pandas as pd

from src.stockout_risk import (
    FEATURES,
    HORIZON,
    build_features,
    score_latest,
    split_by_time,
    train_model,
)


def test_features_and_labels(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    sku_master, facts = small_dataset
    df = build_features(facts, sku_master)
    assert set(FEATURES) <= set(df.columns)
    assert df[FEATURES].notna().all().all()
    assert df["label"].isin([0, 1]).all()
    # Label windows extend HORIZON weeks, so the last HORIZON weeks are dropped.
    assert df["week_idx"].max() == facts["week_idx"].max() - HORIZON


def test_time_split_has_embargo(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    sku_master, facts = small_dataset
    df = build_features(facts, sku_master)
    train, test = split_by_time(df)
    assert train["week_idx"].max() + HORIZON < test["week_idx"].min()
    assert len(train) > 0 and len(test) > 0


def test_model_outputs_probabilities(small_dataset: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    sku_master, facts = small_dataset
    df = build_features(facts, sku_master)
    train, test = split_by_time(df)
    model = train_model(train)
    proba = model.predict_proba(test[FEATURES])[:, 1]
    assert ((proba >= 0.0) & (proba <= 1.0)).all()

    scores = score_latest(model, df)
    assert len(scores) == sku_master["sku_id"].nunique()
    assert scores["stockout_risk"].between(0.0, 1.0).all()
    # Sorted most-risky first.
    assert scores["stockout_risk"].is_monotonic_decreasing
