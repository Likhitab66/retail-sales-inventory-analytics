"""Shared fixtures: a small simulated dataset reused across test modules."""

from __future__ import annotations

import pandas as pd
import pytest

from src.generate_data import SimConfig, generate


@pytest.fixture(scope="session")
def small_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """A 30-SKU x 80-week simulation (seed 42), shared session-wide for speed."""
    cfg = SimConfig(n_skus=30, n_weeks=80, seed=42)
    return generate(cfg)
