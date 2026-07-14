"""Per-SKU weekly sales forecasting with gradient-boosted trees.

A single global HistGradientBoostingRegressor is trained across all SKUs
on lag and rolling-window features plus calendar and promo signals. A
global tree model was chosen over per-SKU classical models (ETS/ARIMA)
because it pools strength across 200 short weekly series, natively
handles promo/holiday regressors, and trains in seconds.

Backtesting uses an expanding-window time-series split: the model is
refit on all data before each fold's start and evaluated on the fold's
weeks only, so no future information leaks into training.

Outputs
-------
outputs/forecasts.csv          backtest predictions (per SKU x week x fold)
assets/forecast_examples.png   actual vs predicted for 6 example SKUs

Run as::

    python -m src.forecast --data-dir data --out-dir outputs --assets-dir assets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

RANDOM_STATE = 42
LAGS = [1, 2, 4, 8, 52]
ROLLS = [4, 8]
N_FOLDS = 3
FOLD_WEEKS = 8  # each backtest fold covers 8 weeks

FEATURES = (
    [f"lag_{k}" for k in LAGS]
    + [f"rmean_{w}" for w in ROLLS]
    + ["week_of_year", "on_promo", "category_code", "unit_price"]
)


def build_features(facts: pd.DataFrame, sku_master: pd.DataFrame) -> pd.DataFrame:
    """Assemble the supervised learning table with lag/rolling features.

    The target is ``sales_units``. All lag/rolling features are shifted so
    that predicting week *t* only uses information through week *t-1*.
    """
    df = facts.merge(
        sku_master[["sku_id", "category", "unit_price"]], on="sku_id", how="left"
    )
    df = df.sort_values(["sku_id", "week_idx"]).reset_index(drop=True)
    g = df.groupby("sku_id")["sales_units"]
    for k in LAGS:
        df[f"lag_{k}"] = g.shift(k)
    for w in ROLLS:
        df[f"rmean_{w}"] = g.transform(lambda s, w=w: s.shift(1).rolling(w).mean())
    df["week_of_year"] = pd.to_datetime(df["week_start"]).dt.isocalendar().week.astype(int)
    df["category_code"] = df["category"].astype("category").cat.codes
    # Longest lookback is lag_52; keep rows where short-horizon features exist
    # and fill the annual lag with the 8-week mean when history is too short.
    df["lag_52"] = df["lag_52"].fillna(df["rmean_8"])
    return df.dropna(subset=[f"lag_{k}" for k in LAGS] + [f"rmean_{w}" for w in ROLLS])


def make_model() -> HistGradientBoostingRegressor:
    """Instantiate the regressor with fixed hyperparameters."""
    return HistGradientBoostingRegressor(
        loss="poisson",
        max_iter=300,
        learning_rate=0.08,
        max_depth=6,
        random_state=RANDOM_STATE,
    )


def backtest(df: pd.DataFrame) -> pd.DataFrame:
    """Expanding-window backtest over the last ``N_FOLDS * FOLD_WEEKS`` weeks.

    Returns one row per SKU x week in the test folds with columns
    ``fold, sku_id, category, week_start, actual, predicted``.
    """
    max_week = int(df["week_idx"].max())
    results: list[pd.DataFrame] = []
    for fold in range(N_FOLDS):
        test_start = max_week + 1 - (N_FOLDS - fold) * FOLD_WEEKS
        test_end = test_start + FOLD_WEEKS - 1
        train = df[df["week_idx"] < test_start]
        test = df[(df["week_idx"] >= test_start) & (df["week_idx"] <= test_end)]
        model = make_model()
        model.fit(train[FEATURES], train["sales_units"])
        pred = np.clip(model.predict(test[FEATURES]), 0.0, None)
        results.append(
            pd.DataFrame(
                {
                    "fold": fold + 1,
                    "sku_id": test["sku_id"].to_numpy(),
                    "category": test["category"].to_numpy(),
                    "week_start": test["week_start"].to_numpy(),
                    "actual": test["sales_units"].to_numpy(),
                    "predicted": np.round(pred, 2),
                }
            )
        )
    return pd.concat(results, ignore_index=True)


def wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Weighted absolute percentage error: sum(|e|) / sum(|actual|)."""
    denom = np.abs(actual).sum()
    return float(np.abs(actual - predicted).sum() / denom) if denom > 0 else float("nan")


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute percentage error over weeks with non-zero actuals."""
    mask = actual > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs(actual[mask] - predicted[mask]) / actual[mask]))


def metrics_table(results: pd.DataFrame) -> pd.DataFrame:
    """Per-category and overall MAPE/WAPE on the backtest predictions."""
    rows: list[dict[str, object]] = []
    for cat, g in results.groupby("category"):
        rows.append(
            {
                "category": cat,
                "MAPE": mape(g["actual"].to_numpy(), g["predicted"].to_numpy()),
                "WAPE": wape(g["actual"].to_numpy(), g["predicted"].to_numpy()),
            }
        )
    rows.append(
        {
            "category": "OVERALL",
            "MAPE": mape(results["actual"].to_numpy(), results["predicted"].to_numpy()),
            "WAPE": wape(results["actual"].to_numpy(), results["predicted"].to_numpy()),
        }
    )
    return pd.DataFrame(rows).round(4)


def plot_examples(results: pd.DataFrame, path: Path, n_examples: int = 6) -> None:
    """Plot actual vs predicted for the highest-volume SKUs in the backtest."""
    top = (
        results.groupby("sku_id")["actual"].sum().sort_values(ascending=False).head(n_examples).index
    )
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for ax, sku in zip(axes.flat, top):
        g = results[results["sku_id"] == sku].sort_values("week_start")
        ax.plot(g["week_start"], g["actual"], color="#4C78A8", lw=1.6, label="actual")
        ax.plot(g["week_start"], g["predicted"], color="#E45756", lw=1.6, ls="--", label="predicted")
        ax.set_title(f"{sku} ({g['category'].iloc[0]})", fontsize=9)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Backtest: actual vs predicted weekly sales (top-volume SKUs)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
    args = parser.parse_args(argv)

    facts = pd.read_csv(args.data_dir / "sales_inventory.csv", parse_dates=["week_start"])
    sku_master = pd.read_csv(args.data_dir / "sku_master.csv")

    df = build_features(facts, sku_master)
    results = backtest(df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_dir / "forecasts.csv", index=False)
    plot_examples(results, args.assets_dir / "forecast_examples.png")

    table = metrics_table(results)
    print(
        f"Backtest: {N_FOLDS} expanding-window folds x {FOLD_WEEKS} weeks "
        f"({results['week_start'].min().date()} .. {results['week_start'].max().date()})"
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
