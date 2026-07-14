"""Stockout risk model: predict next-4-weeks stockout probability per SKU.

A RandomForestClassifier is trained on weekly SKU snapshots. For each SKU
and week *t* the label is 1 if the SKU stocks out in any of weeks
``t+1 .. t+4``. Features are strictly known at week *t*: sales-velocity
level and trend, trailing in-stock rate (per-SKU WISP) and its trend,
weeks of inventory cover, supplier lead time, and the promo calendar for
the label window (promotions are planned ahead, so they are legitimately
known in advance).

The train/test split is by time with a 4-week embargo so no label window
leaks across the boundary.

Outputs
-------
outputs/stockout_risk_scores.csv   latest risk score per SKU
assets/feature_importance.png      random-forest feature importances
assets/risk_precision_recall.png   precision-recall curve on the test set

Run as::

    python -m src.stockout_risk --data-dir data --out-dir outputs --assets-dir assets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.wisp import compute_velocity

HORIZON = 4  # label window length in weeks
TRAILING = 8  # trailing window for velocity / in-stock rate
RANDOM_STATE = 42

FEATURES = [
    "velocity",
    "velocity_trend",
    "in_stock_rate",
    "in_stock_trend",
    "cover_weeks",
    "lead_time_weeks",
    "promo_next_4w",
    "on_promo",
]


def build_features(facts: pd.DataFrame, sku_master: pd.DataFrame) -> pd.DataFrame:
    """Build the per-SKU-week feature/label table.

    Rows whose label window would extend past the end of the data are
    dropped (their label is undefined).
    """
    df = facts.merge(
        sku_master[["sku_id", "category", "lead_time_weeks"]], on="sku_id", how="left"
    )
    df = df.sort_values(["sku_id", "week_idx"]).reset_index(drop=True)

    df["velocity"] = compute_velocity(df, TRAILING)
    velocity_prev = df.groupby("sku_id")["velocity"].shift(TRAILING)
    df["velocity_trend"] = (df["velocity"] - velocity_prev) / (velocity_prev + 1.0)

    df["in_stock"] = (df["inventory_end"] > 0).astype(float)
    df["in_stock_rate"] = df.groupby("sku_id")["in_stock"].transform(
        lambda s: s.rolling(TRAILING, min_periods=1).mean().shift(1)
    )
    df["in_stock_trend"] = df["in_stock_rate"] - df.groupby("sku_id")["in_stock_rate"].shift(TRAILING)

    df["cover_weeks"] = df["inventory_end"] / (df["velocity"] + 1.0)

    # Promo calendar over the label window t+1..t+4 (known in advance,
    # since promotions are planned): shift(-1) aligns week t+1 at t, the
    # rolling sum then aggregates 4 weeks, and the final shift re-anchors
    # the window sum back to week t.
    df["promo_next_4w"] = df.groupby("sku_id")["on_promo"].transform(
        lambda s: s.shift(-1).rolling(HORIZON, min_periods=1).sum().shift(-(HORIZON - 1))
    )

    # Label: any stockout in t+1..t+4 (same alignment trick, strict window).
    df["label"] = df.groupby("sku_id")["stockout"].transform(
        lambda s: s.shift(-1).rolling(HORIZON, min_periods=HORIZON).max().shift(-(HORIZON - 1))
    )

    df = df.dropna(subset=["label", "in_stock_rate", "promo_next_4w"]).copy()
    df["label"] = df["label"].astype(int)
    df[["velocity_trend", "in_stock_trend"]] = df[["velocity_trend", "in_stock_trend"]].fillna(0.0)
    return df


def split_by_time(df: pd.DataFrame, test_frac: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split feature rows by week with a HORIZON-week embargo before the test start."""
    weeks = np.sort(df["week_idx"].unique())
    split_week = weeks[int(len(weeks) * (1.0 - test_frac))]
    train = df[df["week_idx"] + HORIZON < split_week]
    test = df[df["week_idx"] >= split_week]
    return train, test


def train_model(train: pd.DataFrame) -> RandomForestClassifier:
    """Fit the random forest on the training rows."""
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(train[FEATURES], train["label"])
    return model


def evaluate(model: RandomForestClassifier, test: pd.DataFrame) -> dict[str, float]:
    """Precision/recall/F1 at the 0.5 threshold plus average precision."""
    proba = model.predict_proba(test[FEATURES])[:, 1]
    pred = (proba >= 0.5).astype(int)
    y = test["label"]
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "average_precision": average_precision_score(y, proba),
        "base_rate": float(y.mean()),
        "n_test": float(len(y)),
    }


def plot_feature_importance(model: RandomForestClassifier, path: Path) -> None:
    """Save a horizontal bar chart of feature importances."""
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color="#4C78A8")
    ax.set_xlabel("Importance (mean decrease in impurity)")
    ax.set_title("Stockout risk model — feature importances")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_precision_recall(
    model: RandomForestClassifier, test: pd.DataFrame, path: Path
) -> None:
    """Save the precision-recall curve on the held-out test period."""
    proba = model.predict_proba(test[FEATURES])[:, 1]
    prec, rec, _ = precision_recall_curve(test["label"], proba)
    ap = average_precision_score(test["label"], proba)
    base = test["label"].mean()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(rec, prec, color="#E45756", lw=2, label=f"model (AP = {ap:.3f})")
    ax.axhline(base, color="grey", ls="--", lw=1, label=f"no-skill baseline ({base:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Stockout risk — precision-recall (held-out weeks)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def score_latest(model: RandomForestClassifier, df: pd.DataFrame) -> pd.DataFrame:
    """Score every SKU at its most recent feature week."""
    latest = df.loc[df.groupby("sku_id")["week_idx"].idxmax()].copy()
    latest["stockout_risk"] = model.predict_proba(latest[FEATURES])[:, 1]
    # predict_proba with n_jobs=-1 sums tree votes in nondeterministic order,
    # wobbling the last float ulp; round so written CSVs are byte-reproducible.
    for col in ("stockout_risk", "cover_weeks", "velocity"):
        latest[col] = latest[col].round(6)
    cols = ["sku_id", "category", "week_start", "stockout_risk", "cover_weeks", "velocity", "lead_time_weeks"]
    return latest[cols].sort_values("stockout_risk", ascending=False).reset_index(drop=True)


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
    train, test = split_by_time(df)
    model = train_model(train)
    metrics = evaluate(model, test)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    scores = score_latest(model, df)
    scores.to_csv(args.out_dir / "stockout_risk_scores.csv", index=False)
    plot_feature_importance(model, args.assets_dir / "feature_importance.png")
    plot_precision_recall(model, test, args.assets_dir / "risk_precision_recall.png")

    print(f"Train rows: {len(train):,} | Test rows: {len(test):,} (time split, {HORIZON}-week embargo)")
    print(
        "Test metrics @0.5 — "
        f"precision: {metrics['precision']:.3f} | recall: {metrics['recall']:.3f} | "
        f"F1: {metrics['f1']:.3f} | AP: {metrics['average_precision']:.3f} "
        f"(base rate {metrics['base_rate']:.3f})"
    )
    print("\nTop 10 at-risk SKUs (latest week):")
    print(scores.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
