"""Weighted In-Stock Percentage (WISP) — the project's signature metric.

A plain in-stock percentage treats every SKU equally, so a stocked-out
slow mover masks a stocked-out best seller. WISP weights each SKU's
weekly in-stock indicator by its trailing sales velocity, so availability
of high-velocity SKUs dominates the score:

    WISP_t = sum_i(v_it * s_it) / sum_i(v_it)

where ``s_it`` is 1 if SKU *i* was in stock at the end of week *t* and
``v_it`` is its trailing N-week mean of fulfilled sales (default N=8).

Outputs
-------
outputs/wisp_weekly.csv  per category x week plus an OVERALL rollup

Run as::

    python -m src.wisp --data-dir data --out-dir outputs
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TRAILING_WEEKS = 8


def compute_velocity(facts: pd.DataFrame, trailing_weeks: int = TRAILING_WEEKS) -> pd.Series:
    """Trailing mean of fulfilled sales per SKU, shifted one week.

    The shift makes the weight strictly historical: week *t*'s weight uses
    sales through week *t-1*, so a stockout in week *t* cannot deflate its
    own weight. The first observed week falls back to that SKU's overall
    mean so early weeks still carry sensible weights.
    """
    facts = facts.sort_values(["sku_id", "week_idx"])
    grouped = facts.groupby("sku_id")["sales_units"]
    velocity = grouped.transform(
        lambda s: s.rolling(trailing_weeks, min_periods=1).mean().shift(1)
    )
    fallback = grouped.transform("mean")
    return velocity.fillna(fallback).clip(lower=0.0)


def compute_wisp(
    facts: pd.DataFrame,
    sku_master: pd.DataFrame,
    trailing_weeks: int = TRAILING_WEEKS,
) -> pd.DataFrame:
    """Compute weekly WISP per category plus an OVERALL row per week.

    Returns a tidy frame with columns
    ``week_start, category, wisp, plain_in_stock_pct, n_skus``.
    """
    df = facts.merge(sku_master[["sku_id", "category"]], on="sku_id", how="left")
    df = df.sort_values(["sku_id", "week_idx"]).reset_index(drop=True)
    df["in_stock"] = (df["inventory_end"] > 0).astype(float)
    df["velocity"] = compute_velocity(df, trailing_weeks)
    df["weighted_in_stock"] = df["velocity"] * df["in_stock"]

    def _agg(g: pd.DataFrame) -> pd.Series:
        denom = g["velocity"].sum()
        wisp = g["weighted_in_stock"].sum() / denom if denom > 0 else float("nan")
        return pd.Series(
            {
                "wisp": wisp,
                "plain_in_stock_pct": g["in_stock"].mean(),
                "n_skus": g["sku_id"].nunique(),
            }
        )

    by_cat = (
        df.groupby(["week_start", "category"])[["velocity", "weighted_in_stock", "in_stock", "sku_id"]]
        .apply(_agg)
        .reset_index()
    )
    overall = (
        df.groupby("week_start")[["velocity", "weighted_in_stock", "in_stock", "sku_id"]]
        .apply(_agg)
        .reset_index()
    )
    overall["category"] = "OVERALL"
    out = pd.concat([by_cat, overall], ignore_index=True)
    out["n_skus"] = out["n_skus"].astype(int)
    return out.sort_values(["category", "week_start"]).reset_index(drop=True)


def summarize(wisp: pd.DataFrame) -> pd.DataFrame:
    """Mean WISP and plain in-stock rate per category across all weeks."""
    return (
        wisp.groupby("category")[["wisp", "plain_in_stock_pct"]]
        .mean()
        .round(4)
        .sort_values("wisp")
        .reset_index()
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--trailing-weeks", type=int, default=TRAILING_WEEKS)
    args = parser.parse_args(argv)

    facts = pd.read_csv(args.data_dir / "sales_inventory.csv", parse_dates=["week_start"])
    sku_master = pd.read_csv(args.data_dir / "sku_master.csv")

    wisp = compute_wisp(facts, sku_master, args.trailing_weeks)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "wisp_weekly.csv"
    wisp.to_csv(out_path, index=False)

    summary = summarize(wisp)
    print(f"Wrote {out_path} ({len(wisp):,} rows)\n")
    print("Mean WISP vs plain in-stock % by category (all weeks):")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
