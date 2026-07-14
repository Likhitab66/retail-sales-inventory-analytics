"""Synthetic retail sales & inventory data generator.

Simulates ~200 SKUs across 6 product categories over 104 weeks of weekly
data with annual seasonality, holiday spikes, promotions, supplier lead
times, a reorder-point inventory policy, and lost-sales stockouts.

Outputs
-------
data/sku_master.csv       one row per SKU (category, price, supplier, lead time, ...)
data/sales_inventory.csv  one row per SKU x week (demand, fulfilled sales, inventory, ...)

Run as::

    python -m src.generate_data --out-dir data --seed 42
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_SKUS = 200
N_WEEKS = 104
START_DATE = "2024-01-01"

CATEGORIES: dict[str, dict[str, float]] = {
    # category -> {base demand scale, seasonal amplitude, holiday lift}
    "Grocery": {"base": 60.0, "seasonal_amp": 0.10, "holiday_lift": 0.35},
    "Beverages": {"base": 45.0, "seasonal_amp": 0.30, "holiday_lift": 0.25},
    "Home & Kitchen": {"base": 18.0, "seasonal_amp": 0.15, "holiday_lift": 0.60},
    "Electronics": {"base": 10.0, "seasonal_amp": 0.12, "holiday_lift": 0.90},
    "Apparel": {"base": 22.0, "seasonal_amp": 0.40, "holiday_lift": 0.50},
    "Health & Beauty": {"base": 30.0, "seasonal_amp": 0.18, "holiday_lift": 0.30},
}

SUPPLIERS: dict[str, int] = {
    # supplier -> lead time in weeks
    "Acme Distribution": 1,
    "Northwind Traders": 2,
    "Pacific Wholesale": 3,
    "Global Imports Co": 4,
}

# Week-of-year windows with elevated demand (Thanksgiving/Christmas, back to school).
HOLIDAY_WEEKS: frozenset[int] = frozenset({47, 48, 49, 50, 51, 52, 33, 34})


@dataclass(frozen=True)
class SimConfig:
    """Configuration for the simulation."""

    n_skus: int = N_SKUS
    n_weeks: int = N_WEEKS
    seed: int = 42
    promo_prob: float = 0.08  # chance a SKU is on promo in any week
    promo_lift: float = 0.45  # fractional demand lift while on promo
    service_target_weeks: float = 3.0  # reorder point in weeks of expected demand


def build_sku_master(cfg: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Create the SKU dimension table.

    Each SKU gets a category, unit price, supplier (which fixes its lead
    time), and a latent base weekly demand drawn around the category mean.
    """
    cats = list(CATEGORIES)
    sup = list(SUPPLIERS)
    rows: list[dict[str, object]] = []
    for i in range(cfg.n_skus):
        cat = cats[i % len(cats)]
        params = CATEGORIES[cat]
        supplier = sup[int(rng.integers(0, len(sup)))]
        base = float(params["base"]) * float(rng.lognormal(mean=0.0, sigma=0.45))
        rows.append(
            {
                "sku_id": f"SKU-{i + 1:04d}",
                "category": cat,
                "supplier": supplier,
                "lead_time_weeks": SUPPLIERS[supplier],
                "unit_price": round(float(rng.uniform(2.0, 120.0)), 2),
                "base_weekly_demand": round(base, 2),
            }
        )
    return pd.DataFrame(rows)


def _weekly_demand(
    base: float,
    week_idx: np.ndarray,
    week_of_year: np.ndarray,
    seasonal_amp: float,
    holiday_lift: float,
    phase: float,
    on_promo: np.ndarray,
    promo_lift: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute non-negative integer demand for one SKU across all weeks."""
    seasonal = 1.0 + seasonal_amp * np.sin(2.0 * np.pi * (week_of_year / 52.0) + phase)
    holiday = np.where(np.isin(week_of_year, list(HOLIDAY_WEEKS)), 1.0 + holiday_lift, 1.0)
    promo = np.where(on_promo, 1.0 + promo_lift, 1.0)
    trend = 1.0 + 0.001 * week_idx  # mild secular growth
    mean = base * seasonal * holiday * promo * trend
    noise = rng.normal(loc=1.0, scale=0.18, size=mean.shape)
    return np.maximum(0, np.round(mean * np.maximum(noise, 0.0))).astype(int)


def simulate_sku(
    sku: pd.Series,
    cfg: SimConfig,
    week_starts: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate demand, orders, receipts, and on-hand inventory for one SKU.

    Inventory follows a reorder-point policy: when inventory position
    (on hand + on order) drops below ``service_target_weeks`` of expected
    demand, an order for ``2 * reorder_point`` units is placed and arrives
    after the supplier lead time. Demand that exceeds on-hand stock is
    lost (recorded in ``demand_units`` but not ``sales_units``).
    """
    n = cfg.n_weeks
    week_idx = np.arange(n)
    week_of_year = week_starts.isocalendar().week.astype("int64").to_numpy()
    params = CATEGORIES[str(sku["category"])]
    phase = rng.uniform(0.0, 2.0 * np.pi)
    on_promo = rng.random(n) < cfg.promo_prob
    demand = _weekly_demand(
        base=float(sku["base_weekly_demand"]),
        week_idx=week_idx,
        week_of_year=week_of_year,
        seasonal_amp=float(params["seasonal_amp"]),
        holiday_lift=float(params["holiday_lift"]),
        phase=phase,
        on_promo=on_promo,
        promo_lift=cfg.promo_lift,
        rng=rng,
    )

    lead = int(sku["lead_time_weeks"])
    expected_weekly = float(sku["base_weekly_demand"])
    reorder_point = int(np.ceil(cfg.service_target_weeks * expected_weekly))
    order_qty = 2 * reorder_point

    on_hand = order_qty  # start fully stocked
    pipeline = np.zeros(n + lead + 1, dtype=int)  # receipts scheduled by week
    on_order = 0

    sales = np.zeros(n, dtype=int)
    inv_start = np.zeros(n, dtype=int)
    inv_end = np.zeros(n, dtype=int)
    received = np.zeros(n, dtype=int)
    ordered = np.zeros(n, dtype=int)

    for t in range(n):
        on_hand += pipeline[t]
        on_order -= pipeline[t]
        received[t] = pipeline[t]
        inv_start[t] = on_hand
        sales[t] = min(int(demand[t]), on_hand)
        on_hand -= sales[t]
        inv_end[t] = on_hand
        if on_hand + on_order <= reorder_point:
            pipeline[t + lead] += order_qty
            on_order += order_qty
            ordered[t] = order_qty

    return pd.DataFrame(
        {
            "sku_id": sku["sku_id"],
            "week_start": week_starts,
            "week_idx": week_idx,
            "on_promo": on_promo.astype(int),
            "demand_units": demand,
            "sales_units": sales,
            "lost_sales_units": demand - sales,
            "inventory_start": inv_start,
            "inventory_end": inv_end,
            "units_received": received,
            "units_ordered": ordered,
            "stockout": (inv_end == 0).astype(int),
        }
    )


def generate(cfg: SimConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the SKU master and the weekly sales/inventory fact table."""
    rng = np.random.default_rng(cfg.seed)
    sku_master = build_sku_master(cfg, rng)
    week_starts = pd.date_range(START_DATE, periods=cfg.n_weeks, freq="W-MON")
    frames = [simulate_sku(sku, cfg, week_starts, rng) for _, sku in sku_master.iterrows()]
    facts = pd.concat(frames, ignore_index=True)
    return sku_master, facts


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="output directory")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--n-skus", type=int, default=N_SKUS, help="number of SKUs")
    parser.add_argument("--n-weeks", type=int, default=N_WEEKS, help="number of weeks")
    args = parser.parse_args(argv)

    cfg = SimConfig(n_skus=args.n_skus, n_weeks=args.n_weeks, seed=args.seed)
    sku_master, facts = generate(cfg)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sku_master.to_csv(args.out_dir / "sku_master.csv", index=False)
    facts.to_csv(args.out_dir / "sales_inventory.csv", index=False)

    stockout_rate = facts["stockout"].mean()
    lost_share = facts["lost_sales_units"].sum() / max(facts["demand_units"].sum(), 1)
    print(f"Wrote {len(sku_master)} SKUs x {cfg.n_weeks} weeks -> {len(facts):,} rows")
    print(f"  stockout weeks: {stockout_rate:.1%} | lost demand share: {lost_share:.1%}")
    print(f"  files: {args.out_dir / 'sku_master.csv'}, {args.out_dir / 'sales_inventory.csv'}")


if __name__ == "__main__":
    main()
