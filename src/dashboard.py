"""Interactive Plotly dashboard + matplotlib static preview.

Reads the outputs of the WISP, risk, and forecast modules and renders a
single self-contained HTML dashboard (KPI cards, WISP-by-category trend,
top at-risk SKU table, forecast explorer with a SKU dropdown). A static
matplotlib preview of the same views is saved for the README.

Outputs
-------
outputs/dashboard.html         interactive dashboard (open in a browser)
assets/dashboard_overview.png  static preview of the main views

Run as::

    python -m src.dashboard --data-dir data --out-dir outputs --assets-dir assets
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

CAT_COLORS = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B", "#B279A2"]


def load_inputs(data_dir: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the upstream module outputs required by the dashboard."""
    return {
        "facts": pd.read_csv(data_dir / "sales_inventory.csv", parse_dates=["week_start"]),
        "wisp": pd.read_csv(out_dir / "wisp_weekly.csv", parse_dates=["week_start"]),
        "risk": pd.read_csv(out_dir / "stockout_risk_scores.csv", parse_dates=["week_start"]),
        "forecasts": pd.read_csv(out_dir / "forecasts.csv", parse_dates=["week_start"]),
    }


def compute_kpis(d: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Headline KPI values shown at the top of the dashboard."""
    facts, wisp, risk = d["facts"], d["wisp"], d["risk"]
    overall = wisp[wisp["category"] == "OVERALL"]
    latest_wisp = overall.sort_values("week_start")["wisp"].iloc[-1]
    lost_share = facts["lost_sales_units"].sum() / max(facts["demand_units"].sum(), 1)
    high_risk = int((risk["stockout_risk"] >= 0.5).sum())
    weekly_sales = facts.groupby("week_start")["sales_units"].sum()
    return {
        "Latest overall WISP": f"{latest_wisp:.1%}",
        "Lost demand share": f"{lost_share:.1%}",
        "SKUs at high stockout risk": f"{high_risk}",
        "Avg weekly units sold": f"{weekly_sales.mean():,.0f}",
    }


def build_html_dashboard(d: dict[str, pd.DataFrame], kpis: dict[str, str], path: Path) -> None:
    """Write the self-contained interactive HTML dashboard."""
    wisp, risk, forecasts = d["wisp"], d["risk"], d["forecasts"]

    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[
            [{"type": "indicator"}, {"type": "indicator"}],
            [{"type": "xy", "colspan": 2}, None],
            [{"type": "table"}, {"type": "xy"}],
        ],
        row_heights=[0.14, 0.42, 0.44],
        subplot_titles=(
            "", "", "Weighted In-Stock Percentage (WISP) by category",
            "Top 12 at-risk SKUs (next 4 weeks)", "Forecast explorer",
        ),
        vertical_spacing=0.10,
    )

    kpi_items = list(kpis.items())
    fig.add_trace(
        go.Indicator(
            mode="number",
            value=float(kpi_items[0][1].strip("%")),
            number={"suffix": "%", "font": {"size": 44}},
            title={"text": kpi_items[0][0]},
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Indicator(
            mode="number",
            value=int(kpi_items[2][1]),
            number={"font": {"size": 44}},
            title={"text": kpi_items[2][0]},
        ),
        row=1, col=2,
    )

    cats = [c for c in wisp["category"].unique() if c != "OVERALL"]
    for i, cat in enumerate(sorted(cats)):
        g = wisp[wisp["category"] == cat].sort_values("week_start")
        fig.add_trace(
            go.Scatter(
                x=g["week_start"], y=g["wisp"], name=cat, mode="lines",
                line={"color": CAT_COLORS[i % len(CAT_COLORS)], "width": 1.6},
            ),
            row=2, col=1,
        )
    overall = wisp[wisp["category"] == "OVERALL"].sort_values("week_start")
    fig.add_trace(
        go.Scatter(
            x=overall["week_start"], y=overall["wisp"], name="OVERALL", mode="lines",
            line={"color": "black", "width": 3},
        ),
        row=2, col=1,
    )

    top_risk = risk.head(12)
    fig.add_trace(
        go.Table(
            header={"values": ["SKU", "Category", "Risk", "Cover (wks)", "Lead time"],
                    "fill_color": "#4C78A8", "font": {"color": "white"}},
            cells={
                "values": [
                    top_risk["sku_id"],
                    top_risk["category"],
                    top_risk["stockout_risk"].round(3),
                    top_risk["cover_weeks"].round(1),
                    top_risk["lead_time_weeks"],
                ]
            },
        ),
        row=3, col=1,
    )

    # Forecast explorer: one dropdown entry per example SKU.
    example_skus = (
        forecasts.groupby("sku_id")["actual"].sum().sort_values(ascending=False).head(10).index.tolist()
    )
    n_before = len(fig.data)
    for i, sku in enumerate(example_skus):
        g = forecasts[forecasts["sku_id"] == sku].sort_values("week_start")
        visible = i == 0
        fig.add_trace(
            go.Scatter(x=g["week_start"], y=g["actual"], name="actual", visible=visible,
                       mode="lines+markers", line={"color": "#4C78A8"}, showlegend=False),
            row=3, col=2,
        )
        fig.add_trace(
            go.Scatter(x=g["week_start"], y=g["predicted"], name="predicted", visible=visible,
                       mode="lines", line={"color": "#E45756", "dash": "dash"}, showlegend=False),
            row=3, col=2,
        )
    buttons = []
    for i, sku in enumerate(example_skus):
        vis = [True] * n_before + [False] * (2 * len(example_skus))
        vis[n_before + 2 * i] = vis[n_before + 2 * i + 1] = True
        buttons.append({"label": sku, "method": "update", "args": [{"visible": vis}]})

    fig.update_layout(
        title={"text": "Retail Sales & Inventory Analytics", "x": 0.5, "font": {"size": 22}},
        height=1100,
        template="plotly_white",
        updatemenus=[{
            "buttons": buttons, "direction": "down", "x": 0.99, "y": 0.30,
            "xanchor": "right", "yanchor": "top",
        }],
        legend={"orientation": "h", "y": 0.62},
    )
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    fig.write_html(path, include_plotlyjs=True)  # self-contained, works offline


def build_static_preview(d: dict[str, pd.DataFrame], kpis: dict[str, str], path: Path) -> None:
    """Save a matplotlib preview mirroring the dashboard's main views."""
    wisp, risk, forecasts = d["wisp"], d["risk"], d["forecasts"]
    fig = plt.figure(figsize=(12, 8.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.6, 1.6, 1.6], hspace=0.55, wspace=0.25)

    # KPI cards.
    ax_kpi = fig.add_subplot(gs[0, :])
    ax_kpi.axis("off")
    for i, (label, value) in enumerate(kpis.items()):
        x = 0.125 + i * 0.25
        ax_kpi.text(x, 0.62, value, ha="center", fontsize=17, fontweight="bold", color="#2B4C7E")
        ax_kpi.text(x, 0.12, label, ha="center", fontsize=9, color="dimgray")

    # WISP by category.
    ax1 = fig.add_subplot(gs[1, :])
    cats = sorted(c for c in wisp["category"].unique() if c != "OVERALL")
    for i, cat in enumerate(cats):
        g = wisp[wisp["category"] == cat].sort_values("week_start")
        ax1.plot(g["week_start"], g["wisp"], lw=1.2, label=cat, color=CAT_COLORS[i % len(CAT_COLORS)])
    overall = wisp[wisp["category"] == "OVERALL"].sort_values("week_start")
    ax1.plot(overall["week_start"], overall["wisp"], lw=2.4, color="black", label="OVERALL")
    ax1.set_title("Weighted In-Stock Percentage (WISP) by category")
    ax1.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax1.legend(fontsize=7, ncol=4)

    # Top at-risk SKUs.
    ax2 = fig.add_subplot(gs[2, 0])
    top = risk.head(10).iloc[::-1]
    ax2.barh(top["sku_id"], top["stockout_risk"], color="#E45756")
    ax2.set_title("Top 10 at-risk SKUs (next 4 weeks)")
    ax2.set_xlabel("Predicted stockout probability")
    ax2.tick_params(axis="y", labelsize=7)

    # Forecast example.
    ax3 = fig.add_subplot(gs[2, 1])
    sku = forecasts.groupby("sku_id")["actual"].sum().idxmax()
    g = forecasts[forecasts["sku_id"] == sku].sort_values("week_start")
    ax3.plot(g["week_start"], g["actual"], color="#4C78A8", lw=1.6, label="actual")
    ax3.plot(g["week_start"], g["predicted"], color="#E45756", ls="--", lw=1.6, label="predicted")
    ax3.set_title(f"Forecast example: {sku}")
    ax3.tick_params(axis="x", labelrotation=45, labelsize=7)
    ax3.legend(fontsize=8)

    fig.suptitle("Retail Sales & Inventory Analytics — dashboard preview", fontsize=14)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--assets-dir", type=Path, default=Path("assets"))
    args = parser.parse_args(argv)

    d = load_inputs(args.data_dir, args.out_dir)
    kpis = compute_kpis(d)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.out_dir / "dashboard.html"
    png_path = args.assets_dir / "dashboard_overview.png"
    build_html_dashboard(d, kpis, html_path)
    build_static_preview(d, kpis, png_path)

    print("KPIs: " + " | ".join(f"{k}: {v}" for k, v in kpis.items()))
    print(f"Wrote {html_path} and {png_path}")


if __name__ == "__main__":
    main()
