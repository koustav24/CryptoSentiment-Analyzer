"""Compute EDA summaries and sentiment-based performance metrics."""
from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import CLASS_COL, SENTIMENT_ORDER, TRADE_COLS


def eda_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive stats for key numeric trade columns."""
    numeric_cols = [
        TRADE_COLS["price"],
        TRADE_COLS["size_usd"],
        TRADE_COLS["closed_pnl"],
        TRADE_COLS["fee"],
        "value",            # Fear/Greed score
    ]
    cols = [c for c in numeric_cols if c in df.columns]
    summary = df[cols].describe().T
    summary.index.name = "Feature"
    return summary.round(4)


def compute_summary_stats(
    df: pd.DataFrame, group_col: str = CLASS_COL
) -> pd.DataFrame:
    """
    Compute KPIs grouped by sentiment category:
      total_trades, win_rate_pct, avg_pnl, median_pnl,
      avg_trade_size_usd, buy_ratio, sell_ratio.

    Note: leverage is NOT included — no leverage column exists in the
    source trade data (Hyperliquid export).  Use avg_trade_size_usd as
    a position-sizing proxy instead.
    """
    pnl = TRADE_COLS["closed_pnl"]
    size = TRADE_COLS["size_usd"]
    side = TRADE_COLS["side"]

    def win_rate(x: pd.Series) -> float:
        return (x > 0).mean() * 100

    def buy_ratio(x: pd.Series) -> float:
        buys = (x.str.lower() == "buy").sum()
        return round(buys / len(x), 4) if len(x) else float("nan")

    agg = df.groupby(group_col, observed=True).agg(
        total_trades=(pnl, "count"),
        win_rate_pct=(pnl, win_rate),
        avg_pnl=(pnl, "mean"),
        median_pnl=(pnl, "median"),
        avg_trade_size_usd=(size, "mean"),
        buy_ratio=(side, buy_ratio),
    )
    agg["sell_ratio"] = (1 - agg["buy_ratio"]).round(4)
    agg["win_rate_pct"] = agg["win_rate_pct"].round(2)
    agg["avg_pnl"] = agg["avg_pnl"].round(2)
    agg["median_pnl"] = agg["median_pnl"].round(2)
    agg["avg_trade_size_usd"] = agg["avg_trade_size_usd"].round(2)

    # Preserve the logical sentiment order where applicable.
    if group_col == CLASS_COL:
        ordered = [s for s in SENTIMENT_ORDER if s in agg.index]
        agg = agg.reindex(ordered)

    return agg


def compare_sentiment_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Simplified Fear vs Greed comparison (collapses Extreme labels)."""
    df = df.copy()
    df["group"] = df[CLASS_COL].astype(str).apply(
        lambda x: "Fear" if "Fear" in x else ("Greed" if "Greed" in x else "Neutral")
    )
    return compute_summary_stats(df, group_col="group")


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation between sentiment value and key trade metrics."""
    cols = [
        "value",
        TRADE_COLS["closed_pnl"],
        TRADE_COLS["size_usd"],
        TRADE_COLS["fee"],
    ]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr(method="pearson").round(3)
    # Friendlier labels for the heatmap
    rename = {
        "value": "Fear/Greed",
        TRADE_COLS["closed_pnl"]: "Closed PnL",
        TRADE_COLS["size_usd"]: "Size (USD)",
        TRADE_COLS["fee"]: "Fee",
    }
    return corr.rename(index=rename, columns=rename)


def daily_pnl_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate total Closed PnL and mean Fear/Greed value per day.
    Used for the time-series overlay chart.
    """
    pnl = TRADE_COLS["closed_pnl"]
    return (
        df.groupby("date", as_index=False)
        .agg(total_pnl=(pnl, "sum"), fg_value=("value", "mean"))
        .sort_values("date")
    )


def get_key_findings(df: pd.DataFrame) -> dict[str, Any]:
    """
    Extract top-level insights from the merged dataset.

    Returns a dict with keys:
      summary          : full KPI DataFrame (by sentiment category)
      grp              : collapsed Fear / Greed / Neutral DataFrame
      best_wr_cat      : sentiment with highest win rate
      worst_wr_cat     : sentiment with lowest win rate
      best_pnl_cat     : sentiment with highest avg PnL
      worst_pnl_cat    : sentiment with lowest avg PnL
      buy_skew_cat     : sentiment with highest buy ratio
      sell_skew_cat    : sentiment with highest sell ratio
      counterintuitive : list of plain-text strings describing surprising results
      fear_row         : Series for collapsed "Fear" group (or None)
      greed_row        : Series for collapsed "Greed" group (or None)
    """
    summary = compute_summary_stats(df)
    grp = compare_sentiment_groups(df)

    best_wr_cat = summary["win_rate_pct"].idxmax()
    worst_wr_cat = summary["win_rate_pct"].idxmin()
    best_pnl_cat = summary["avg_pnl"].idxmax()
    worst_pnl_cat = summary["avg_pnl"].idxmin()
    buy_skew_cat = summary["buy_ratio"].idxmax()
    sell_skew_cat = summary["sell_ratio"].idxmax()

    fear_row = grp.loc["Fear"] if "Fear" in grp.index else None
    greed_row = grp.loc["Greed"] if "Greed" in grp.index else None

    counterintuitive: list[str] = []

    # Insight: Extreme Greed has highest win rate but may not have best avg PnL
    if best_wr_cat != best_pnl_cat:
        counterintuitive.append(
            f"Highest win-rate category ({best_wr_cat}: "
            f"{summary.loc[best_wr_cat, 'win_rate_pct']:.1f}%) "
            f"≠ highest avg-PnL category ({best_pnl_cat}: "
            f"${summary.loc[best_pnl_cat, 'avg_pnl']:,.2f}/trade) — "
            "large losses in winning regime or tail gains elsewhere."
        )

    # Insight: Fear regime may outperform Greed on avg PnL
    if fear_row is not None and greed_row is not None:
        if fear_row["avg_pnl"] > greed_row["avg_pnl"]:
            counterintuitive.append(
                f"Counterintuitively, Fear regime avg PnL "
                f"(${fear_row['avg_pnl']:,.2f}) exceeds "
                f"Greed regime avg PnL (${greed_row['avg_pnl']:,.2f}), "
                "suggesting traders buy dips more profitably than they chase rallies."
            )

    # Insight: worst win-rate may still have positive avg PnL (tail-risk trading)
    worst_wr_pnl = summary.loc[worst_wr_cat, "avg_pnl"]
    if worst_wr_pnl > 0:
        counterintuitive.append(
            f"{worst_wr_cat} has the lowest win rate "
            f"({summary.loc[worst_wr_cat, 'win_rate_pct']:.1f}%) "
            f"yet still shows positive avg PnL (${worst_wr_pnl:,.2f}), "
            "implying a few large winners offset many small losses."
        )

    # Insight: check if sell-heavy regime outperforms buy-heavy
    buy_wr = summary.loc[buy_skew_cat, "win_rate_pct"]
    sell_wr = summary.loc[sell_skew_cat, "win_rate_pct"]
    if sell_wr > buy_wr:
        counterintuitive.append(
            f"The most sell-heavy category ({sell_skew_cat}, "
            f"sell ratio {summary.loc[sell_skew_cat, 'sell_ratio']:.0%}) "
            f"has a higher win rate ({sell_wr:.1f}%) than "
            f"the most buy-heavy ({buy_skew_cat}, {buy_wr:.1f}%), "
            "suggesting short-side or profit-taking trades outperform directional longs."
        )

    return {
        "summary": summary,
        "grp": grp,
        "best_wr_cat": best_wr_cat,
        "worst_wr_cat": worst_wr_cat,
        "best_pnl_cat": best_pnl_cat,
        "worst_pnl_cat": worst_pnl_cat,
        "buy_skew_cat": buy_skew_cat,
        "sell_skew_cat": sell_skew_cat,
        "counterintuitive": counterintuitive,
        "fear_row": fear_row,
        "greed_row": greed_row,
    }
