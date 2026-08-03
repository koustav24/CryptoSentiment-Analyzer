"""
Plotting factories for the Bitcoin Sentiment vs Trader Performance dashboard.

All functions return a Matplotlib Figure object (no Streamlit calls inside).
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import CLASS_COL, SENTIMENT_ORDER, SENTIMENT_PALETTE, TRADE_COLS

# Global style
sns.set_theme(style="darkgrid", palette="muted", font="DejaVu Sans")
plt.rcParams.update({"figure.facecolor": "#0f1117", "axes.facecolor": "#1c1e26",
                     "axes.labelcolor": "#e0e0e0", "xtick.color": "#e0e0e0",
                     "ytick.color": "#e0e0e0", "text.color": "#e0e0e0",
                     "axes.titlecolor": "#ffffff", "grid.color": "#2e2e3a",
                     "axes.edgecolor": "#2e2e3a"})

_ORDER = SENTIMENT_ORDER
_PAL = [SENTIMENT_PALETTE.get(s, "#888") for s in _ORDER]


def _filtered_order(df: pd.DataFrame) -> list:
    """Return SENTIMENT_ORDER filtered to categories present in df."""
    present = df[CLASS_COL].unique()
    return [s for s in _ORDER if s in present]


# ---------------------------------------------------------------------------
# 1. PnL distribution by sentiment — violin + box overlay
# ---------------------------------------------------------------------------
def plot_pnl_by_sentiment(df: pd.DataFrame) -> plt.Figure:
    """Violin/box hybrid of Closed PnL across sentiment categories."""
    order = _filtered_order(df)
    palette = {k: SENTIMENT_PALETTE.get(k, "#888") for k in order}

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(data=df, x=CLASS_COL, y=TRADE_COLS["closed_pnl"],
                   order=order, palette=palette, inner=None,
                   linewidth=0.8, alpha=0.55, ax=ax)
    sns.boxplot(data=df, x=CLASS_COL, y=TRADE_COLS["closed_pnl"],
                order=order, palette=palette,
                width=0.25, fliersize=2, linewidth=1.2,
                boxprops=dict(alpha=0.85), ax=ax)

    ax.axhline(0, color="#ffffff", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_title("Closed PnL Distribution by Market Sentiment", fontsize=13, pad=10)
    ax.set_xlabel("Sentiment Category")
    ax.set_ylabel("Closed PnL (USD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Win rate bar chart
# ---------------------------------------------------------------------------
def plot_winrate_by_sentiment(summary_df: pd.DataFrame) -> plt.Figure:
    """Horizontal bar chart of win rate per sentiment group."""
    order = [s for s in _ORDER if s in summary_df.index]
    vals = summary_df.loc[order, "win_rate_pct"]
    colors = [SENTIMENT_PALETTE.get(s, "#888") for s in order]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(order, vals, color=colors, edgecolor="#0f1117", height=0.55)

    # Add value labels inside bars
    for bar, val in zip(bars, vals):
        ax.text(max(val - 3, 1), bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", ha="right", fontsize=9,
                color="white", fontweight="bold")

    ax.axvline(50, color="#ffffff", linewidth=0.8, linestyle="--", alpha=0.4,
               label="50% break-even")
    ax.set_xlim(0, 100)
    ax.set_title("Win Rate by Sentiment Category", fontsize=13, pad=10)
    ax.set_xlabel("Win Rate (%)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Average PnL bar chart
# ---------------------------------------------------------------------------
def plot_avg_pnl_by_sentiment(summary_df: pd.DataFrame) -> plt.Figure:
    """Bar chart of average Closed PnL per sentiment category."""
    order = [s for s in _ORDER if s in summary_df.index]
    vals = summary_df.loc[order, "avg_pnl"]
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in vals]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(order, vals, color=colors, edgecolor="#0f1117", width=0.55)

    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val,
                f"${val:,.1f}", ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=8.5, color="white")

    ax.axhline(0, color="#ffffff", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_title("Average Closed PnL by Sentiment", fontsize=13, pad=10)
    ax.set_ylabel("Avg PnL (USD)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Buy vs Sell stacked bar
# ---------------------------------------------------------------------------
def plot_buy_sell_ratio(summary_df: pd.DataFrame) -> plt.Figure:
    """Stacked bar chart of buy vs sell ratio per sentiment group."""
    order = [s for s in _ORDER if s in summary_df.index]
    sub = summary_df.loc[order, ["buy_ratio", "sell_ratio"]]

    fig, ax = plt.subplots(figsize=(8, 4))
    sub.plot(kind="bar", stacked=True, ax=ax,
             color=["#2a9d8f", "#e76f51"], edgecolor="#0f1117",
             width=0.55)

    ax.set_title("Buy vs Sell Ratio by Sentiment", fontsize=13, pad=10)
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Sentiment Category")
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.legend(["Buy", "Sell"], fontsize=9)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Correlation heatmap
# ---------------------------------------------------------------------------
def plot_correlation(corr_df: pd.DataFrame) -> plt.Figure:
    """Annotated heatmap of Pearson correlations."""
    fig, ax = plt.subplots(figsize=(6, 5))
    mask = np.zeros_like(corr_df, dtype=bool)
    np.fill_diagonal(mask, True)          # hide self-correlations
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, mask=mask,
                linewidths=0.5, linecolor="#0f1117",
                annot_kws={"size": 10}, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontsize=13, pad=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Time-series overlay: Fear/Greed index vs daily PnL
# ---------------------------------------------------------------------------
def plot_timeseries_overlay(daily_df: pd.DataFrame) -> plt.Figure:
    """
    Dual-axis line chart: Fear/Greed score (left) vs cumulative daily PnL (right).
    """
    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Fear/Greed line
    color_fg = "#f4a261"
    ax1.plot(daily_df["date"], daily_df["fg_value"],
             color=color_fg, linewidth=1.5, label="Fear/Greed Index")
    ax1.fill_between(daily_df["date"], daily_df["fg_value"],
                     alpha=0.15, color=color_fg)
    ax1.set_ylabel("Fear/Greed Score (0–100)", color=color_fg)
    ax1.tick_params(axis="y", labelcolor=color_fg)
    ax1.set_ylim(0, 100)

    # PnL line on secondary axis
    ax2 = ax1.twinx()
    color_pnl = "#4cc9f0"
    ax2.plot(daily_df["date"], daily_df["total_pnl"].cumsum(),
             color=color_pnl, linewidth=1.5, linestyle="--", label="Cumul. PnL")
    ax2.set_ylabel("Cumulative PnL (USD)", color=color_pnl)
    ax2.tick_params(axis="y", labelcolor=color_pnl)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    ax1.set_title("Fear/Greed Index vs Cumulative Trader PnL Over Time",
                  fontsize=13, pad=10)
    ax1.set_xlabel("Date")
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. Sentiment distribution pie
# ---------------------------------------------------------------------------
def plot_sentiment_distribution(df: pd.DataFrame) -> plt.Figure:
    """Pie chart of trade-day distribution across sentiment categories."""
    order = _filtered_order(df)
    counts = df.groupby(CLASS_COL, observed=True).size().reindex(order).fillna(0)
    colors = [SENTIMENT_PALETTE.get(s, "#888") for s in order]

    fig, ax = plt.subplots(figsize=(6, 6))
    wedges, texts, autotexts = ax.pie(
        counts, labels=order, colors=colors,
        autopct="%1.1f%%", startangle=140,
        wedgeprops=dict(edgecolor="#0f1117", linewidth=1.5),
        pctdistance=0.78,
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_color("white")
    ax.set_title("Trade Distribution by Market Sentiment", fontsize=13, pad=10)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8. Trade-size distribution by sentiment
# ---------------------------------------------------------------------------
def plot_trade_size_distribution(df: pd.DataFrame) -> plt.Figure:
    """KDE plot of trade size (USD) per sentiment category."""
    order = _filtered_order(df)
    palette = {k: SENTIMENT_PALETTE.get(k, "#888") for k in order}

    fig, ax = plt.subplots(figsize=(9, 5))
    for cat in order:
        sub = df.loc[df[CLASS_COL] == cat, TRADE_COLS["size_usd"]].dropna()
        if len(sub) < 5:
            continue
        sns.kdeplot(sub, ax=ax, label=cat, color=palette[cat],
                    linewidth=1.8, fill=True, alpha=0.18)

    ax.set_title("Trade Size (USD) Distribution by Sentiment", fontsize=13, pad=10)
    ax.set_xlabel("Trade Size (USD)")
    ax.set_ylabel("Density")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig
