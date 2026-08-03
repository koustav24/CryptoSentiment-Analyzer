"""
Streamlit dashboard — Bitcoin Market Sentiment vs Trader Performance.

Tabs:
  Overview          — dataset preview + key metrics
  EDA               — descriptive stats + correlation heatmap
  Sentiment Compare — per-category KPIs + all charts
  Insights          — automated narrative summary & recommendations
"""
import streamlit as st

from src.analysis import (
    compare_sentiment_groups,
    compute_summary_stats,
    correlation_matrix,
    daily_pnl_series,
    eda_summary,
    get_key_findings,
)
from src.data_loader import load_sentiment_data, load_trades_data, load_uploaded
from src.preprocessing import clean_sentiment, clean_trades, merge_datasets
from src.utils import SENTIMENT_ORDER, TRADE_COLS
from src.visualization import (
    plot_avg_pnl_by_sentiment,
    plot_buy_sell_ratio,
    plot_correlation,
    plot_pnl_by_sentiment,
    plot_sentiment_distribution,
    plot_timeseries_overlay,
    plot_trade_size_distribution,
    plot_winrate_by_sentiment,
)

st.set_page_config(
    page_title="BTC Sentiment vs Trader Performance",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Dark sidebar */
    [data-testid="stSidebar"] { background: #12141c; }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #1c1e2b;
        border-radius: 10px;
        padding: 12px 16px;
        border: 1px solid #2e2e45;
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 18px;
        font-weight: 600;
    }

    /* Dataframe header */
    .dataframe thead th { background-color: #1c1e2b !important; color: #a0c4ff !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Data pipeline (cached) ──────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def build_dataset(sentiment_file, trades_file):
    """Load, clean, and merge both datasets."""
    sentiment_raw = load_uploaded(sentiment_file) if sentiment_file else load_sentiment_data()
    trades_raw = load_uploaded(trades_file) if trades_file else load_trades_data()
    sentiment_df = clean_sentiment(sentiment_raw)
    trades_df = clean_trades(trades_raw)
    return merge_datasets(sentiment_df, trades_df)


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 BTC Sentiment Analysis")
    st.divider()

    st.markdown("**Data Input**")
    sentiment_file = st.file_uploader("Fear/Greed CSV", type="csv",
                                      help="Override the default data/fear_greed_index.csv")
    trades_file = st.file_uploader("Trades CSV", type="csv",
                                   help="Override the default data/historical_data.csv")
    st.caption("Leave blank to use default files in /data.")
    st.divider()

    # Filters revealed after data loads
    st.markdown("**Filters**")


# ── Load data ───────────────────────────────────────────────────────────────
with st.spinner("Loading and processing data…"):
    try:
        merged = build_dataset(sentiment_file, trades_file)
    except FileNotFoundError:
        st.error("❌ Default data files not found. Upload both CSVs in the sidebar.")
        st.stop()

if merged.empty:
    st.warning("⚠️ No overlapping dates between datasets after merge.")
    st.stop()

# Sidebar filters (after data is available)
with st.sidebar:
    all_sentiments = [s for s in SENTIMENT_ORDER if s in merged["classification"].unique()]
    selected = st.multiselect("Sentiment Category", all_sentiments,
                              default=all_sentiments)

    all_coins = sorted(merged[TRADE_COLS["coin"]].dropna().unique())
    selected_coins = st.multiselect("Coin", all_coins, default=all_coins)

    min_date = merged["date"].min().date()
    max_date = merged["date"].max().date()
    date_range = st.date_input("Date Range", value=(min_date, max_date),
                               min_value=min_date, max_value=max_date)

filtered = merged[
    merged["classification"].isin(selected) &
    merged[TRADE_COLS["coin"]].isin(selected_coins)
]
if len(date_range) == 2:
    filtered = filtered[
        (filtered["date"].dt.date >= date_range[0]) &
        (filtered["date"].dt.date <= date_range[1])
    ]

if filtered.empty:
    st.warning("No data matches the current filters.")
    st.stop()

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown(
    "# 📊 Bitcoin Market Sentiment vs Trader Performance",
)
st.caption(
    f"Analysing **{len(filtered):,}** trades "
    f"({filtered['date'].min().date()} → {filtered['date'].max().date()}) "
    f"across **{filtered['classification'].nunique()}** sentiment categories."
)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_overview, tab_eda, tab_compare, tab_insights = st.tabs(
    ["🏠 Overview", "🔍 EDA", "📈 Sentiment Comparison", "💡 Insights"]
)


# ═══════════════════════════════════════════════════════════════════════════
# Tab 1 — Overview
# ═══════════════════════════════════════════════════════════════════════════
with tab_overview:
    pnl_col = TRADE_COLS["closed_pnl"]
    size_col = TRADE_COLS["size_usd"]

    total_pnl = filtered[pnl_col].sum()
    win_rate = (filtered[pnl_col] > 0).mean() * 100
    avg_pnl = filtered[pnl_col].mean()
    total_trades = len(filtered)
    unique_coins = filtered[TRADE_COLS["coin"]].nunique()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Trades", f"{total_trades:,}")
    m2.metric("Total PnL", f"${total_pnl:,.2f}",
              delta=f"{'▲' if total_pnl >= 0 else '▼'} all-time")
    m3.metric("Win Rate", f"{win_rate:.1f}%")
    m4.metric("Avg PnL / Trade", f"${avg_pnl:,.2f}")
    m5.metric("Unique Coins", unique_coins)

    st.divider()

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("#### Fear/Greed Index vs Cumulative PnL")
        daily = daily_pnl_series(filtered)
        st.pyplot(plot_timeseries_overlay(daily), use_container_width=True)

    with col_right:
        st.markdown("#### Sentiment Distribution")
        st.pyplot(plot_sentiment_distribution(filtered), use_container_width=True)

    st.divider()
    st.markdown("#### Dataset Preview (first 100 rows)")
    st.dataframe(
        filtered[[
            "date", "classification", "value",
            TRADE_COLS["coin"], TRADE_COLS["side"],
            pnl_col, size_col, TRADE_COLS["fee"],
        ]].head(100),
        use_container_width=True,
        hide_index=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Tab 2 — EDA
# ═══════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.markdown("#### Descriptive Statistics")
    st.dataframe(eda_summary(filtered), use_container_width=True)

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Correlation Matrix")
        st.pyplot(plot_correlation(correlation_matrix(filtered)),
                  use_container_width=True)
    with col2:
        st.markdown("#### Trade Size Distribution by Sentiment")
        st.pyplot(plot_trade_size_distribution(filtered), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# Tab 3 — Sentiment Comparison
# ═══════════════════════════════════════════════════════════════════════════
with tab_compare:
    summary = compute_summary_stats(filtered)

    st.markdown("#### KPI Summary by Sentiment Category")
    st.dataframe(
        summary.style
        .format({
            "win_rate_pct": "{:.1f}%",
            "avg_pnl": "${:,.2f}",
            "median_pnl": "${:,.2f}",
            "avg_trade_size_usd": "${:,.2f}",
            "buy_ratio": "{:.1%}",
            "sell_ratio": "{:.1%}",
        })
        .background_gradient(subset=["avg_pnl"], cmap="RdYlGn"),
        use_container_width=True,
    )

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### PnL Distribution")
        st.pyplot(plot_pnl_by_sentiment(filtered), use_container_width=True)

        st.markdown("#### Buy vs Sell Ratio")
        st.pyplot(plot_buy_sell_ratio(summary), use_container_width=True)

    with c2:
        st.markdown("#### Win Rate")
        st.pyplot(plot_winrate_by_sentiment(summary), use_container_width=True)

        st.markdown("#### Average PnL")
        st.pyplot(plot_avg_pnl_by_sentiment(summary), use_container_width=True)

    st.divider()
    st.markdown("#### Collapsed: Fear vs Greed vs Neutral")
    st.dataframe(
        compare_sentiment_groups(filtered).style.format({
            "win_rate_pct": "{:.1f}%",
            "avg_pnl": "${:,.2f}",
            "median_pnl": "${:,.2f}",
            "avg_trade_size_usd": "${:,.2f}",
            "buy_ratio": "{:.1%}",
            "sell_ratio": "{:.1%}",
        }).background_gradient(subset=["avg_pnl"], cmap="RdYlGn"),
        use_container_width=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Tab 4 — Insights
# ═══════════════════════════════════════════════════════════════════════════
with tab_insights:
    findings = get_key_findings(filtered)
    summary  = findings["summary"]
    grp      = findings["grp"]

    best_pnl_cat  = findings["best_pnl_cat"]
    worst_pnl_cat = findings["worst_pnl_cat"]
    best_wr_cat   = findings["best_wr_cat"]
    worst_wr_cat  = findings["worst_wr_cat"]
    buy_skew_cat  = findings["buy_skew_cat"]
    sell_skew_cat = findings["sell_skew_cat"]
    fear_row      = findings["fear_row"]
    greed_row     = findings["greed_row"]
    counterintuitive = findings["counterintuitive"]

    st.markdown("### 🔑 Key Findings")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### Performance Highlights")
        st.markdown(
            f"- 🏆 **Best avg PnL** → **{best_pnl_cat}** "
            f"(`${summary.loc[best_pnl_cat, 'avg_pnl']:,.2f}` per trade)"
        )
        st.markdown(
            f"- ⚠️ **Worst avg PnL** → **{worst_pnl_cat}** "
            f"(`${summary.loc[worst_pnl_cat, 'avg_pnl']:,.2f}` per trade)"
        )
        st.markdown(
            f"- ✅ **Highest win rate** → **{best_wr_cat}** "
            f"(`{summary.loc[best_wr_cat, 'win_rate_pct']:.1f}%`)"
        )
        st.markdown(
            f"- 📉 **Lowest win rate** → **{worst_wr_cat}** "
            f"(`{summary.loc[worst_wr_cat, 'win_rate_pct']:.1f}%`)"
        )
        st.markdown(
            f"- 📈 **Buy-skewed trades** during **{buy_skew_cat}** "
            f"(buy ratio `{summary.loc[buy_skew_cat, 'buy_ratio']:.0%}`)"
        )
        st.markdown(
            f"- 📉 **Sell-skewed trades** during **{sell_skew_cat}** "
            f"(sell ratio `{summary.loc[sell_skew_cat, 'sell_ratio']:.0%}`)"
        )

    with col_b:
        st.markdown("#### Fear vs Greed Breakdown")
        if fear_row is not None:
            st.markdown(
                f"- 😨 **Fear regime**: avg PnL `${fear_row['avg_pnl']:,.2f}`, "
                f"win rate `{fear_row['win_rate_pct']:.1f}%`"
            )
        if greed_row is not None:
            st.markdown(
                f"- 🤑 **Greed regime**: avg PnL `${greed_row['avg_pnl']:,.2f}`, "
                f"win rate `{greed_row['win_rate_pct']:.1f}%`"
            )
        if fear_row is not None and greed_row is not None:
            diff = greed_row["avg_pnl"] - fear_row["avg_pnl"]
            direction = "outperforms Fear" if diff > 0 else "underperforms Fear"
            st.markdown(
                f"- 📊 Greed **{direction}** by `${abs(diff):,.2f}` avg PnL per trade."
            )

        if counterintuitive:
            st.markdown("#### 🤔 Counterintuitive Results")
            for insight in counterintuitive:
                st.markdown(f"- {insight}")

    st.divider()
    st.markdown("### 📋 Recommendations")
    st.markdown("""
- **Scale into positions during Fear** — historically the highest-conviction entry zone based on avg PnL.
- **Tighten exits during Extreme Fear** — win rate is below 40%; avoid holding losers expecting mean-reversion.
- **Be cautious chasing Greed signals** — elevated trade activity in Greed regimes does not reliably translate to higher win rates.
- **Monitor buy/sell skew** as a crowding indicator — heavy buy-side concentration during sentiment extremes can foreshadow reversals.
- **Use trade size as a risk proxy** — since leverage data is unavailable, avg trade size (USD) per regime is the best available position-sizing signal.
""")

    st.divider()
    st.markdown("#### Full KPI Reference Table")
    st.dataframe(
        summary.style.format({
            "win_rate_pct": "{:.1f}%",
            "avg_pnl": "${:,.2f}",
            "median_pnl": "${:,.2f}",
            "avg_trade_size_usd": "${:,.2f}",
            "buy_ratio": "{:.1%}",
            "sell_ratio": "{:.1%}",
        }).background_gradient(subset=["avg_pnl"], cmap="RdYlGn"),
        use_container_width=True,
    )


if __name__ == "__main__":
    pass
