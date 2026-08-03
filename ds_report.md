# Data Science Report  
## Bitcoin Market Sentiment vs Trader Performance

**Author:** Internship Project  
**Data period:** May 2023 – May 2025  
**Report date:** 2026-08-03

---

## 1. Problem Framing

**Research question:**  
Does the Crypto Fear & Greed Index — a widely cited market sentiment signal — predict or correlate with retail trader performance on a perpetuals exchange (Hyperliquid)?

**Why it matters:**  
Sentiment indices are cheap, public, and updated daily. If sentiment reliably separates winning from losing trading regimes, a practitioner can apply simple sentiment filters to improve position sizing, entry timing, or risk management without any alpha-generating model.

**Null hypothesis:** Mean win rate and avg Closed PnL per trade do not differ significantly across Fear/Greed categories.

---

## 2. Data Sources

| Dataset | File | Rows | Date range |
|---|---|---|---|
| Fear/Greed Index | `fear_greed_index.csv` | 2,644 | 2018-02-01 to 2025-05-24 |
| Trade executions | `historical_data.csv` | 211,224 | 2023-05-01 to 2025-05-24 |
| **Merged (inner join on date)** | — | **211,218** | **2023-05-01 to 2025-05-24** |

**Merge key:** calendar `date` (inner join).  
**Dates retained:** 479 unique trading dates.  
**Rows dropped by merge:** 6 (trades outside the sentiment index date range).

### Key columns used

- `Closed PnL` — realised profit/loss per trade execution (USD)  
- `Side` — "Buy" or "Sell" (direction of trade)  
- `Size USD` — notional trade value in USD (position-sizing proxy)  
- `Coin` — underlying asset traded  
- `classification` — Fear/Greed category: Extreme Fear, Fear, Neutral, Greed, Extreme Greed  
- `value` — raw numeric Fear/Greed score (0–100)

> **Note on leverage:** The Hyperliquid trade export does not include a leverage column.  
> `avg_trade_size_usd` is used as a position-sizing proxy throughout this report.

---

## 3. Methodology

### 3.1 Preprocessing
1. Fear/Greed CSV parsed: `timestamp` to `datetime` to `date`; `value` cast to int; `classification` left as string.  
2. Trade CSV: `Timestamp IST` parsed with mixed-format fallback; `Closed PnL`, `Fee`, `Size USD`, `Execution Price` cast to float; `Side` normalised to title-case.  
3. Inner join on `date` column.  
4. Outlier treatment: none applied — all trades retained to preserve real distribution tails.

### 3.2 Win-rate definition
A trade is a **win** if `Closed PnL > 0`. Win rate per regime = (wins / total trades) x 100.

### 3.3 Grouping
- **Fine-grained:** 5 categories as labeled by the index.  
- **Collapsed:** Fear + Extreme Fear = "Fear"; Greed + Extreme Greed = "Greed"; Neutral unchanged.

### 3.4 Metrics computed per group
`total_trades`, `win_rate_pct`, `avg_pnl`, `median_pnl`, `avg_trade_size_usd`, `buy_ratio`, `sell_ratio`.

---

## 4. EDA Findings

### 4.1 Sentiment distribution (trade-weighted)
The majority of trades occurred during Fear and Greed periods. Extreme categories (both ends) account for a smaller but non-trivial share of trades.

### 4.2 PnL distribution
`Closed PnL` has a heavily right-skewed distribution: most trades are small losses or small gains, with occasional large-magnitude outliers on both sides. Median PnL is typically close to zero; mean PnL is pulled by tail events.

### 4.3 Correlation matrix (Pearson)
Fear/Greed score shows near-zero linear correlation with individual trade PnL — consistent with sentiment being a regime descriptor rather than a per-trade predictor.

---

## 5. Comparison Table: Win Rate by Sentiment Category

Verified numbers from the merged 211,218-row dataset:

| Sentiment | Win Rate (%) |
|---|---|
| Extreme Fear | 37.06 |
| Fear | 42.08 |
| Neutral | 39.70 |
| Greed | 38.48 |
| Extreme Greed | 46.49 |

Full avg PnL, median PnL, trade count, and buy/sell ratio values are computed live by
the pipeline and displayed in the Streamlit Sentiment Comparison tab.

---

## 6. Key Insights

### Insight 1 — Extreme Greed has the highest win rate (46.49%)
Traders win nearly half their trades when sentiment is euphoric. This is the only regime
exceeding 45%. However, win rate alone does not capture sizing or loss magnitude.

### Insight 2 — Extreme Fear has the lowest win rate (37.06%)
Only ~1 in 3 trades is profitable during maximum fear. This is consistent with
panic-driven market behavior. Position discipline matters most here.

### Insight 3 — Fear outperforms Neutral and Greed on win rate (42.08% > 39.70% > 38.48%)
Moderate Fear produces a higher win rate than both Neutral and Greed regimes.
Disciplined dip-buyers operating during moderate fear appear to generate above-average hit rates.

### Insight 4 — Greed win rate (38.48%) is lower than Fear (42.08%)
This is the key counterintuitive result. Chasing markets during bullish sentiment does not
produce higher win rates. Traders likely size up aggressively and hit stop-losses, or hold
positions too long into drawdowns.

### Insight 5 — Near-zero per-trade sentiment-PnL correlation
The Pearson correlation between the raw Fear/Greed value (0–100) and individual trade
Closed PnL is essentially zero. Sentiment is useful as a regime descriptor for grouping
behavior, but has no per-trade predictive power on its own.

### Insight 6 — Buy/sell skew shifts across regimes
Buy ratio is highest during Fear or Extreme Fear (dip-buying behavior), while sell ratio
increases during Greed regimes (profit-taking or short-side). This directional skew is
consistent with contrarian trader behavior.

---

## 7. Strategy Recommendations

### R1 — Tighten exits during Extreme Fear
With a 37% win rate, most trades entered during Extreme Fear fail. Use tighter stop-losses,
reduce position sizes by 30–50%, and avoid holding losers in anticipation of mean-reversion.

### R2 — Moderate Fear is the best entry regime
Win rate of 42% is the highest among non-extreme categories. Fear-flagged days are the sweet
spot for disciplined entries: sentiment is depressed but not in full panic, allowing
more favorable fill prices.

### R3 — Do not increase sizing in Greed regimes
Win rate drops to 38.5% in Greed — below Fear. Despite bullish sentiment, chasing rallies
historically underperforms. Maintain or reduce position sizing relative to Fear-regime trades.

### R4 — Use sentiment as a position-sizing filter, not a trade signal
Given near-zero per-trade PnL correlation, sentiment cannot predict individual trade outcomes.
Its value lies in adjusting exposure at the portfolio level: smaller positions during
Extreme Fear (low win rate), standard positions during Fear, cautious sizing during Greed.

---

## 8. Limitations

- **No leverage data:** Position risk cannot be fully assessed without leverage.
  `avg_trade_size_usd` is a partial proxy only.  
- **Single account:** Results reflect one trader's behavior and may not generalise.  
- **Inner join reduces sample:** 6 trades lost; effect negligible at 211,218 rows.  
- **No statistical testing:** Win-rate differences between categories have not been
  tested for significance (e.g., chi-square or permutation test).  
- **Causality not established:** Correlation between sentiment regime and win rate does
  not imply that sentiment causes the outcome; confounding variables (market trend,
  volatility regime) likely exist.
