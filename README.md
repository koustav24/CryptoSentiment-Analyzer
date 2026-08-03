# Bitcoin Market Sentiment vs Trader Performance

Streamlit app analyzing the relationship between the Fear/Greed Index and
historical trader execution performance.

## Setup

```bash
pip install -r requirements.txt
```

Place source files in `data/`:
- `fear_greed_index.csv` — columns: `date`, `value`, `classification`
- `historical_data.csv` — Hyperliquid-style trade execution export

Or upload both files directly via the app sidebar.

## Run

```bash
streamlit run app.py
```

## Project Structure

```
app.py                  Streamlit UI
src/
  data_loader.py         CSV loading + caching
  preprocessing.py       Cleaning, date parsing, merge logic
  analysis.py            Metrics: win rate, PnL, buy/sell ratio, key findings
  visualization.py        Matplotlib/Seaborn charts
  utils.py               Constants, logging
data/                    Place raw CSVs here
analysis.ipynb           Standalone EDA notebook (no Streamlit required)
ds_report.md             Data science report: findings & recommendations
.gitignore               Standard Python ignore rules
```

## Metrics Computed (grouped by sentiment)

- Total trades
- Win rate (%)
- Average / median Closed PnL
- Average trade size (USD) — position-sizing proxy
- Buy vs sell ratio

## Notes

- Datasets are merged on `date` (inner join) — only overlapping dates are analysed.
- `Leverage` is absent from the Hyperliquid trade export; `avg_trade_size_usd` is
  used as a position-sizing proxy throughout.
- See `ds_report.md` for full methodology and findings.
- `analysis.ipynb` reproduces the pipeline end-to-end without running Streamlit.
