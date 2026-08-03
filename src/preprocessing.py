"""Clean and merge sentiment and trade datasets."""
import numpy as np
import pandas as pd

from src.utils import CLASS_COL, DATE_COL, SENTIMENT_ORDER, TRADE_COLS, get_logger

logger = get_logger(__name__)


def clean_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize sentiment index.

    - Normalizes column names.
    - Parses the 'date' string column (format: YYYY-MM-DD already present).
    - Falls back to epoch 'timestamp' if 'date' is absent.
    - Strips & title-cases classification labels.
    """
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # The real CSV has a 'date' string column — prefer it over the epoch timestamp.
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    elif "timestamp" in df.columns:
        df["date"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")

    df["classification"] = df["classification"].astype(str).str.strip().str.title()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    df = df.dropna(subset=["date", "classification"])
    df = df.drop_duplicates(subset=["date"])

    # Normalize date to midnight (no time component) for clean merge keys.
    df["date"] = df["date"].dt.normalize()
    return df[["date", "value", "classification"]]


def clean_trades(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize trade execution data.

    - Parses 'Timestamp IST' to derive a normalized date key.
    - Coerces numeric columns.
    - Derives 'is_win' flag (Closed PnL > 0).
    - Sets Leverage to NaN when absent (not in source data).
    """
    df = df.copy()

    ts_col = TRADE_COLS["timestamp"]       # 'Timestamp IST'
    pnl_col = TRADE_COLS["closed_pnl"]     # 'Closed PnL'
    size_col = TRADE_COLS["size_usd"]      # 'Size USD'
    lev_col = TRADE_COLS["leverage"]       # 'Leverage'

    df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", dayfirst=True)
    df["date"] = df[ts_col].dt.normalize()

    numeric_cols = [
        TRADE_COLS["price"],
        TRADE_COLS["size_tokens"],
        size_col,
        pnl_col,
        TRADE_COLS["fee"],
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Leverage absent in source — fill with NaN so downstream handles gracefully.
    if lev_col not in df.columns:
        df[lev_col] = np.nan

    # Derived feature: binary win indicator.
    df["is_win"] = (df[pnl_col] > 0).astype(int)

    df = df.dropna(subset=["date", pnl_col])
    df = df.drop_duplicates()
    return df


def merge_datasets(
    sentiment_df: pd.DataFrame, trades_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Inner-join trades with daily sentiment on the normalized date key.

    Both DataFrames must have a 'date' column with dtype datetime64[ns].
    The resulting DataFrame is sorted chronologically.
    """
    merged = trades_df.merge(sentiment_df, on=DATE_COL, how="inner")
    # Enforce a logical ordering for all groupby / chart operations.
    merged[CLASS_COL] = pd.Categorical(
        merged[CLASS_COL], categories=SENTIMENT_ORDER, ordered=True
    )
    merged = merged.sort_values(DATE_COL).reset_index(drop=True)
    logger.info("Merged dataset: %s rows across %s dates",
                len(merged), merged[DATE_COL].nunique())
    return merged
