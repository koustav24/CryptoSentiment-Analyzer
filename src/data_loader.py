"""Load raw datasets from disk or uploaded Streamlit files."""
import pandas as pd
import streamlit as st

from src.utils import DEFAULT_SENTIMENT_PATH, DEFAULT_TRADES_PATH, get_logger

logger = get_logger(__name__)


@st.cache_data(show_spinner=False)
def load_sentiment_data(path: str = DEFAULT_SENTIMENT_PATH) -> pd.DataFrame:
    """Load the Fear/Greed sentiment index CSV."""
    try:
        df = pd.read_csv(path)
        logger.info("Loaded sentiment data: %s rows", len(df))
        return df
    except FileNotFoundError:
        logger.error("Sentiment file not found: %s", path)
        raise


@st.cache_data(show_spinner=False)
def load_trades_data(path: str = DEFAULT_TRADES_PATH) -> pd.DataFrame:
    """Load the historical trader execution CSV."""
    try:
        df = pd.read_csv(path)
        logger.info("Loaded trades data: %s rows", len(df))
        return df
    except FileNotFoundError:
        logger.error("Trades file not found: %s", path)
        raise


def load_uploaded(file) -> pd.DataFrame:
    """Load a DataFrame from a Streamlit UploadedFile object."""
    return pd.read_csv(file)
