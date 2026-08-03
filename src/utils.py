"""Shared constants, helpers, and color palette."""
import logging

# --- Column name mappings ---
SENTIMENT_COLS = {
    "date": "date",
    "value": "value",
    "classification": "classification",
}

TRADE_COLS = {
    "account": "Account",
    "coin": "Coin",
    "price": "Execution Price",
    "size_tokens": "Size Tokens",
    "size_usd": "Size USD",
    "side": "Side",
    "timestamp": "Timestamp IST",
    "closed_pnl": "Closed PnL",
    "leverage": "Leverage",   # derived; may not exist in source
    "fee": "Fee",
}

DATE_COL = "date"
CLASS_COL = "classification"

DEFAULT_SENTIMENT_PATH = "data/fear_greed_index.csv"
DEFAULT_TRADES_PATH = "data/historical_data.csv"

SENTIMENT_ORDER = [
    "Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed",
]

# Consistent palette mapped to sentiment categories
SENTIMENT_PALETTE = {
    "Extreme Fear": "#d62728",
    "Fear":         "#ff7f0e",
    "Neutral":      "#7f7f7f",
    "Greed":        "#2ca02c",
    "Extreme Greed": "#1f77b4",
}


def get_logger(name: str) -> logging.Logger:
    """Return a configured module-level logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def fmt_pct(value: float) -> str:
    """Format a float as a percentage string."""
    return f"{value:.1f}%"


def fmt_usd(value: float) -> str:
    """Format a float as a USD string."""
    return f"${value:,.2f}"
