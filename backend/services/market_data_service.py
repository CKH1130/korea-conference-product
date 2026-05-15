from datetime import datetime, timezone
from typing import Any

import pandas as pd
import yfinance as yf

from backend import database


def utc_now_text() -> str:
    """Return current UTC time as a SQLite-friendly string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def safe_float(value: Any) -> float | None:
    """Convert pandas/numpy values to float while preserving missing values."""
    if value is None or pd.isna(value):
        return None
    return float(value)


def first_safe_float(row: Any, fields: list[str]) -> float | None:
    """Return the first usable numeric field from a Yahoo Finance history row."""
    if row is None:
        return None
    for field in fields:
        if field in row:
            value = safe_float(row.get(field))
            if value is not None:
                return value
    return None


def infer_currency(ticker: str, fallback: str | None = None) -> str | None:
    """Infer currency when Yahoo metadata does not provide it."""
    if fallback:
        return fallback
    if ticker.endswith(".TW") or ticker.endswith(".TWO"):
        return "TWD"
    if ticker.endswith(".T"):
        return "JPY"
    if ticker.endswith(".KS"):
        return "KRW"
    return "USD"


def fetch_latest_price(ticker: str) -> dict[str, Any]:
    """Fetch the latest available price from a five-year Yahoo Finance window."""
    updated_at = utc_now_text()
    try:
        yahoo_ticker = yf.Ticker(ticker)
        history = yahoo_ticker.history(period="5y", interval="1d", auto_adjust=False)
        history = history.dropna(how="all")
        if history.empty:
            return {
                "ticker": ticker,
                "error": "No price history returned from Yahoo Finance.",
                "updated_at": updated_at,
            }

        last_row = history.iloc[-1]
        previous_row = history.iloc[-2] if len(history) >= 2 else None
        price_date = history.index[-1].date().isoformat()
        previous_close = first_safe_float(previous_row, ["Close", "Adj Close"])
        if previous_close is None:
            previous_close = first_safe_float(last_row, ["Close", "Adj Close"])

        # Some Yahoo regional tickers occasionally return the current OHLC row
        # with Close missing while previous close/open/high/low are available.
        # Keep the UI usable by falling back to adjusted close, then prior close.
        latest_close = first_safe_float(last_row, ["Close", "Adj Close"])
        if latest_close is None:
            latest_close = previous_close

        currency = None
        try:
            fast_info = yahoo_ticker.fast_info
            currency = fast_info.get("currency") if hasattr(fast_info, "get") else None
        except Exception:
            currency = None

        return {
            "ticker": ticker,
            "price_date": price_date,
            "latest_price": latest_close,
            "previous_close": previous_close,
            "open_price": safe_float(last_row.get("Open")),
            "high_price": safe_float(last_row.get("High")),
            "low_price": safe_float(last_row.get("Low")),
            "volume": safe_float(last_row.get("Volume")),
            "currency": infer_currency(ticker, currency),
            "updated_at": updated_at,
        }
    except Exception as exc:
        return {
            "ticker": ticker,
            "error": str(exc),
            "updated_at": updated_at,
        }


def update_all_latest_prices() -> dict[str, Any]:
    """Fetch and persist latest prices for every seeded stock."""
    database.init_db()
    stocks = database.get_all_stocks()
    updated_tickers: list[str] = []
    failed_tickers: list[str] = []
    updated_at = utc_now_text()

    for stock in stocks:
        ticker = stock["ticker"]
        price_data = fetch_latest_price(ticker)
        if price_data.get("error"):
            failed_tickers.append(ticker)
            continue

        database.upsert_stock_price(price_data)
        updated_tickers.append(ticker)
        updated_at = price_data["updated_at"]

    return {
        "updated_count": len(updated_tickers),
        "failed_count": len(failed_tickers),
        "updated_tickers": updated_tickers,
        "failed_tickers": failed_tickers,
        "updated_at": updated_at,
    }


def get_prices_with_stocks() -> list[dict[str, Any]]:
    """Return stock master data joined with each ticker's latest price."""
    database.init_db()
    stocks = database.get_all_stocks()
    latest_prices = database.get_latest_prices()
    rows: list[dict[str, Any]] = []

    for stock in stocks:
        price = latest_prices.get(stock["ticker"], {})
        latest_price = price.get("latest_price")
        if latest_price is None:
            latest_price = price.get("previous_close")
        rows.append(
            {
                **stock,
                "latest_price": latest_price,
                "price_date": price.get("price_date"),
                "currency": price.get("currency"),
                "updated_at": price.get("updated_at"),
            }
        )
    return rows
