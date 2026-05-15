import sqlite3
from pathlib import Path
from typing import Any, Optional


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "chipq.db"


def get_connection() -> sqlite3.Connection:
    """Open a SQLite connection with dict-like rows."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create database tables if they do not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stocks (
                ticker TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                market TEXT NOT NULL,
                role TEXT NOT NULL,
                expected_return REAL NOT NULL,
                risk_score REAL NOT NULL,
                selected_reason TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stock_prices (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                price_date TEXT NOT NULL,
                latest_price REAL,
                previous_close REAL,
                open_price REAL,
                high_price REAL,
                low_price REAL,
                volume REAL,
                currency TEXT,
                updated_at TEXT NOT NULL,
                UNIQUE(ticker, price_date)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS solver_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                solver TEXT NOT NULL,
                selected_tickers TEXT,
                energy REAL,
                optimality_gap REAL,
                constraint_violations INTEGER,
                runtime_sec REAL,
                status TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def upsert_stock(stock: dict[str, Any]) -> None:
    """Insert or update one stock master record."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO stocks (
                ticker, name, market, role, expected_return, risk_score, selected_reason
            )
            VALUES (
                :ticker, :name, :market, :role, :expected_return, :risk_score, :selected_reason
            )
            ON CONFLICT(ticker) DO UPDATE SET
                name = excluded.name,
                market = excluded.market,
                role = excluded.role,
                expected_return = excluded.expected_return,
                risk_score = excluded.risk_score,
                selected_reason = excluded.selected_reason
            """,
            stock,
        )
        conn.commit()


def get_all_stocks() -> list[dict[str, Any]]:
    """Return all stock master records."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT ticker, name, market, role, expected_return, risk_score, selected_reason
            FROM stocks
            ORDER BY
                CASE market
                    WHEN 'US' THEN 1
                    WHEN 'TW' THEN 2
                    WHEN 'JP' THEN 3
                    WHEN 'KR' THEN 4
                    ELSE 5
                END,
                ticker
            """
        ).fetchall()
    return [dict(row) for row in rows]


def upsert_stock_price(price_data: dict[str, Any]) -> None:
    """Insert or update latest price data by ticker and price_date."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO stock_prices (
                ticker,
                price_date,
                latest_price,
                previous_close,
                open_price,
                high_price,
                low_price,
                volume,
                currency,
                updated_at
            )
            VALUES (
                :ticker,
                :price_date,
                :latest_price,
                :previous_close,
                :open_price,
                :high_price,
                :low_price,
                :volume,
                :currency,
                :updated_at
            )
            ON CONFLICT(ticker, price_date) DO UPDATE SET
                latest_price = excluded.latest_price,
                previous_close = excluded.previous_close,
                open_price = excluded.open_price,
                high_price = excluded.high_price,
                low_price = excluded.low_price,
                volume = excluded.volume,
                currency = excluded.currency,
                updated_at = excluded.updated_at
            """,
            price_data,
        )
        conn.commit()


def get_latest_prices() -> dict[str, dict[str, Any]]:
    """Return each ticker's latest available price row."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT sp.*
            FROM stock_prices sp
            WHERE sp.id IN (
                SELECT inner_sp.id
                FROM stock_prices inner_sp
                WHERE inner_sp.ticker = sp.ticker
                ORDER BY inner_sp.price_date DESC, inner_sp.updated_at DESC
                LIMIT 1
            )
            """
        ).fetchall()
    return {row["ticker"]: dict(row) for row in rows}


def get_latest_price_by_ticker(ticker: str) -> Optional[dict[str, Any]]:
    """Return the latest available price row for one ticker."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM stock_prices
            WHERE ticker = ?
            ORDER BY price_date DESC, updated_at DESC
            LIMIT 1
            """,
            (ticker,),
        ).fetchone()
    return dict(row) if row else None


def insert_solver_result(result: dict[str, Any]) -> None:
    """Insert one solver benchmark result."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO solver_results (
                run_id,
                solver,
                selected_tickers,
                energy,
                optimality_gap,
                constraint_violations,
                runtime_sec,
                status,
                notes,
                created_at
            )
            VALUES (
                :run_id,
                :solver,
                :selected_tickers,
                :energy,
                :optimality_gap,
                :constraint_violations,
                :runtime_sec,
                :status,
                :notes,
                :created_at
            )
            """,
            result,
        )
        conn.commit()


def get_latest_solver_results() -> list[dict[str, Any]]:
    """Return the most recent solver benchmark run."""
    with get_connection() as conn:
        latest_run = conn.execute(
            """
            SELECT run_id
            FROM solver_results
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
        if latest_run is None:
            return []
        rows = conn.execute(
            """
            SELECT *
            FROM solver_results
            WHERE run_id = ?
            ORDER BY id
            """,
            (latest_run["run_id"],),
        ).fetchall()
    return [dict(row) for row in rows]
