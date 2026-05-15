import json
import logging
import math
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yfinance as yf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend import database
from backend.ml.bilstm_transformer_model import BiLSTMTransformerModel
from backend.ml.lstm_model import LSTMModel


logger = logging.getLogger(__name__)

AVAILABLE_MODEL_TYPES = ["historical_mean", "lstm", "bilstm_transformer"]
TRAINABLE_MODEL_TYPES = {"lstm", "bilstm_transformer"}
ARTIFACT_ROOT = Path(__file__).resolve().parents[1] / "artifacts"
DEFAULT_WINDOW_SIZE = 60
DEFAULT_FORECAST_HORIZON = 1
DEFAULT_ROLLING_COV_WINDOW = 60


class PredictionServiceError(Exception):
    """Application-level error that can be converted to an HTTP response."""

    def __init__(self, message: str, status_code: int = 400, detail: Any | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail or {"message": message}


def payload_to_dict(payload: Any) -> dict[str, Any]:
    """Support both Pydantic v1 and v2 model objects."""
    if hasattr(payload, "model_dump"):
        return payload.model_dump()
    if hasattr(payload, "dict"):
        return payload.dict()
    return dict(payload)


def safe_ticker_name(ticker: str) -> str:
    """Make a ticker safe for filesystem artifact names."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", ticker)


def model_dir(model_type: str) -> Path:
    return ARTIFACT_ROOT / model_type


def model_path(model_type: str, ticker: str) -> Path:
    return model_dir(model_type) / f"{safe_ticker_name(ticker)}.pt"


def metadata_path(model_type: str) -> Path:
    return model_dir(model_type) / "metadata.json"


def get_default_stock_list() -> list[str]:
    """Use the seeded semiconductor universe when a request omits stock_list."""
    database.init_db()
    return [row["ticker"] for row in database.get_all_stocks()]


def normalize_stock_list(stock_list: list[str] | None) -> list[str]:
    tickers = [str(ticker).strip() for ticker in (stock_list or []) if str(ticker).strip()]
    return tickers or get_default_stock_list()


def parse_date(value: str | None, fallback: date) -> date:
    if not value:
        return fallback
    return datetime.strptime(value, "%Y-%m-%d").date()


def inclusive_yfinance_end(end_date: date) -> str:
    """Yahoo's end parameter is exclusive, so add one calendar day."""
    return (end_date + timedelta(days=1)).isoformat()


def extract_close_frame(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Extract adjusted close when available, otherwise close, from yfinance output."""
    if raw.empty:
        return pd.DataFrame(columns=tickers)
    if isinstance(raw.columns, pd.MultiIndex):
        first_level = list(raw.columns.get_level_values(0).unique())
        field = "Adj Close" if "Adj Close" in first_level else "Close"
        close = raw[field].copy()
    else:
        field = "Adj Close" if "Adj Close" in raw.columns else "Close"
        close = raw[[field]].copy()
        close.columns = [tickers[0]]

    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    close = close.rename(columns={column: str(column) for column in close.columns})
    for ticker in tickers:
        if ticker not in close.columns:
            close[ticker] = np.nan
    return close[tickers].sort_index()


def fetch_close_history(
    tickers: list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    min_calendar_days: int = 365,
) -> pd.DataFrame:
    """Fetch adjusted close/close prices with columns aligned to tickers."""
    normalized = normalize_stock_list(tickers)
    end_dt = parse_date(end_date, datetime.utcnow().date())
    start_dt = parse_date(start_date, end_dt - timedelta(days=min_calendar_days))
    if start_dt >= end_dt:
        raise PredictionServiceError(
            "start_date must be earlier than end_date.",
            status_code=422,
        )

    try:
        raw = yf.download(
            normalized,
            start=start_dt.isoformat(),
            end=inclusive_yfinance_end(end_dt),
            auto_adjust=False,
            progress=False,
            group_by="column",
            threads=True,
        )
    except Exception as exc:
        raise PredictionServiceError(
            f"Failed to fetch price history from yfinance: {exc}",
            status_code=502,
        ) from exc
    return extract_close_frame(raw, normalized)


def build_supervised_windows(
    close: pd.Series,
    window_size: int,
    forecast_horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert close prices into sliding windows.

    X shape: (samples, window_size, 1)
    y shape: (samples,), horizon return from the end of the window.
    """
    clean_close = pd.to_numeric(close, errors="coerce").dropna()
    prices = clean_close.to_numpy(dtype=np.float64)
    if len(prices) < window_size + forecast_horizon + 2:
        return np.empty((0, window_size, 1)), np.empty((0,))

    returns = pd.Series(prices).pct_change().dropna().to_numpy(dtype=np.float64)
    features: list[np.ndarray] = []
    targets: list[float] = []
    max_start = len(prices) - window_size - forecast_horizon
    for start_idx in range(max_start):
        end_idx = start_idx + window_size
        target_end_idx = end_idx + forecast_horizon
        window_returns = returns[start_idx:end_idx]
        if len(window_returns) != window_size:
            continue
        target_return = prices[target_end_idx] / prices[end_idx] - 1.0
        if np.isfinite(window_returns).all() and math.isfinite(target_return):
            features.append(window_returns.reshape(window_size, 1))
            targets.append(float(target_return))

    if not features:
        return np.empty((0, window_size, 1)), np.empty((0,))
    return np.stack(features).astype(np.float32), np.array(targets, dtype=np.float32)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(np.mean(np.square(y_true - y_pred))) if len(y_true) else 0.0
    mae = float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else 0.0
    return {
        "mse": mse,
        "mae": mae,
        "rmse": float(math.sqrt(mse)),
        "directional_accuracy": directional_accuracy(y_true, y_pred),
    }


def aggregate_metrics(per_ticker: dict[str, dict[str, Any]]) -> dict[str, float]:
    metrics = [row["metrics"] for row in per_ticker.values() if row.get("metrics")]
    if not metrics:
        return {"mse": 0.0, "mae": 0.0, "rmse": 0.0, "directional_accuracy": 0.0}
    return {
        key: float(np.mean([metric[key] for metric in metrics]))
        for key in ["mse", "mae", "rmse", "directional_accuracy"]
    }


def build_model(model_type: str, params: dict[str, Any]) -> nn.Module:
    common = {
        "input_size": int(params.get("input_size", 1)),
        "hidden_size": int(params.get("hidden_size", 64)),
        "num_layers": int(params.get("num_layers", 1)),
        "dropout": float(params.get("dropout", 0.1)),
    }
    if model_type == "lstm":
        return LSTMModel(**common)
    if model_type == "bilstm_transformer":
        try:
            return BiLSTMTransformerModel(
                **common,
                nhead=int(params.get("transformer_heads", 4)),
                num_encoder_layers=int(params.get("transformer_layers", 2)),
                dim_feedforward=int(params.get("dim_feedforward", 128)),
            )
        except ValueError as exc:
            raise PredictionServiceError(str(exc), status_code=422) from exc
    raise PredictionServiceError(f"Unsupported trainable model_type: {model_type}", status_code=422)


def train_single_ticker(
    ticker: str,
    close: pd.Series,
    model_type: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    window_size = int(params.get("window_size", DEFAULT_WINDOW_SIZE))
    forecast_horizon = int(params.get("forecast_horizon", DEFAULT_FORECAST_HORIZON))
    epochs = int(params.get("epochs", 20))
    batch_size = int(params.get("batch_size", 32))
    learning_rate = float(params.get("learning_rate", 0.001))

    x, y = build_supervised_windows(close, window_size, forecast_horizon)
    if len(x) < 8:
        return {
            "status": "insufficient_data",
            "reason": (
                f"Need at least 8 supervised samples after window_size={window_size} "
                f"and forecast_horizon={forecast_horizon}; got {len(x)}."
            ),
            "samples": int(len(x)),
        }

    split_idx = max(1, int(len(x) * 0.8))
    if split_idx >= len(x):
        split_idx = len(x) - 1
    x_train, x_test = x[:split_idx], x[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    feature_mean = float(x_train.mean())
    feature_std = float(x_train.std() or 1.0)
    x_train = (x_train - feature_mean) / feature_std
    x_test = (x_test - feature_mean) / feature_std

    model_params = {
        **params,
        "input_size": 1,
        "window_size": window_size,
        "forecast_horizon": forecast_horizon,
    }
    model = build_model(model_type, model_params)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    dataset = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    loss_history: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_losses: list[float] = []
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            prediction = model(batch_x.float())
            loss = loss_fn(prediction, batch_y.float())
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))
        loss_history.append(float(np.mean(epoch_losses)) if epoch_losses else 0.0)

    model.eval()
    with torch.no_grad():
        test_pred = model(torch.from_numpy(x_test).float()).cpu().numpy()
    metrics = compute_metrics(y_test, test_pred)

    model_dir(model_type).mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_type": model_type,
            "ticker": ticker,
            "params": model_params,
            "feature_mean": feature_mean,
            "feature_std": feature_std,
            "metrics": metrics,
            "loss_history": loss_history,
        },
        model_path(model_type, ticker),
    )
    return {
        "status": "trained",
        "samples": int(len(x)),
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "metrics": metrics,
        "loss_history": loss_history,
    }


def train_expected_return_model(payload: Any) -> dict[str, Any]:
    """Train one model per ticker and persist artifacts for later μ prediction."""
    params = payload_to_dict(payload)
    model_type = params.get("model_type", "bilstm_transformer")
    if model_type not in TRAINABLE_MODEL_TYPES:
        if model_type == "historical_mean":
            return {
                "model_type": model_type,
                "model_status": "not_required",
                "message": "historical_mean does not require training.",
                "trained_tickers": [],
                "failed_tickers": [],
                "metrics": {},
                "loss_history": [],
            }
        raise PredictionServiceError(f"Unsupported model_type: {model_type}", status_code=422)

    stock_list = normalize_stock_list(params.get("stock_list"))
    window_size = int(params.get("window_size", DEFAULT_WINDOW_SIZE))
    forecast_horizon = int(params.get("forecast_horizon", DEFAULT_FORECAST_HORIZON))
    min_days = max(365, (window_size + forecast_horizon + 30) * 4)
    close_frame = fetch_close_history(
        stock_list,
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
        min_calendar_days=min_days,
    )

    per_ticker: dict[str, dict[str, Any]] = {}
    for ticker in stock_list:
        per_ticker[ticker] = train_single_ticker(ticker, close_frame[ticker], model_type, params)

    trained_tickers = [ticker for ticker, row in per_ticker.items() if row["status"] == "trained"]
    failed_tickers = {
        ticker: row["reason"]
        for ticker, row in per_ticker.items()
        if row["status"] != "trained"
    }
    if not trained_tickers:
        raise PredictionServiceError(
            "No model was trained because all stocks had insufficient data.",
            status_code=422,
            detail={"message": "Insufficient data.", "failed_tickers": failed_tickers},
        )

    metadata = {
        "model_type": model_type,
        "model_status": "trained",
        "trained_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "stock_list": stock_list,
        "trained_tickers": trained_tickers,
        "failed_tickers": failed_tickers,
        "params": params,
        "metrics": aggregate_metrics(per_ticker),
        "per_ticker": per_ticker,
        "loss_history": {
            ticker: row.get("loss_history", [])
            for ticker, row in per_ticker.items()
            if row["status"] == "trained"
        },
    }
    model_dir(model_type).mkdir(parents=True, exist_ok=True)
    metadata_path(model_type).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def read_metadata(model_type: str) -> dict[str, Any] | None:
    path = metadata_path(model_type)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def list_available_models() -> dict[str, Any]:
    """Return model registry information for the API and dashboard."""
    models: list[dict[str, Any]] = []
    for model_type in AVAILABLE_MODEL_TYPES:
        if model_type == "historical_mean":
            models.append(
                {
                    "model_type": model_type,
                    "label": "Historical Mean",
                    "status": "available",
                    "metrics": {},
                    "trained_tickers": [],
                }
            )
            continue
        metadata = read_metadata(model_type)
        models.append(
            {
                "model_type": model_type,
                "label": "LSTM" if model_type == "lstm" else "BiLSTM-Transformer",
                "status": "trained" if metadata else "not_trained",
                "metrics": (metadata or {}).get("metrics", {}),
                "trained_tickers": (metadata or {}).get("trained_tickers", []),
                "trained_at": (metadata or {}).get("trained_at"),
            }
        )
    return {"models": models}


def load_model_artifact(model_type: str, ticker: str) -> dict[str, Any]:
    path = model_path(model_type, ticker)
    if not path.exists():
        raise PredictionServiceError(
            f"{model_type} model is not trained for {ticker}.",
            status_code=400,
            detail={
                "message": "Model has not been trained.",
                "model_type": model_type,
                "ticker": ticker,
                "expected_artifact": str(path),
            },
        )
    return torch.load(path, map_location="cpu")


def predict_single_ticker(ticker: str, close: pd.Series, artifact: dict[str, Any]) -> float:
    params = artifact["params"]
    window_size = int(params.get("window_size", DEFAULT_WINDOW_SIZE))
    clean_close = pd.to_numeric(close, errors="coerce").dropna()
    returns = clean_close.pct_change().dropna().to_numpy(dtype=np.float32)
    if len(returns) < window_size:
        raise PredictionServiceError(
            f"Insufficient recent data for {ticker}. Need {window_size} daily returns; got {len(returns)}.",
            status_code=422,
            detail={
                "message": "Insufficient recent data.",
                "ticker": ticker,
                "required_returns": window_size,
                "available_returns": int(len(returns)),
            },
        )
    feature = returns[-window_size:].reshape(1, window_size, 1)
    feature = (feature - float(artifact["feature_mean"])) / float(artifact["feature_std"] or 1.0)
    model = build_model(artifact["model_type"], params)
    model.load_state_dict(artifact["model_state"])
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(feature).float()).cpu().item()
    return float(prediction)


def historical_mean_prediction(
    close: pd.Series,
    window_size: int,
    forecast_horizon: int,
) -> float:
    returns = pd.to_numeric(close, errors="coerce").dropna().pct_change().dropna()
    if len(returns) < window_size:
        raise PredictionServiceError(
            f"Insufficient data for historical_mean. Need {window_size} returns; got {len(returns)}.",
            status_code=422,
        )
    return float(returns.tail(window_size).mean() * forecast_horizon)


def predict_expected_returns(payload: Any) -> dict[str, Any]:
    """Predict μ for every stock in stock_list."""
    params = payload_to_dict(payload)
    model_type = params.get("model_type", "historical_mean")
    if model_type not in AVAILABLE_MODEL_TYPES:
        raise PredictionServiceError(f"Unsupported model_type: {model_type}", status_code=422)

    stock_list = normalize_stock_list(params.get("stock_list"))
    prediction_date = params.get("date") or params.get("end_date")
    window_size = int(params.get("window_size", DEFAULT_WINDOW_SIZE))
    forecast_horizon = int(params.get("forecast_horizon", DEFAULT_FORECAST_HORIZON))
    max_window = window_size
    if model_type in TRAINABLE_MODEL_TYPES:
        artifacts = {ticker: load_model_artifact(model_type, ticker) for ticker in stock_list}
        max_window = max(int(artifact["params"].get("window_size", window_size)) for artifact in artifacts.values())
    else:
        artifacts = {}

    end_dt = parse_date(prediction_date, datetime.utcnow().date())
    min_days = max(365, (max_window + forecast_horizon + 10) * 4)
    close_frame = fetch_close_history(
        stock_list,
        start_date=None,
        end_date=end_dt.isoformat(),
        min_calendar_days=min_days,
    )

    predicted_returns: dict[str, float] = {}
    insufficient: dict[str, str] = {}
    for ticker in stock_list:
        try:
            if model_type == "historical_mean":
                predicted_returns[ticker] = historical_mean_prediction(
                    close_frame[ticker],
                    window_size,
                    forecast_horizon,
                )
            else:
                predicted_returns[ticker] = predict_single_ticker(ticker, close_frame[ticker], artifacts[ticker])
        except PredictionServiceError as exc:
            insufficient[ticker] = exc.message

    if insufficient:
        raise PredictionServiceError(
            "Prediction failed because one or more stocks had insufficient data.",
            status_code=422,
            detail={"message": "Insufficient data.", "insufficient_data": insufficient},
        )

    metadata = read_metadata(model_type) if model_type in TRAINABLE_MODEL_TYPES else None
    return {
        "model_type": model_type,
        "predicted_return_mu": predicted_returns,
        "prediction_metrics": (metadata or {}).get("metrics", {}),
        "per_ticker_metrics": (metadata or {}).get("per_ticker", {}),
        "model_status": "available" if model_type == "historical_mean" else "trained",
        "window_size": window_size,
        "forecast_horizon": forecast_horizon,
    }


def rolling_covariance_matrix(
    stock_list: list[str],
    end_date: str | None = None,
    rolling_window: int = DEFAULT_ROLLING_COV_WINDOW,
) -> pd.DataFrame:
    """Compute the latest rolling covariance matrix from daily returns."""
    min_days = max(365, (rolling_window + 10) * 4)
    close_frame = fetch_close_history(
        stock_list,
        start_date=None,
        end_date=end_date,
        min_calendar_days=min_days,
    )
    returns = close_frame.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")
    recent = returns.tail(rolling_window)
    insufficient = {
        ticker: int(recent[ticker].dropna().shape[0])
        for ticker in stock_list
        if ticker not in recent.columns or recent[ticker].dropna().shape[0] < max(5, rolling_window // 3)
    }
    if insufficient:
        raise PredictionServiceError(
            "Unable to compute rolling covariance because data is insufficient.",
            status_code=422,
            detail={
                "message": "Insufficient data for rolling covariance.",
                "rolling_window": rolling_window,
                "insufficient_data": insufficient,
            },
        )

    covariance = recent[stock_list].cov().fillna(0.0)
    if covariance.shape != (len(stock_list), len(stock_list)):
        logger.error(
            "Covariance shape mismatch: Sigma=%s stock_list=%s",
            covariance.shape,
            len(stock_list),
        )
        raise PredictionServiceError(
            "Covariance shape mismatch.",
            status_code=500,
            detail={
                "message": "Covariance shape mismatch.",
                "sigma_shape": covariance.shape,
                "stock_count": len(stock_list),
            },
        )
    return covariance
