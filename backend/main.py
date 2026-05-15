from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.database import get_latest_solver_results, init_db
from backend.models import (
    MarketUpdateResponse,
    OptimizeRequest,
    OptimizeResponse,
    PortfolioRequest,
    PortfolioResponse,
    PredictRequest,
    PredictResponse,
    StockItem,
    TrainRequest,
    TrainResponse,
)
from backend.seed_db import seed_stocks
from backend.services.market_data_service import get_prices_with_stocks, update_all_latest_prices
from backend.services.portfolio_service import generate_portfolio
from backend.services.prediction_service import (
    PredictionServiceError,
    list_available_models,
    predict_expected_returns,
    train_expected_return_model,
)
from backend.services.qubo_service import optimize_portfolio
from backend.services.solver_service import get_qaoa_reference_tables


app = FastAPI(title="ChipQ Scenario ETF Builder API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    """Initialize SQLite and seed the stock universe."""
    init_db()
    seed_stocks()


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


def raise_prediction_http_error(exc: PredictionServiceError) -> None:
    """Convert model-service errors into clear FastAPI responses."""
    raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@app.get("/models")
def models() -> dict:
    """Return available expected-return models and their training status."""
    return list_available_models()


@app.post("/market/update-prices", response_model=MarketUpdateResponse)
def update_prices() -> dict:
    """Fetch all latest prices from yfinance and write them to SQLite."""
    result = update_all_latest_prices()
    return {
        "message": "Latest prices updated successfully",
        **result,
    }


@app.get("/market/latest-prices", response_model=list[StockItem])
def latest_prices() -> list[dict]:
    """Return stocks joined with latest available prices."""
    return get_prices_with_stocks()


@app.post("/train", response_model=TrainResponse)
def train_model(request: TrainRequest) -> dict:
    """Train LSTM or BiLSTM-Transformer expected-return models."""
    try:
        return train_expected_return_model(request)
    except PredictionServiceError as exc:
        raise_prediction_http_error(exc)


@app.post("/predict", response_model=PredictResponse)
def predict_model(request: PredictRequest) -> dict:
    """Return predicted-return μ vector for the selected model."""
    try:
        return predict_expected_returns(request)
    except PredictionServiceError as exc:
        raise_prediction_http_error(exc)


@app.post("/optimize", response_model=OptimizeResponse)
def optimize(request: OptimizeRequest) -> dict:
    """Optimize a binary semiconductor portfolio using the selected μ source."""
    try:
        return optimize_portfolio(request)
    except PredictionServiceError as exc:
        raise_prediction_http_error(exc)


@app.post("/portfolio/generate", response_model=PortfolioResponse)
def portfolio_generate(request: PortfolioRequest) -> dict:
    """Generate a portfolio using latest price data when available."""
    return generate_portfolio(request)


@app.get("/solver/latest-results")
def solver_latest_results() -> list[dict]:
    """Return the latest persisted solver benchmark rows."""
    return get_latest_solver_results()


@app.get("/solver/qaoa-reference")
def solver_qaoa_reference() -> dict:
    """Return historical QAOA simulator and IBM Quantum hardware reference tables."""
    return get_qaoa_reference_tables()
