from typing import Any, Optional

from pydantic import BaseModel, Field


class StockItem(BaseModel):
    """Stock master data plus optional latest market price."""

    ticker: str
    name: str
    market: str
    role: str
    expected_return: float
    risk_score: float
    selected_reason: str
    latest_price: Optional[float] = None
    price_date: Optional[str] = None
    currency: Optional[str] = None
    updated_at: Optional[str] = None
    model_predicted_return: Optional[float] = None
    model_signal_source: Optional[str] = None
    expected_return_source: Optional[str] = None
    display_expected_return: Optional[float] = None


class PortfolioMetrics(BaseModel):
    """Portfolio-level metrics returned to the dashboard."""

    expected_return: float
    risk_score: float
    constraint_status: str
    supply_chain_status: str


class PortfolioRequest(BaseModel):
    """Request payload for portfolio generation."""

    theme: str
    scenario: str
    solver: str = "Compare All"
    model_type: str = "bilstm_transformer"
    language: str = "zh"
    supply_chain_enabled: bool = True
    cardinality: int = 5
    market_target: dict[str, int] = Field(
        default_factory=lambda: {"TW": 2, "US": 1, "JP": 1, "KR": 1}
    )
    explanation_mode: Optional[str] = None


class PortfolioResponse(BaseModel):
    """Portfolio generation response used by Streamlit."""

    portfolio: list[StockItem]
    metrics: PortfolioMetrics
    solver_comparison: list[dict[str, Any]]
    risk_return_data: list[StockItem]
    model_signal_data: list[dict[str, Any]] = Field(default_factory=list)
    risk_contribution_data: list[dict[str, Any]] = Field(default_factory=list)
    ai_explanation: str


class MarketUpdateResponse(BaseModel):
    """Result of a latest-price refresh."""

    message: str
    updated_count: int
    failed_count: int
    updated_tickers: list[str]
    failed_tickers: list[str]
    updated_at: str


class TrainRequest(BaseModel):
    """Request payload for model training."""

    model_type: str = "bilstm_transformer"
    stock_list: list[str] = Field(default_factory=list)
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    window_size: int = 60
    forecast_horizon: int = 1
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 0.001
    hidden_size: int = 64
    num_layers: int = 1
    transformer_heads: int = 4
    transformer_layers: int = 2
    dropout: float = 0.1
    dim_feedforward: int = 128


class TrainResponse(BaseModel):
    """Training result with aggregate and per-ticker metrics."""

    model_type: str
    model_status: str
    trained_tickers: list[str]
    failed_tickers: dict[str, str] | list[str]
    metrics: dict[str, Any]
    loss_history: dict[str, list[float]] | list[float]
    trained_at: Optional[str] = None
    params: dict[str, Any] = Field(default_factory=dict)


class PredictRequest(BaseModel):
    """Request payload for expected-return prediction."""

    model_type: str = "historical_mean"
    stock_list: list[str] = Field(default_factory=list)
    date: Optional[str] = None
    window_size: int = 60
    forecast_horizon: int = 1


class PredictResponse(BaseModel):
    """Predicted μ vector and model metrics."""

    model_type: str
    predicted_return_mu: dict[str, float]
    prediction_metrics: dict[str, Any]
    model_status: str
    window_size: int
    forecast_horizon: int
    per_ticker_metrics: dict[str, Any] = Field(default_factory=dict)


class OptimizeRequest(BaseModel):
    """Request payload for μ-source-aware QUBO optimization."""

    model_type: str = "historical_mean"
    stock_list: list[str] = Field(default_factory=list)
    date: Optional[str] = None
    risk_aversion_lambda: float = 1.0
    cardinality_k: int = 5
    market_constraints: dict[str, int] = Field(
        default_factory=lambda: {"TW": 2, "US": 1, "JP": 1, "KR": 1}
    )
    supply_chain_constraints: Any = True
    solver: str = "Brute Force"
    window_size: int = 60
    forecast_horizon: int = 1
    rolling_cov_window: int = 60
    penalty_cardinality: float = 100.0
    penalty_market: float = 100.0
    penalty_dependency: float = 50.0


class OptimizeResponse(BaseModel):
    """QUBO optimization result."""

    optimized_portfolio: list[dict[str, Any]]
    selected_stocks: list[str]
    weights: dict[str, float]
    binary_selection: dict[str, int]
    predicted_returns: dict[str, float]
    portfolio_expected_return: float
    portfolio_risk: float
    expected_return: float
    risk: float
    objective_energy: float
    energy_terms: dict[str, float]
    solver_name: str
    solver_runtime_sec: float
    constraint_status: dict[str, Any]
    constraint_violation: int
    model_type_used: str
