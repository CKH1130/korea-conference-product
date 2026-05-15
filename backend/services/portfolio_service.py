import logging
from typing import Any

import numpy as np
import pandas as pd

from backend.models import PortfolioRequest
from backend.services.explanation_service import generate_ai_explanation
from backend.services.market_data_service import get_prices_with_stocks
from backend.services.prediction_service import (
    DEFAULT_ROLLING_COV_WINDOW,
    TRAINABLE_MODEL_TYPES,
    PredictionServiceError,
    model_path,
    predict_expected_returns,
    rolling_covariance_matrix,
)
from backend.services.solver_service import run_solver_comparison


DEFAULT_MARKET_TARGET = {"TW": 2, "US": 1, "JP": 1, "KR": 1}
MODEL_SIGNAL_FALLBACK = "historical_mean"
logger = logging.getLogger(__name__)


def apply_model_return_signal(stock_df: pd.DataFrame, model_type: str) -> pd.DataFrame:
    """Build a solver input frame whose expected_return column uses μ signals.

    The returned frame is for solver/ranking only. Frontend display should still
    use the original stock frame so the dashboard layout and chart scale remain
    consistent with the previous version.
    """
    if stock_df.empty or "ticker" not in stock_df.columns:
        return stock_df

    stock_list = stock_df["ticker"].dropna().astype(str).tolist()
    attempted_model_types = [model_type]
    if model_type != MODEL_SIGNAL_FALLBACK:
        attempted_model_types.append(MODEL_SIGNAL_FALLBACK)

    combined_mu: dict[str, float] = {}
    signal_sources: dict[str, str] = {}
    for candidate_model_type in attempted_model_types:
        remaining_tickers = [ticker for ticker in stock_list if ticker not in combined_mu]
        if not remaining_tickers:
            break
        if candidate_model_type in TRAINABLE_MODEL_TYPES:
            missing_artifacts = [
                ticker
                for ticker in remaining_tickers
                if not model_path(candidate_model_type, ticker).exists()
            ]
            if missing_artifacts:
                logger.warning(
                    "%s artifacts are missing for tickers: %s",
                    candidate_model_type,
                    ", ".join(missing_artifacts),
                )
            remaining_tickers = [
                ticker
                for ticker in remaining_tickers
                if model_path(candidate_model_type, ticker).exists()
            ]
            if not remaining_tickers:
                continue
        try:
            prediction = predict_expected_returns(
                {
                    "model_type": candidate_model_type,
                    "stock_list": remaining_tickers,
                    "window_size": 60,
                    "forecast_horizon": 1,
                }
            )
            predicted_mu = prediction["predicted_return_mu"]
            combined_mu.update(predicted_mu)
            signal_sources.update(
                {ticker: candidate_model_type for ticker in predicted_mu}
            )
        except PredictionServiceError as exc:
            logger.warning(
                "Unable to apply %s expected-return signal: %s",
                candidate_model_type,
                exc.message,
            )

    result = stock_df.copy()
    result["model_predicted_return"] = result["ticker"].map(combined_mu)
    result["model_signal_source"] = (
        result["ticker"].map(signal_sources).fillna("seeded_baseline")
    )
    if combined_mu:
        result["expected_return"] = result["ticker"].map(combined_mu).fillna(result["expected_return"])
        result["expected_return_source"] = model_type
        return result

    logger.warning("Using seeded expected_return because no model signal was available.")
    result["expected_return_source"] = "seeded_baseline"
    return result


def build_model_signal_records(
    display_stock_df: pd.DataFrame,
    solver_stock_df: pd.DataFrame,
    selected_tickers: list[str],
) -> list[dict[str, Any]]:
    """Return model μ data for a separate frontend signal chart."""
    if display_stock_df.empty or solver_stock_df.empty:
        return []

    signal_cols = [
        "ticker",
        "model_predicted_return",
        "model_signal_source",
    ]
    signal_df = solver_stock_df[
        [column for column in signal_cols if column in solver_stock_df.columns]
    ].copy()
    data = display_stock_df.merge(signal_df, on="ticker", how="left")
    selected = set(selected_tickers)
    data["selected"] = data["ticker"].apply(lambda ticker: ticker in selected)
    return clean_records(
        data[
            [
                "ticker",
                "name",
                "market",
                "model_predicted_return",
                "model_signal_source",
                "selected",
            ]
        ]
    )


def attach_model_signal_to_portfolio(
    portfolio_df: pd.DataFrame,
    solver_stock_df: pd.DataFrame,
) -> pd.DataFrame:
    """Use model μ as the displayed expected return for selected stocks."""
    if portfolio_df.empty or solver_stock_df.empty:
        return portfolio_df

    signal_columns = [
        "ticker",
        "model_predicted_return",
        "model_signal_source",
        "expected_return_source",
    ]
    signal_df = solver_stock_df[
        [column for column in signal_columns if column in solver_stock_df.columns]
    ].copy()
    result = portfolio_df.merge(signal_df, on="ticker", how="left")
    result["display_expected_return"] = result["expected_return"]
    if "model_predicted_return" in result.columns:
        result["expected_return"] = result["model_predicted_return"].fillna(result["expected_return"])
    return result


def get_recommended_portfolio(
    theme: str,
    scenario: str,
    data: pd.DataFrame,
    market_target: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Return a mock portfolio based on theme, scenario, and market targets."""
    # TODO:
    # Replace this rule-based mock portfolio selection with real QUBO solver output.
    # Future solver pipeline:
    # 1. Build QUBO matrix from expected_return, covariance matrix, cardinality constraints,
    #    market allocation constraints, and supply chain dependency constraints.
    # 2. Solve by Brute Force, Simulated Annealing, QAOA Simulator, or IBM Quantum Hardware.
    # 3. Convert binary solution vector x into selected portfolio tickers.
    if market_target is None:
        market_target = DEFAULT_MARKET_TARGET

    theme_map = {
        "AI 半導體": ["NVDA", "2330.TW", "2454.TW", "6857.T", "000660.KS"],
        "Chip 4 供應鏈": ["ASML", "2330.TW", "3711.TW", "8035.T", "005930.KS"],
        "高波動防禦型": ["ASML", "2330.TW", "6488.TWO", "4063.T", "005930.KS"],
        "地緣政治風險避險型": ["AMAT", "2330.TW", "3711.TW", "4063.T", "005930.KS"],
        "先進製程受惠型": ["ASML", "2330.TW", "2454.TW", "8035.T", "042700.KS"],
    }

    tickers = theme_map.get(theme, theme_map["AI 半導體"])
    if scenario == "事件衝擊日":
        tickers = ["NVDA", "2330.TW", "3711.TW", "8035.T", "000660.KS"]
    elif scenario == "高波動日" and theme != "AI 半導體":
        tickers = ["ASML", "2330.TW", "6488.TWO", "4063.T", "005930.KS"]
    elif scenario == "大漲日" and theme == "AI 半導體":
        tickers = ["NVDA", "2330.TW", "2454.TW", "6857.T", "000660.KS"]

    ranked_tickers = tickers + [
        ticker
        for ticker in data.sort_values("expected_return", ascending=False)["ticker"].tolist()
        if ticker not in tickers
    ]
    selected_tickers: list[str] = []
    for market, target in market_target.items():
        market_candidates = data[data["market"] == market]["ticker"].tolist()
        ranked_market_candidates = [
            ticker for ticker in ranked_tickers if ticker in market_candidates
        ]
        selected_tickers.extend(ranked_market_candidates[:target])

    portfolio = data[data["ticker"].isin(selected_tickers)].copy()
    if portfolio.empty:
        return portfolio
    portfolio["order"] = portfolio["ticker"].apply(selected_tickers.index)
    return portfolio.sort_values("order").drop(columns=["order"])


def compute_portfolio_metrics(
    portfolio_df: pd.DataFrame,
    cardinality: int,
    market_target: dict[str, int],
    supply_chain_enabled: bool = True,
) -> dict[str, Any]:
    """Compute portfolio-level metrics and constraint status."""
    market_counts = portfolio_df["market"].value_counts().to_dict() if not portfolio_df.empty else {}
    constraint_pass = len(portfolio_df) == cardinality and all(
        market_counts.get(market, 0) == target for market, target in market_target.items()
    )

    tickers = set(portfolio_df["ticker"]) if not portfolio_df.empty else set()
    supply_chain_checked = "2330.TW" in tickers and bool(
        tickers.intersection({"NVDA", "AMD", "ASML", "8035.T"})
    )

    return {
        "expected_return": 0.0 if portfolio_df.empty else float(portfolio_df["expected_return"].mean()),
        "risk_score": 0.0 if portfolio_df.empty else float(portfolio_df["risk_score"].mean()),
        "constraint_status": "Pass" if constraint_pass else "Warning",
        "supply_chain_status": (
            "Disabled"
            if not supply_chain_enabled
            else "Checked"
            if supply_chain_checked
            else "Review"
        ),
    }


def build_risk_contribution_records(portfolio_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute equal-weight portfolio risk contribution for selected stocks.

    Primary path uses the same 60-day rolling covariance concept as the QUBO
    risk term. If Yahoo covariance data is unavailable, fall back to the
    existing risk_score so the dashboard still shows a connected risk view.
    """
    if portfolio_df.empty or "ticker" not in portfolio_df.columns:
        return []

    selected_tickers = portfolio_df["ticker"].dropna().astype(str).tolist()
    if not selected_tickers:
        return []

    ordered = portfolio_df.copy()
    ordered["ticker"] = ordered["ticker"].astype(str)
    ordered["order"] = ordered["ticker"].apply(selected_tickers.index)
    ordered = ordered.sort_values("order").drop(columns=["order"])

    selected_count = len(selected_tickers)
    weights = np.full(selected_count, 1.0 / selected_count, dtype=float)
    source = "rolling_covariance_60d"
    portfolio_variance: float | None = None
    annualized_volatility: float | None = None

    try:
        sigma_df = rolling_covariance_matrix(
            selected_tickers,
            rolling_window=DEFAULT_ROLLING_COV_WINDOW,
        )
        sigma = sigma_df.loc[selected_tickers, selected_tickers].to_numpy(dtype=float)
        portfolio_variance = float(weights @ sigma @ weights)
        if not np.isfinite(portfolio_variance) or abs(portfolio_variance) < 1e-12:
            raise ValueError("Portfolio variance is too small or invalid.")

        marginal_risk = sigma @ weights
        raw_contributions = weights * marginal_risk
        contribution_pct = raw_contributions / portfolio_variance
        annualized_volatility = float(np.sqrt(max(portfolio_variance, 0.0) * 252.0))
    except Exception as exc:
        logger.warning(
            "Using risk_score fallback for portfolio risk contribution: %s",
            exc,
        )
        source = "risk_score_fallback"
        risk_scores = pd.to_numeric(ordered.get("risk_score"), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        raw_contributions = weights * risk_scores
        total_score = float(raw_contributions.sum())
        if not np.isfinite(total_score) or total_score <= 0:
            contribution_pct = np.full(selected_count, 1.0 / selected_count, dtype=float)
            raw_contributions = contribution_pct.copy()
        else:
            contribution_pct = raw_contributions / total_score
        marginal_risk = risk_scores

    records: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(ordered.iterrows()):
        records.append(
            {
                "ticker": row["ticker"],
                "name": row.get("name"),
                "market": row.get("market"),
                "weight": float(weights[idx]),
                "risk_contribution": float(raw_contributions[idx]),
                "risk_contribution_pct": float(contribution_pct[idx]),
                "marginal_risk": float(marginal_risk[idx]),
                "portfolio_variance": portfolio_variance,
                "annualized_volatility": annualized_volatility,
                "risk_source": source,
                "rolling_window": DEFAULT_ROLLING_COV_WINDOW,
            }
        )
    return records


def clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert pandas NaN values to JSON-safe None values."""
    return df.astype(object).where(pd.notnull(df), None).to_dict(orient="records")


def generate_portfolio(request: PortfolioRequest) -> dict[str, Any]:
    """Generate a portfolio response using latest prices when available."""
    stock_rows = get_prices_with_stocks()
    display_stock_df = pd.DataFrame(stock_rows)
    solver_stock_df = apply_model_return_signal(display_stock_df, request.model_type)
    market_target = request.market_target

    solver_run = run_solver_comparison(
        request.solver,
        solver_stock_df,
        request.theme,
        request.scenario,
        request.cardinality,
        market_target,
    )
    selected_tickers = solver_run["selected_tickers"]
    portfolio_df = display_stock_df[display_stock_df["ticker"].isin(selected_tickers)].copy()
    if not portfolio_df.empty:
        portfolio_df["order"] = portfolio_df["ticker"].apply(selected_tickers.index)
        portfolio_df = portfolio_df.sort_values("order").drop(columns=["order"])

    if portfolio_df.empty:
        signal_portfolio_df = get_recommended_portfolio(
            request.theme,
            request.scenario,
            solver_stock_df,
            market_target=market_target,
        )
        fallback_tickers = signal_portfolio_df["ticker"].tolist() if not signal_portfolio_df.empty else []
        selected_tickers = fallback_tickers
        portfolio_df = display_stock_df[display_stock_df["ticker"].isin(fallback_tickers)].copy()
        if not portfolio_df.empty:
            portfolio_df["order"] = portfolio_df["ticker"].apply(fallback_tickers.index)
            portfolio_df = portfolio_df.sort_values("order").drop(columns=["order"])

    portfolio_df = attach_model_signal_to_portfolio(portfolio_df, solver_stock_df)
    metrics = compute_portfolio_metrics(
        portfolio_df,
        cardinality=request.cardinality,
        market_target=market_target,
        supply_chain_enabled=request.supply_chain_enabled,
    )
    # Build per-stock risk contribution records and pass to explanation generator
    risk_records = build_risk_contribution_records(portfolio_df)
    ai_explanation = generate_ai_explanation(
        request.theme,
        request.scenario,
        request.solver,
        metrics,
        request.supply_chain_enabled,
        cardinality=request.cardinality,
        market_target=market_target,
        language=request.language,
        per_stock_records=risk_records,
        provider=(request.explanation_mode or None),
    )

    return {
        "portfolio": clean_records(portfolio_df),
        "metrics": metrics,
        "solver_comparison": solver_run["rows"],
        "risk_return_data": clean_records(display_stock_df),
        "model_signal_data": build_model_signal_records(
            display_stock_df,
            solver_stock_df,
            selected_tickers,
        ),
        "risk_contribution_data": build_risk_contribution_records(portfolio_df),
        "ai_explanation": ai_explanation,
    }
