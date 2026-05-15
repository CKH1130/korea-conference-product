import itertools
import logging
import random
import time
from typing import Any

import numpy as np
import pandas as pd

from backend.services.market_data_service import get_prices_with_stocks
from backend.services.prediction_service import (
    DEFAULT_ROLLING_COV_WINDOW,
    PredictionServiceError,
    normalize_stock_list,
    predict_expected_returns,
    rolling_covariance_matrix,
)


logger = logging.getLogger(__name__)

DEFAULT_DEPENDENCIES = [("NVDA", "2330.TW"), ("AMD", "2330.TW"), ("2330.TW", "ASML")]
DEFAULT_PENALTIES = {"cardinality": 100.0, "market": 100.0, "dependency": 50.0}


def get_stock_frame(stock_list: list[str]) -> pd.DataFrame:
    rows = get_prices_with_stocks()
    data = pd.DataFrame(rows)
    if data.empty:
        raise PredictionServiceError("Stock universe is empty.", status_code=500)
    data = data[data["ticker"].isin(stock_list)].copy()
    missing = [ticker for ticker in stock_list if ticker not in set(data["ticker"])]
    if missing:
        raise PredictionServiceError(
            "One or more requested tickers are not in the seeded stock universe.",
            status_code=422,
            detail={"message": "Unknown ticker.", "missing_tickers": missing},
        )
    data["order"] = data["ticker"].apply(stock_list.index)
    return data.sort_values("order").drop(columns=["order"]).reset_index(drop=True)


def parse_supply_chain_constraints(value: Any) -> list[tuple[str, str]]:
    if value is False or value is None:
        return []
    if value is True:
        return DEFAULT_DEPENDENCIES
    if isinstance(value, dict):
        dependencies = value.get("dependencies", DEFAULT_DEPENDENCIES)
    else:
        dependencies = value
    parsed: list[tuple[str, str]] = []
    for item in dependencies:
        if isinstance(item, dict):
            dep = item.get("dependent") or item.get("dep")
            relies_on = item.get("relies_on") or item.get("required")
        else:
            dep, relies_on = item
        if dep and relies_on:
            parsed.append((str(dep), str(relies_on)))
    return parsed


def energy_terms(
    x: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    stock_df: pd.DataFrame,
    risk_aversion_lambda: float,
    cardinality_k: int,
    market_constraints: dict[str, int],
    dependencies: list[tuple[str, str]],
    penalties: dict[str, float],
) -> dict[str, float]:
    tickers = stock_df["ticker"].tolist()
    ticker_to_index = {ticker: idx for idx, ticker in enumerate(tickers)}
    h_pi = -float(mu @ x) + float(risk_aversion_lambda * (x @ sigma @ x))
    h_card = float((x.sum() - cardinality_k) ** 2)

    h_market = 0.0
    for market, target in market_constraints.items():
        market_mask = (stock_df["market"] == market).to_numpy(dtype=float)
        h_market += float((market_mask @ x - int(target)) ** 2)

    h_dep = 0.0
    for dependent, required in dependencies:
        if dependent in ticker_to_index and required in ticker_to_index:
            dep_value = x[ticker_to_index[dependent]]
            required_value = x[ticker_to_index[required]]
            h_dep += float(dep_value * (1.0 - required_value))

    energy = (
        h_pi
        + penalties["cardinality"] * h_card
        + penalties["market"] * h_market
        + penalties["dependency"] * h_dep
    )
    return {
        "H_pi": h_pi,
        "H_card": h_card,
        "H_market": h_market,
        "H_dep": h_dep,
        "energy": float(energy),
    }


def count_constraint_violations(
    selected_tickers: list[str],
    stock_df: pd.DataFrame,
    cardinality_k: int,
    market_constraints: dict[str, int],
    dependencies: list[tuple[str, str]],
) -> dict[str, Any]:
    selected = stock_df[stock_df["ticker"].isin(selected_tickers)]
    market_counts = selected["market"].value_counts().to_dict()
    market_violations = {
        market: int(abs(market_counts.get(market, 0) - target))
        for market, target in market_constraints.items()
    }
    dependency_violations = [
        {"dependent": dep, "required": required}
        for dep, required in dependencies
        if dep in selected_tickers and required not in selected_tickers
    ]
    cardinality_violation = int(abs(len(selected_tickers) - cardinality_k))
    total = cardinality_violation + sum(market_violations.values()) + len(dependency_violations)
    return {
        "total": int(total),
        "cardinality": cardinality_violation,
        "market": market_violations,
        "dependency": dependency_violations,
        "status": "Pass" if total == 0 else "Warning",
    }


def solve_brute_force_qubo(
    mu: np.ndarray,
    sigma: np.ndarray,
    stock_df: pd.DataFrame,
    risk_aversion_lambda: float,
    cardinality_k: int,
    market_constraints: dict[str, int],
    dependencies: list[tuple[str, str]],
    penalties: dict[str, float],
) -> dict[str, Any]:
    start = time.perf_counter()
    n_assets = len(stock_df)
    if cardinality_k < 0 or cardinality_k > n_assets:
        raise PredictionServiceError(
            "cardinality_k is outside available universe size.",
            status_code=422,
            detail={"cardinality_k": cardinality_k, "asset_count": n_assets},
        )

    best_x: np.ndarray | None = None
    best_terms: dict[str, float] | None = None
    for combo in itertools.combinations(range(n_assets), cardinality_k):
        x = np.zeros(n_assets, dtype=float)
        x[list(combo)] = 1.0
        terms = energy_terms(
            x,
            mu,
            sigma,
            stock_df,
            risk_aversion_lambda,
            cardinality_k,
            market_constraints,
            dependencies,
            penalties,
        )
        if best_terms is None or terms["energy"] < best_terms["energy"]:
            best_x = x
            best_terms = terms

    return {
        "x": best_x if best_x is not None else np.zeros(n_assets, dtype=float),
        "terms": best_terms or {},
        "runtime_sec": time.perf_counter() - start,
        "solver_name": "Brute Force",
    }


def random_k_vector(n_assets: int, cardinality_k: int) -> np.ndarray:
    x = np.zeros(n_assets, dtype=float)
    if cardinality_k <= 0:
        return x
    selected = random.sample(range(n_assets), min(cardinality_k, n_assets))
    x[selected] = 1.0
    return x


def solve_simulated_annealing_qubo(
    mu: np.ndarray,
    sigma: np.ndarray,
    stock_df: pd.DataFrame,
    risk_aversion_lambda: float,
    cardinality_k: int,
    market_constraints: dict[str, int],
    dependencies: list[tuple[str, str]],
    penalties: dict[str, float],
    steps: int = 1500,
    seed: int = 42,
) -> dict[str, Any]:
    start = time.perf_counter()
    random.seed(seed)
    n_assets = len(stock_df)
    if cardinality_k < 0 or cardinality_k > n_assets:
        raise PredictionServiceError(
            "cardinality_k is outside available universe size.",
            status_code=422,
            detail={"cardinality_k": cardinality_k, "asset_count": n_assets},
        )

    current = random_k_vector(n_assets, cardinality_k)
    current_terms = energy_terms(
        current,
        mu,
        sigma,
        stock_df,
        risk_aversion_lambda,
        cardinality_k,
        market_constraints,
        dependencies,
        penalties,
    )
    best = current.copy()
    best_terms = current_terms.copy()

    for step in range(steps):
        selected = np.where(current == 1)[0].tolist()
        unselected = np.where(current == 0)[0].tolist()
        candidate = current.copy()
        if selected and unselected:
            candidate[random.choice(selected)] = 0.0
            candidate[random.choice(unselected)] = 1.0
        elif n_assets:
            flip_idx = random.randrange(n_assets)
            candidate[flip_idx] = 1.0 - candidate[flip_idx]
        candidate_terms = energy_terms(
            candidate,
            mu,
            sigma,
            stock_df,
            risk_aversion_lambda,
            cardinality_k,
            market_constraints,
            dependencies,
            penalties,
        )
        temperature = max(0.001, 1.0 - step / max(steps, 1))
        delta = candidate_terms["energy"] - current_terms["energy"]
        if delta < 0 or random.random() < np.exp(-delta / temperature):
            current = candidate
            current_terms = candidate_terms
        if current_terms["energy"] < best_terms["energy"]:
            best = current.copy()
            best_terms = current_terms.copy()

    return {
        "x": best,
        "terms": best_terms,
        "runtime_sec": time.perf_counter() - start,
        "solver_name": "Simulated Annealing",
    }


def portfolio_output(
    solution: dict[str, Any],
    mu_by_ticker: dict[str, float],
    sigma_df: pd.DataFrame,
    stock_df: pd.DataFrame,
    cardinality_k: int,
    market_constraints: dict[str, int],
    dependencies: list[tuple[str, str]],
    model_type: str,
) -> dict[str, Any]:
    x = np.asarray(solution["x"], dtype=float)
    tickers = stock_df["ticker"].tolist()
    selected_tickers = [ticker for ticker, value in zip(tickers, x) if int(round(value)) == 1]
    selected_count = len(selected_tickers)
    weights = {
        ticker: (1.0 / selected_count if ticker in selected_tickers and selected_count else 0.0)
        for ticker in tickers
    }
    w = np.array([weights[ticker] for ticker in tickers], dtype=float)
    mu = np.array([mu_by_ticker[ticker] for ticker in tickers], dtype=float)
    sigma = sigma_df.loc[tickers, tickers].to_numpy(dtype=float)
    portfolio_expected_return = float(w @ mu)
    portfolio_risk = float(w @ sigma @ w)
    constraint_status = count_constraint_violations(
        selected_tickers,
        stock_df,
        cardinality_k,
        market_constraints,
        dependencies,
    )
    optimized_portfolio = []
    for _, row in stock_df.iterrows():
        ticker = row["ticker"]
        optimized_portfolio.append(
            {
                "ticker": ticker,
                "name": row["name"],
                "market": row["market"],
                "binary_selection": int(ticker in selected_tickers),
                "weight": weights[ticker],
                "predicted_return": float(mu_by_ticker[ticker]),
            }
        )

    return {
        "optimized_portfolio": optimized_portfolio,
        "selected_stocks": selected_tickers,
        "weights": weights,
        "binary_selection": {ticker: int(ticker in selected_tickers) for ticker in tickers},
        "predicted_returns": mu_by_ticker,
        "portfolio_expected_return": portfolio_expected_return,
        "portfolio_risk": portfolio_risk,
        "expected_return": portfolio_expected_return,
        "risk": portfolio_risk,
        "objective_energy": float(solution["terms"].get("energy", 0.0)),
        "energy_terms": solution["terms"],
        "solver_name": solution["solver_name"],
        "solver_runtime_sec": solution["runtime_sec"],
        "constraint_status": constraint_status,
        "constraint_violation": constraint_status["total"],
        "model_type_used": model_type,
    }


def optimize_portfolio(payload: Any) -> dict[str, Any]:
    """Run QUBO portfolio optimization using μ from the selected model."""
    params = payload.model_dump() if hasattr(payload, "model_dump") else payload.dict() if hasattr(payload, "dict") else dict(payload)
    model_type = params.get("model_type", "historical_mean")
    stock_list = normalize_stock_list(params.get("stock_list"))
    stock_df = get_stock_frame(stock_list)

    prediction = predict_expected_returns(
        {
            "model_type": model_type,
            "stock_list": stock_list,
            "date": params.get("date"),
            "window_size": params.get("window_size", 60),
            "forecast_horizon": params.get("forecast_horizon", 1),
        }
    )
    mu_by_ticker = prediction["predicted_return_mu"]
    sigma_df = rolling_covariance_matrix(
        stock_list,
        end_date=params.get("date"),
        rolling_window=int(params.get("rolling_cov_window", DEFAULT_ROLLING_COV_WINDOW)),
    )

    tickers = stock_df["ticker"].tolist()
    mu = np.array([mu_by_ticker[ticker] for ticker in tickers], dtype=float)
    sigma = sigma_df.loc[tickers, tickers].to_numpy(dtype=float)
    if mu.shape[0] != len(tickers) or sigma.shape != (len(tickers), len(tickers)):
        logger.error(
            "QUBO shape mismatch: mu=%s Sigma=%s stock_list=%s",
            mu.shape,
            sigma.shape,
            len(tickers),
        )
        raise PredictionServiceError(
            "Shape mismatch between μ, Σ, and stock_list.",
            status_code=500,
            detail={
                "message": "Shape mismatch.",
                "mu_shape": mu.shape,
                "sigma_shape": sigma.shape,
                "stock_count": len(tickers),
            },
        )

    market_constraints = params.get("market_constraints") or {}
    cardinality_k = int(params.get("cardinality_k") or sum(int(v) for v in market_constraints.values()) or 5)
    dependencies = parse_supply_chain_constraints(params.get("supply_chain_constraints", True))
    penalties = {
        "cardinality": float(params.get("penalty_cardinality", DEFAULT_PENALTIES["cardinality"])),
        "market": float(params.get("penalty_market", DEFAULT_PENALTIES["market"])),
        "dependency": float(params.get("penalty_dependency", DEFAULT_PENALTIES["dependency"])),
    }
    risk_aversion_lambda = float(params.get("risk_aversion_lambda", 1.0))
    solver = params.get("solver", "Brute Force")

    if solver == "Simulated Annealing":
        solution = solve_simulated_annealing_qubo(
            mu,
            sigma,
            stock_df,
            risk_aversion_lambda,
            cardinality_k,
            market_constraints,
            dependencies,
            penalties,
        )
    elif solver == "Compare All":
        brute = solve_brute_force_qubo(
            mu,
            sigma,
            stock_df,
            risk_aversion_lambda,
            cardinality_k,
            market_constraints,
            dependencies,
            penalties,
        )
        annealing = solve_simulated_annealing_qubo(
            mu,
            sigma,
            stock_df,
            risk_aversion_lambda,
            cardinality_k,
            market_constraints,
            dependencies,
            penalties,
        )
        solution = brute if brute["terms"]["energy"] <= annealing["terms"]["energy"] else annealing
        solution["solver_name"] = f"{solution['solver_name']} (Compare All winner)"
    else:
        solution = solve_brute_force_qubo(
            mu,
            sigma,
            stock_df,
            risk_aversion_lambda,
            cardinality_k,
            market_constraints,
            dependencies,
            penalties,
        )
        if solver not in {"Brute Force", "QAOA Simulator", "QAOA Hardware"}:
            solution["solver_name"] = f"Brute Force (fallback for {solver})"
        elif solver in {"QAOA Simulator", "QAOA Hardware"}:
            solution["solver_name"] = f"Brute Force (QUBO objective; {solver} remains in /portfolio/generate benchmark)"

    return portfolio_output(
        solution,
        mu_by_ticker,
        sigma_df,
        stock_df,
        cardinality_k,
        market_constraints,
        dependencies,
        model_type,
    )
