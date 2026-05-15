import itertools
import json
import random
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from backend.database import insert_solver_result


SOLVER_ORDER = [
    "Brute Force",
    "Simulated Annealing",
    "QAOA Simulator",
    "QAOA Hardware",
]

ASSET_ORDER = [
    "NVDA",
    "AMD",
    "QCOM",
    "AMAT",
    "ASML",
    "2330.TW",
    "2454.TW",
    "3711.TW",
    "6488.TWO",
    "8035.T",
    "6857.T",
    "4063.T",
    "005930.KS",
    "000660.KS",
    "042700.KS",
]

QAOA_EFFICIENCY_REFERENCE = [
    {
        "rebalance_date": "2019-05-13",
        "sim_time": "0.6305s",
        "sim_evals": 29,
        "hardware_usage": "2s",
        "hardware_job_id": "d7stdlkt738s73ch525g",
    },
    {
        "rebalance_date": "2019-06-19",
        "sim_time": "0.6696s",
        "sim_evals": 32,
        "hardware_usage": "2s",
        "hardware_job_id": "d7ste57ljm6s73bbti40",
    },
    {
        "rebalance_date": "2019-06-24",
        "sim_time": "0.6180s",
        "sim_evals": 32,
        "hardware_usage": "2s",
        "hardware_job_id": "d7stedaudops73979bt0",
    },
    {
        "rebalance_date": "2020-03-04",
        "sim_time": "0.5712s",
        "sim_evals": 29,
        "hardware_usage": "2s",
        "hardware_job_id": "d7stelct738s73ch537g",
    },
    {
        "rebalance_date": "2026-04-08",
        "sim_time": "0.6017s",
        "sim_evals": 31,
        "hardware_usage": "2s",
        "hardware_job_id": "d7stfcsf3ras73b8gas0",
    },
]

QAOA_QUALITY_REFERENCE = [
    {
        "rebalance_scenario": "2019-05-13 (極端大跌)",
        "bf_energy": "-4.3768%",
        "qaoa_sim_gap": "22,955.37%",
        "qaoa_sim_violations": 1,
        "qaoa_hardware_gap": "3,198,720%",
        "qaoa_hardware_violations": 2,
    },
    {
        "rebalance_scenario": "2019-06-19 (極端大漲)",
        "bf_energy": "-0.6302%",
        "qaoa_sim_gap": "158,961.31%",
        "qaoa_sim_violations": 1,
        "qaoa_hardware_gap": "9,679,562%",
        "qaoa_hardware_violations": 2,
    },
    {
        "rebalance_scenario": "2019-06-24 (平穩日)",
        "bf_energy": "-2.1877%",
        "qaoa_sim_gap": "914,241.43%",
        "qaoa_sim_violations": 2,
        "qaoa_hardware_gap": "1,828,247%",
        "qaoa_hardware_violations": 1,
    },
    {
        "rebalance_scenario": "2020-03-04 (高波動)",
        "bf_energy": "-0.3990%",
        "qaoa_sim_gap": "75.87%",
        "qaoa_sim_violations": 0,
        "qaoa_hardware_gap": "20,300,909%",
        "qaoa_hardware_violations": 2,
    },
    {
        "rebalance_scenario": "2026-04-08 (事件衝擊)",
        "bf_energy": "0.6903%",
        "qaoa_sim_gap": "19.63%",
        "qaoa_sim_violations": 0,
        "qaoa_hardware_gap": "11,589,350%",
        "qaoa_hardware_violations": 2,
    },
]


def utc_now_text() -> str:
    """Return current UTC timestamp for SQLite storage."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def theme_boost(row: pd.Series, theme: str) -> float:
    """Small deterministic theme adjustment for solver objective scoring."""
    ticker = row["ticker"]
    role = str(row["role"])
    if theme == "AI 半導體":
        if ticker in {"NVDA", "000660.KS", "6857.T"}:
            return 0.030
        if "AI" in role or "HBM" in role:
            return 0.020
    if theme == "Chip 4 供應鏈":
        if ticker in {"ASML", "2330.TW", "8035.T", "005930.KS", "3711.TW"}:
            return 0.020
    if theme == "高波動防禦型":
        return max(0.0, (70 - float(row["risk_score"])) / 1000)
    if theme == "地緣政治風險避險型":
        if row["market"] in {"US", "JP", "KR"}:
            return 0.010
    if theme == "先進製程受惠型":
        if ticker in {"ASML", "2330.TW", "8035.T", "042700.KS"}:
            return 0.025
    return 0.0


def scenario_boost(row: pd.Series, scenario: str) -> float:
    """Small deterministic scenario adjustment for solver objective scoring."""
    risk_score = float(row["risk_score"])
    expected_return = float(row["expected_return"])
    if scenario in {"大跌日", "高波動日"}:
        return max(0.0, (65 - risk_score) / 1200)
    if scenario == "大漲日":
        return expected_return * 0.20
    if scenario == "事件衝擊日":
        return 0.012 if row["market"] in {"TW", "JP", "KR"} else 0.0
    return 0.0


def prepare_solver_universe(stock_df: pd.DataFrame, theme: str, scenario: str) -> pd.DataFrame:
    """Prepare numeric scores consumed by all solvers."""
    data = stock_df.copy()
    data["expected_return"] = pd.to_numeric(data["expected_return"], errors="coerce").fillna(0.0)
    data["risk_score"] = pd.to_numeric(data["risk_score"], errors="coerce").fillna(100.0)
    data["solver_score"] = data.apply(
        lambda row: float(row["expected_return"])
        - 0.0007 * float(row["risk_score"])
        + theme_boost(row, theme)
        + scenario_boost(row, scenario),
        axis=1,
    )
    return data.reset_index(drop=True)


def count_constraint_violations(
    selected_tickers: list[str],
    stock_df: pd.DataFrame,
    cardinality: int,
    market_target: dict[str, int],
) -> int:
    """Count cardinality and market allocation violations."""
    selected = stock_df[stock_df["ticker"].isin(selected_tickers)]
    market_counts = selected["market"].value_counts().to_dict()
    violations = abs(len(selected_tickers) - cardinality)
    for market, target in market_target.items():
        violations += abs(market_counts.get(market, 0) - target)
    return int(violations)


def portfolio_energy(
    selected_tickers: list[str],
    stock_df: pd.DataFrame,
    cardinality: int,
    market_target: dict[str, int],
) -> float:
    """Lower-is-better portfolio energy shared by all local solvers."""
    if not selected_tickers:
        return 9999.0
    selected = stock_df[stock_df["ticker"].isin(selected_tickers)]
    score_component = -float(selected["solver_score"].sum())
    avg_risk_penalty = float(selected["risk_score"].mean()) / 1000
    violations = count_constraint_violations(selected_tickers, stock_df, cardinality, market_target)
    constraint_penalty = 10.0 * violations
    return score_component + avg_risk_penalty + constraint_penalty


def build_solver_lookup(stock_df: pd.DataFrame) -> dict[str, Any]:
    """Build fast lookup maps for repeated solver energy evaluation."""
    return {
        "tickers": stock_df["ticker"].tolist(),
        "market_by_ticker": dict(zip(stock_df["ticker"], stock_df["market"])),
        "score_by_ticker": dict(zip(stock_df["ticker"], stock_df["solver_score"])),
        "risk_by_ticker": dict(zip(stock_df["ticker"], stock_df["risk_score"])),
    }


def count_constraint_violations_fast(
    selected_tickers: list[str],
    market_by_ticker: dict[str, str],
    cardinality: int,
    market_target: dict[str, int],
) -> int:
    """Fast cardinality and market allocation violation count."""
    market_counts: dict[str, int] = {}
    for ticker in selected_tickers:
        market = market_by_ticker.get(ticker)
        if market is not None:
            market_counts[market] = market_counts.get(market, 0) + 1
    violations = abs(len(selected_tickers) - cardinality)
    for market, target in market_target.items():
        violations += abs(market_counts.get(market, 0) - target)
    return int(violations)


def portfolio_energy_fast(
    selected_tickers: list[str],
    score_by_ticker: dict[str, float],
    risk_by_ticker: dict[str, float],
    market_by_ticker: dict[str, str],
    cardinality: int,
    market_target: dict[str, int],
) -> float:
    """Fast lower-is-better portfolio energy calculation."""
    if not selected_tickers:
        return 9999.0
    score_component = -sum(float(score_by_ticker[ticker]) for ticker in selected_tickers)
    avg_risk_penalty = (
        sum(float(risk_by_ticker[ticker]) for ticker in selected_tickers)
        / len(selected_tickers)
        / 1000
    )
    violations = count_constraint_violations_fast(
        selected_tickers,
        market_by_ticker,
        cardinality,
        market_target,
    )
    return score_component + avg_risk_penalty + 10.0 * violations


def solve_brute_force(
    stock_df: pd.DataFrame,
    cardinality: int,
    market_target: dict[str, int],
) -> dict[str, Any]:
    """Exact enumeration benchmark over all K-stock combinations."""
    start = time.perf_counter()
    lookup = build_solver_lookup(stock_df)
    tickers = lookup["tickers"]
    if cardinality < 0 or cardinality > len(tickers):
        return {
            "selected_tickers": [],
            "energy": None,
            "constraint_violations": cardinality,
            "runtime_sec": time.perf_counter() - start,
            "status": "Infeasible",
            "notes": "Cardinality is outside available universe size.",
        }

    best_tickers: list[str] = []
    best_energy: float | None = None
    best_violations = 9999

    for combo in itertools.combinations(tickers, cardinality):
        selected_tickers = list(combo)
        energy = portfolio_energy_fast(
            selected_tickers,
            lookup["score_by_ticker"],
            lookup["risk_by_ticker"],
            lookup["market_by_ticker"],
            cardinality,
            market_target,
        )
        violations = count_constraint_violations_fast(
            selected_tickers,
            lookup["market_by_ticker"],
            cardinality,
            market_target,
        )
        if best_energy is None or energy < best_energy:
            best_energy = energy
            best_tickers = selected_tickers
            best_violations = violations

    return {
        "selected_tickers": best_tickers,
        "energy": best_energy,
        "constraint_violations": best_violations,
        "runtime_sec": time.perf_counter() - start,
        "status": "Solved",
        "notes": "Exact enumeration benchmark over all K-stock combinations.",
    }


def random_k_selection(tickers: list[str], cardinality: int) -> list[str]:
    """Sample a K-stock selection."""
    if cardinality <= 0:
        return []
    if cardinality >= len(tickers):
        return tickers.copy()
    return random.sample(tickers, cardinality)


def neighbor_selection(current: list[str], tickers: list[str], cardinality: int) -> list[str]:
    """Create a neighboring selection by swapping one selected ticker."""
    if cardinality <= 0 or cardinality >= len(tickers):
        return current.copy()
    selected = set(current)
    unselected = [ticker for ticker in tickers if ticker not in selected]
    if not current or not unselected:
        return random_k_selection(tickers, cardinality)
    candidate = current.copy()
    remove_idx = random.randrange(len(candidate))
    candidate[remove_idx] = random.choice(unselected)
    return candidate


def solve_simulated_annealing(
    stock_df: pd.DataFrame,
    cardinality: int,
    market_target: dict[str, int],
    steps: int = 900,
    seed: int = 42,
) -> dict[str, Any]:
    """Run a lightweight local simulated annealing solver."""
    start = time.perf_counter()
    random.seed(seed)
    lookup = build_solver_lookup(stock_df)
    tickers = lookup["tickers"]
    if cardinality < 0 or cardinality > len(tickers):
        return {
            "selected_tickers": [],
            "energy": None,
            "constraint_violations": cardinality,
            "runtime_sec": time.perf_counter() - start,
            "status": "Infeasible",
            "notes": "Cardinality is outside available universe size.",
        }

    current = random_k_selection(tickers, cardinality)
    current_energy = portfolio_energy_fast(
        current,
        lookup["score_by_ticker"],
        lookup["risk_by_ticker"],
        lookup["market_by_ticker"],
        cardinality,
        market_target,
    )
    best = current.copy()
    best_energy = current_energy

    for step in range(steps):
        temperature = max(0.001, 1.0 * (1 - step / steps))
        candidate = neighbor_selection(current, tickers, cardinality)
        candidate_energy = portfolio_energy_fast(
            candidate,
            lookup["score_by_ticker"],
            lookup["risk_by_ticker"],
            lookup["market_by_ticker"],
            cardinality,
            market_target,
        )
        delta = candidate_energy - current_energy
        accept = delta < 0 or random.random() < pow(2.718281828, -delta / temperature)
        if accept:
            current = candidate
            current_energy = candidate_energy
        if current_energy < best_energy:
            best = current.copy()
            best_energy = current_energy

    return {
        "selected_tickers": best,
        "energy": best_energy,
        "constraint_violations": count_constraint_violations_fast(
            best,
            lookup["market_by_ticker"],
            cardinality,
            market_target,
        ),
        "runtime_sec": time.perf_counter() - start,
        "status": "Solved",
        "notes": f"Local simulated annealing heuristic, steps={steps}, seed={seed}.",
    }


def build_qaoa_qubo_model(
    stock_df: pd.DataFrame,
    cardinality: int,
    market_target: dict[str, int],
    penalty: float = 100.0,
) -> tuple[Any, list[str]]:
    """Build a Qiskit QuadraticProgram-to-QUBO model following the reference script."""
    from qiskit_optimization import QuadraticProgram
    from qiskit_optimization.converters import QuadraticProgramToQubo

    data = stock_df.copy()
    data["asset_order"] = data["ticker"].map(lambda ticker: ASSET_ORDER.index(ticker) if ticker in ASSET_ORDER else 999)
    data = data.sort_values("asset_order").drop(columns=["asset_order"]).reset_index(drop=True)
    assets = data["ticker"].tolist()

    qp = QuadraticProgram(name="ChipQ_QAOA")
    for asset in assets:
        qp.binary_var(name=asset)

    linear = {row["ticker"]: -0.5 * float(row["solver_score"]) for _, row in data.iterrows()}
    quadratic: dict[tuple[str, str], float] = {}
    for _, row in data.iterrows():
        ticker = row["ticker"]
        risk_variance_proxy = (float(row["risk_score"]) / 100.0) ** 2
        quadratic[(ticker, ticker)] = 0.5 * risk_variance_proxy / max(cardinality, 1)

    for dep, relies_on in [("NVDA", "2330.TW"), ("AMD", "2330.TW"), ("2330.TW", "ASML")]:
        if dep in linear and relies_on in assets:
            linear[dep] += 10.0
            quadratic[(dep, relies_on)] = quadratic.get((dep, relies_on), 0.0) - 10.0

    qp.minimize(linear=linear, quadratic=quadratic)
    qp.linear_constraint(linear={asset: 1 for asset in assets}, sense="==", rhs=cardinality, name="Cardinality")

    for market, target in market_target.items():
        market_assets = data[data["market"] == market]["ticker"].tolist()
        qp.linear_constraint(linear={ticker: 1 for ticker in market_assets}, sense="==", rhs=target, name=f"Market_{market}")

    return QuadraticProgramToQubo(penalty=penalty).convert(qp), assets


def solve_qaoa_simulator(
    stock_df: pd.DataFrame,
    cardinality: int,
    market_target: dict[str, int],
    reps: int = 1,
    maxiter: int = 20,
) -> dict[str, Any]:
    """Run a Qiskit Aer QAOA simulator against the full 15-asset QUBO model."""
    start = time.perf_counter()
    try:
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as Sampler
        from qiskit_algorithms import QAOA
        from qiskit_algorithms.optimizers import COBYLA
        from qiskit_optimization.algorithms import MinimumEigenOptimizer
    except ImportError as exc:
        return {
            "selected_tickers": [],
            "energy": None,
            "constraint_violations": None,
            "runtime_sec": None,
            "status": "Install required",
            "notes": f"Install requirements-quantum.txt to run the Aer-backed QAOA Simulator. Missing: {exc.name or exc}",
        }

    try:
        qubo, assets = build_qaoa_qubo_model(stock_df, cardinality, market_target)
        backend = AerSimulator(method="statevector")
        transpiler = generate_preset_pass_manager(optimization_level=1, backend=backend)
        qaoa = QAOA(
            sampler=Sampler(),
            optimizer=COBYLA(maxiter=maxiter),
            reps=reps,
            transpiler=transpiler,
        )
        result = MinimumEigenOptimizer(qaoa).solve(qubo)
        selected_tickers = [assets[idx] for idx, value in enumerate(result.x[: len(assets)]) if int(round(float(value))) == 1]
        energy = portfolio_energy(selected_tickers, stock_df, cardinality, market_target)
        violations = count_constraint_violations(selected_tickers, stock_df, cardinality, market_target)
        return {
            "selected_tickers": selected_tickers,
            "energy": energy,
            "constraint_violations": violations,
            "runtime_sec": time.perf_counter() - start,
            "status": "Solved",
            "notes": f"Aer-backed Qiskit QAOA simulator, reps={reps}, COBYLA maxiter={maxiter}, variables={qubo.get_num_vars()}.",
        }
    except Exception as exc:
        return {
            "selected_tickers": [],
            "energy": None,
            "constraint_violations": None,
            "runtime_sec": time.perf_counter() - start,
            "status": "Failed",
            "notes": f"QAOA simulator failed: {exc}",
        }


def solve_qaoa_hardware_reference_code(
    stock_df: pd.DataFrame,
    cardinality: int,
    market_target: dict[str, int],
    ibm_token: str,
    reps: int = 1,
    maxiter: int = 50,
) -> Any:
    """Reference implementation for IBM Quantum hardware execution.

    This is intentionally not called by the dashboard because real hardware jobs
    need a user-owned IBM token, queue handling, and explicit cost/time control.
    """
    from qiskit_algorithms import QAOA
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV1 as Sampler, Session
    from qiskit_optimization.algorithms import MinimumEigenOptimizer

    QiskitRuntimeService.save_account(
        channel="ibm_quantum",
        token=ibm_token,
        set_as_default=True,
        overwrite=True,
    )
    service = QiskitRuntimeService()
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=len(stock_df))
    qubo, _ = build_qaoa_qubo_model(stock_df, cardinality, market_target)
    with Session(service=service, backend=backend) as session:
        sampler = Sampler(session=session)
        optimizer = MinimumEigenOptimizer(QAOA(sampler=sampler, optimizer=COBYLA(maxiter=maxiter), reps=reps))
        return optimizer.solve(qubo)


def qaoa_simulator_select_to_run_solver() -> dict[str, Any]:
    """Avoid launching QAOA during Compare All unless the user explicitly selects it."""
    return {
        "selected_tickers": [],
        "energy": None,
        "constraint_violations": None,
        "runtime_sec": None,
        "status": "Select to run",
        "notes": "Select QAOA Simulator to execute the optional Qiskit QAOA program.",
    }


def qaoa_hardware_reference_solver() -> dict[str, Any]:
    """Represent IBM Quantum hardware as reference-only historical test data."""
    return {
        "selected_tickers": [],
        "energy": None,
        "constraint_violations": None,
        "runtime_sec": None,
        "status": "Reference only",
        "notes": "Historical IBM Quantum hardware reference is shown below; no live hardware job was submitted.",
    }


def get_qaoa_reference_tables() -> dict[str, list[dict[str, Any]]]:
    """Return historical QAOA simulator and IBM Quantum hardware reference tables."""
    return {
        "efficiency": QAOA_EFFICIENCY_REFERENCE,
        "quality": QAOA_QUALITY_REFERENCE,
    }


def optimality_gap(energy: float | None, benchmark_energy: float | None) -> float | None:
    """Compute percent gap against the exact brute-force benchmark."""
    if energy is None or benchmark_energy is None:
        return None
    denominator = abs(benchmark_energy) if abs(benchmark_energy) > 1e-12 else 1.0
    return max(0.0, (energy - benchmark_energy) / denominator * 100)


def mark_selected(rows: list[dict[str, Any]], selected_solver: str) -> list[dict[str, Any]]:
    """Add Selected column used by the dashboard."""
    for row in rows:
        if selected_solver == "Compare All":
            row["Selected"] = "Compare"
        else:
            row["Selected"] = "Yes" if row["Solver"] == selected_solver else "No"
    return rows


def persist_solver_rows(run_id: str, rows: list[dict[str, Any]]) -> None:
    """Persist solver comparison rows to SQLite."""
    created_at = utc_now_text()
    for row in rows:
        insert_solver_result(
            {
                "run_id": run_id,
                "solver": row["Solver"],
                "selected_tickers": json.dumps(row.get("Selected Tickers") or []),
                "energy": row.get("Energy"),
                "optimality_gap": row.get("Optimality Gap"),
                "constraint_violations": row.get("Constraint Violations"),
                "runtime_sec": row.get("Runtime Seconds"),
                "status": row.get("Status", "Unknown"),
                "notes": row.get("Notes"),
                "created_at": created_at,
            }
        )


def run_solver_comparison(
    selected_solver: str,
    stock_df: pd.DataFrame,
    theme: str,
    scenario: str,
    cardinality: int,
    market_target: dict[str, int],
) -> dict[str, Any]:
    """Run real local solver benchmarks and return dashboard-ready rows."""
    run_id = str(uuid.uuid4())
    solver_universe = prepare_solver_universe(stock_df, theme, scenario)

    brute = solve_brute_force(solver_universe, cardinality, market_target)
    sa = solve_simulated_annealing(solver_universe, cardinality, market_target)
    qaoa_sim = (
        solve_qaoa_simulator(solver_universe, cardinality, market_target)
        if selected_solver in {"Compare All", "QAOA Simulator"}
        else qaoa_simulator_select_to_run_solver()
    )
    qaoa_hw = qaoa_hardware_reference_solver()

    results = {
        "Brute Force": brute,
        "Simulated Annealing": sa,
        "QAOA Simulator": qaoa_sim,
        "QAOA Hardware": qaoa_hw,
    }
    benchmark_energy = brute["energy"]

    rows: list[dict[str, Any]] = []
    for solver_name in SOLVER_ORDER:
        result = results[solver_name]
        gap = optimality_gap(result["energy"], benchmark_energy)
        runtime_sec = result["runtime_sec"]
        rows.append(
            {
                "Solver": solver_name,
                "Optimality Gap": gap,
                "Constraint Violations": result["constraint_violations"],
                "Runtime": "N/A" if runtime_sec is None else f"{runtime_sec:.3f}s",
                "Runtime Seconds": runtime_sec,
                "Energy": result["energy"],
                "Status": result["status"],
                "Notes": result["notes"],
                "Selected Tickers": result["selected_tickers"],
            }
        )

    rows = mark_selected(rows, selected_solver)
    persist_solver_rows(run_id, rows)

    portfolio_solver = selected_solver if selected_solver in {"Brute Force", "Simulated Annealing"} else "Brute Force"
    selected_tickers = results[portfolio_solver]["selected_tickers"] or brute["selected_tickers"]
    return {
        "run_id": run_id,
        "rows": rows,
        "selected_tickers": selected_tickers,
    }


def create_solver_comparison(selected_solver: str) -> list[dict[str, Any]]:
    """Fallback display used only when the backend portfolio API is unavailable."""
    rows = [
        {
            "Solver": solver,
            "Optimality Gap": None,
            "Constraint Violations": None,
            "Runtime": "N/A",
            "Status": "Backend unavailable",
            "Notes": "Start FastAPI to run real solver benchmarks.",
            "Selected Tickers": [],
        }
        for solver in SOLVER_ORDER
    ]
    return mark_selected(rows, selected_solver)
