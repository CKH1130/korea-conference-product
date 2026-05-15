from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"

THEMES = ["AI 半導體", "Chip 4 供應鏈", "高波動防禦型", "地緣政治風險避險型", "先進製程受惠型"]
SCENARIOS = ["大跌日", "大漲日", "高波動日", "平穩日", "事件衝擊日"]
SOLVERS = ["Compare All", "Brute Force", "Simulated Annealing", "QAOA Simulator", "QAOA Hardware"]
DEFAULT_MARKET_TARGET = {"TW": 2, "US": 1, "JP": 1, "KR": 1}
PORTFOLIO_MODEL_SIGNAL = "bilstm_transformer"

THEME_LABELS = {
    "zh": {
        "AI 半導體": "AI 半導體",
        "Chip 4 供應鏈": "Chip 4 供應鏈",
        "高波動防禦型": "高波動防禦型",
        "地緣政治風險避險型": "地緣政治風險避險型",
        "先進製程受惠型": "先進製程受惠型",
    },
    "en": {
        "AI 半導體": "AI Semiconductors",
        "Chip 4 供應鏈": "Chip 4 Supply Chain",
        "高波動防禦型": "High-Volatility Defensive",
        "地緣政治風險避險型": "Geopolitical Risk Hedge",
        "先進製程受惠型": "Advanced Process Beneficiaries",
    },
}

SCENARIO_LABELS = {
    "zh": {
        "大跌日": "大跌日",
        "大漲日": "大漲日",
        "高波動日": "高波動日",
        "平穩日": "平穩日",
        "事件衝擊日": "事件衝擊日",
    },
    "en": {
        "大跌日": "Selloff Day",
        "大漲日": "Rally Day",
        "高波動日": "High-Volatility Day",
        "平穩日": "Stable Day",
        "事件衝擊日": "Event Shock Day",
    },
}

SOLVER_LABELS = {
    "zh": {
        "Compare All": "全部比較",
        "Brute Force": "暴力枚舉",
        "Simulated Annealing": "模擬退火",
        "QAOA Simulator": "QAOA 模擬器",
        "QAOA Hardware": "QAOA 量子硬體",
    },
    "en": {solver: solver for solver in SOLVERS},
}

T = {
    "zh": {
        "language": "語言",
        "title": "ChipQ Scenario ETF Builder",
        "subtitle": "QUBO-ready 主題式 ETF 多情境選股平台",
        "hero": "把半導體市場情境、供應鏈限制與投資目標，轉換成可量化、可求解、可解釋的主題式 ETF 配置平台。本系統整合半導體股價資料、跨市場配置限制、供應鏈依賴關係與市場情境，透過 QUBO-ready 架構產生主題式 ETF 組合，並比較 Brute Force、Simulated Annealing、QAOA Simulator 與 QAOA Hardware 的求解差異。",
        "top_panel": "上方控制區",
        "top_caption": "選擇主題、市場情境與求解器，並可更新 Yahoo Finance 最新可用價格。",
        "theme": "主題",
        "scenario": "市場情境",
        "solver": "求解器",
        "supply_toggle": "啟用供應鏈限制",
        "update_prices": "更新最新股價",
        "generate": "產生投資組合",
        "updating_prices": "正在透過 yfinance 更新最新股價...",
        "price_update_success": "最新股價更新完成：成功 {updated} 檔，失敗 {failed} 檔。",
        "failed_tickers": "更新失敗 ticker：{tickers}",
        "price_update_error": "股價更新失敗，請確認後端是否啟動或 yfinance 是否可連線。",
        "portfolio_success": "Portfolio generated successfully.",
        "portfolio_generating": "正在產生投資組合...",
        "qaoa_generating": "正在執行 QAOA 模擬器，這可能需要 30 秒以上...",
        "constraints_input": "動態限制輸入",
        "constraints_input_caption": "設定跨市場配置限制；K 會由 TW + US + JP + KR 自動計算。",
        "constraint_valid": "Constraint setting is valid.",
        "constraint_summary": "限制條件摘要",
        "constraint_summary_caption": "即時顯示目前使用者設定的 QUBO-ready 投資限制。",
        "cardinality": "持股數",
        "taiwan": "台灣",
        "us": "美國",
        "japan": "日本",
        "korea": "韓國",
        "price_status": "最新價格狀態",
        "price_status_caption": "最新價格由後端 yfinance 服務抓取後寫入 SQLite。",
        "not_updated": "尚未更新最新股價，請點擊更新最新股價。",
        "last_updated": "最後更新時間（台北）",
        "updated_count": "成功更新數",
        "failed_count": "失敗數",
        "recommended": "推薦投資組合",
        "recommended_caption": "後端依照模型 μ 訊號、最新價格資料與目前限制產生的半導體主題式 ETF 候選組合。",
        "portfolio_kpi": "投資組合 KPI",
        "portfolio_kpi_caption": "二元選股模型以等權重展示；預期報酬使用本次模型 μ。",
        "expected_return": "模型預期報酬",
        "risk_score": "風險分數",
        "constraint_status": "限制狀態",
        "supply_status": "供應鏈狀態",
        "solver_comparison": "求解器比較",
        "solver_caption": "目前選擇的求解器：{solver}。圖表仍顯示全部求解器，方便比較解品質、違規數與執行時間。",
        "qaoa_reference": "QAOA 模擬器與真機參考",
        "qaoa_reference_caption": "以下資料為歷史真機/模擬測試參考；不是本次 Dashboard 即時送出的 IBM Quantum job。",
        "qaoa_efficiency": "QAOA 模擬器與真機執行效率比較",
        "qaoa_quality": "QAOA 解品質明細展開表",
        "portfolio_visual": "投資組合模型訊號與配置",
        "portfolio_visual_caption": "檢查市場配置、選入股票的模型 μ 貢獻與供應鏈依賴網路。",
        "scenario_impact": "投資組合風險貢獻",
        "scenario_caption": "根據本次選入股票、等權重與 60 日 rolling covariance Σ 估計各股票對投組風險的貢獻。",
        "scenario_note": "這個情境設定會影響系統對波動、地緣政治、供應鏈風險、AI 需求動能與估值壓力的解讀。",
        "supply_check": "供應鏈檢查",
        "supply_caption": "檢查半導體主題 ETF 中最關鍵的依賴關係。",
        "supply_enabled": "Supply chain constraint is enabled. The system checks key dependency relationships before final portfolio output.",
        "supply_disabled": "Supply chain constraint is disabled. Portfolio output only considers market allocation and return-risk scores.",
        "ai_explanation": "AI 解釋",
        "ai_caption": "用中文白話解釋本次組合為什麼被選出。",
        "footer": "Model Note: This demo uses seeded stock metadata, latest available Yahoo Finance prices, real local Brute Force / Simulated Annealing benchmarks, and explicit QUBO-ready constraints.",
        "backend_down": "後端尚未啟動，Dashboard 目前使用本機 fallback 資料。",
        "portfolio_api_error": "portfolio/generate 呼叫失敗，請確認後端是否啟動。",
        "portfolio_api_timeout_hint": "如果你正在跑 QAOA，請稍等；第一次載入 Qiskit 可能較久。",
    },
    "en": {
        "language": "Language",
        "title": "ChipQ Scenario ETF Builder",
        "subtitle": "QUBO-ready Thematic ETF Multi-Scenario Portfolio Builder",
        "hero": "ChipQ converts semiconductor market scenarios, supply-chain constraints, and investment objectives into a quantifiable, solvable, and explainable thematic ETF portfolio workflow. The system combines semiconductor price data, cross-market allocation constraints, supply-chain dependencies, and scenario settings through a QUBO-ready architecture, then compares Brute Force, Simulated Annealing, QAOA Simulator, and QAOA Hardware solver paths.",
        "top_panel": "Top Control Panel",
        "top_caption": "Select the theme, market scenario, and solver, and update the latest available Yahoo Finance prices.",
        "theme": "Theme",
        "scenario": "Market Scenario",
        "solver": "Solver",
        "supply_toggle": "Enable supply-chain constraints",
        "update_prices": "Update Latest Prices",
        "generate": "Generate Portfolio",
        "updating_prices": "Updating latest prices with yfinance...",
        "price_update_success": "Latest prices updated: {updated} succeeded, {failed} failed.",
        "failed_tickers": "Failed tickers: {tickers}",
        "price_update_error": "Price update failed. Check whether the backend is running and yfinance is reachable.",
        "portfolio_success": "Portfolio generated successfully.",
        "portfolio_generating": "Generating portfolio...",
        "qaoa_generating": "Running QAOA Simulator. This may take more than 30 seconds...",
        "constraints_input": "Dynamic Constraint Input",
        "constraints_input_caption": "Set cross-market allocation constraints; K is calculated as TW + US + JP + KR.",
        "constraint_valid": "Constraint setting is valid.",
        "constraint_summary": "Constraint Summary",
        "constraint_summary_caption": "Live view of the current QUBO-ready investment constraints.",
        "cardinality": "Cardinality",
        "taiwan": "Taiwan",
        "us": "United States",
        "japan": "Japan",
        "korea": "Korea",
        "price_status": "Latest Price Status",
        "price_status_caption": "The backend fetches the latest available prices with yfinance and stores them in SQLite.",
        "not_updated": "Latest prices have not been updated yet. Click Update Latest Prices.",
        "last_updated": "Last Updated Time (Asia/Taipei)",
        "updated_count": "Updated Count",
        "failed_count": "Failed Count",
        "recommended": "Recommended Portfolio",
        "recommended_caption": "The backend generates a semiconductor thematic ETF basket using model μ signals, latest price data, and current constraints.",
        "portfolio_kpi": "Portfolio KPI",
        "portfolio_kpi_caption": "The binary selection model is displayed as an equal-weight portfolio; expected return uses the current model μ.",
        "expected_return": "Model Expected Return",
        "risk_score": "Risk Score",
        "constraint_status": "Constraint Status",
        "supply_status": "Supply Chain Status",
        "solver_comparison": "Solver Comparison",
        "solver_caption": "Selected solver: {solver}. The charts still show all solvers to compare solution quality, violations, and runtime.",
        "qaoa_reference": "QAOA Simulator and Hardware Reference",
        "qaoa_reference_caption": "These rows are historical simulator/hardware reference tests, not a live IBM Quantum job submitted by this dashboard.",
        "qaoa_efficiency": "QAOA Simulator vs Hardware Execution Reference",
        "qaoa_quality": "QAOA Solution Quality Reference",
        "portfolio_visual": "Portfolio Model Signals and Allocation",
        "portfolio_visual_caption": "Check market allocation, selected-stock model μ contribution, and the supply-chain dependency network.",
        "scenario_impact": "Portfolio Risk Contribution",
        "scenario_caption": "Estimate each selected stock's contribution to portfolio risk using equal weights and 60-day rolling covariance Σ.",
        "scenario_note": "This scenario affects how the system interprets volatility, geopolitical risk, supply-chain risk, AI demand momentum, and valuation pressure.",
        "supply_check": "Supply Chain Check",
        "supply_caption": "Review the key dependencies in the semiconductor thematic ETF workflow.",
        "supply_enabled": "Supply chain constraint is enabled. The system checks key dependency relationships before final portfolio output.",
        "supply_disabled": "Supply chain constraint is disabled. Portfolio output only considers market allocation and return-risk scores.",
        "ai_explanation": "AI Explanation",
        "ai_caption": "Plain-language explanation of why the current portfolio was selected.",
        "footer": "Model Note: This demo uses seeded stock metadata, latest available Yahoo Finance prices, real local Brute Force / Simulated Annealing benchmarks, and explicit QUBO-ready constraints.",
        "backend_down": "The backend is not running. The dashboard is using local fallback data.",
        "portfolio_api_error": "The portfolio/generate call failed. Check whether the backend is running.",
        "portfolio_api_timeout_hint": "If you are running QAOA, wait a bit; the first Qiskit load may take longer.",
    },
}

ROLE_EN = {
    "AI晶片 / IC設計": "AI chips / IC design",
    "高效能運算 / IC設計": "HPC / IC design",
    "行動通訊 / IC設計": "Mobile communications / IC design",
    "半導體關鍵設備": "Critical semiconductor equipment",
    "EUV設備": "EUV equipment",
    "晶圓代工": "Foundry",
    "IC設計": "IC design",
    "封裝測試": "Packaging and testing",
    "矽晶圓材料": "Silicon wafer materials",
    "半導體設備": "Semiconductor equipment",
    "測試設備": "Test equipment",
    "材料": "Materials",
    "記憶體 / 晶圓製造": "Memory / foundry manufacturing",
    "HBM記憶體": "HBM memory",
    "封裝設備": "Packaging equipment",
}

REASON_EN = {
    "AI 算力需求與 GPU 生態系優勢": "AI computing demand and GPU ecosystem leadership",
    "HPC 與 AI 加速器成長動能": "Growth momentum from HPC and AI accelerators",
    "通訊晶片與邊緣 AI 應用": "Communications chips and edge AI applications",
    "半導體設備資本支出受惠": "Beneficiary of semiconductor equipment capital expenditure",
    "先進製程 EUV 關鍵設備壟斷地位": "Dominant position in key EUV equipment for advanced nodes",
    "先進製程與全球晶圓代工核心": "Core advanced-node and global foundry exposure",
    "行動晶片與邊緣裝置需求": "Mobile chip and edge-device demand",
    "先進封裝與測試需求提升": "Rising demand for advanced packaging and testing",
    "矽晶圓材料供應鏈防禦性": "Defensive exposure in silicon wafer materials",
    "製程設備與日本半導體供應鏈關鍵角色": "Key role in process equipment and Japan's semiconductor supply chain",
    "AI/HPC 晶片測試需求增加": "Increasing AI/HPC chip testing demand",
    "矽晶圓與材料端防禦性": "Defensive wafer and materials exposure",
    "記憶體與晶圓製造雙重布局": "Dual exposure to memory and foundry manufacturing",
    "HBM 記憶體受惠 AI 伺服器需求": "HBM memory beneficiary of AI server demand",
    "TC Bonder 與先進封裝設備受惠": "Beneficiary of TC bonders and advanced packaging equipment",
}

STATUS_ZH = {
    "Solved": "已求解",
    "Not configured": "未設定",
    "Install required": "需安裝套件",
    "Reference only": "僅供參考",
    "Select to run": "選取後執行",
    "Timed out": "逾時",
    "Failed": "執行失敗",
    "Backend unavailable": "後端未啟動",
    "Infeasible": "不可行",
    "Pass": "通過",
    "Warning": "警告",
    "Checked": "已檢查",
    "Disabled": "已停用",
    "Review": "需審查",
    "Compare": "比較",
    "Yes": "是",
    "No": "否",
}


def t(lang: str, key: str) -> str:
    """Translate a UI key."""
    return T[lang][key]


def format_percent(value: float) -> str:
    """Convert decimal return values into a display percentage."""
    return f"{value * 100:.1f}%"


def format_taipei_time(value: str | None) -> str:
    """Display UTC timestamps from SQLite in Asia/Taipei time."""
    if not value or value == "None" or pd.isna(value):
        return "N/A"
    try:
        dt = datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return dt.astimezone(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(value)


def localize_stock_text(df: pd.DataFrame, lang: str) -> pd.DataFrame:
    """Translate stock role and selected reason for English mode."""
    result = df.copy()
    if lang == "en":
        if "role" in result.columns:
            result["role"] = result["role"].map(lambda value: ROLE_EN.get(value, value))
        if "selected_reason" in result.columns:
            result["selected_reason"] = result["selected_reason"].map(lambda value: REASON_EN.get(value, value))
    return result


def localize_table_columns(df: pd.DataFrame, lang: str) -> pd.DataFrame:
    """Translate common table column headers."""
    labels = {
        "zh": {
            "ticker": "股票代號",
            "name": "公司名稱",
            "market": "市場",
            "role": "供應鏈角色",
            "latest_price": "最新價格",
            "latest_price_display": "最新價格",
            "currency": "幣別",
            "price_date": "價格日期",
            "expected_return_pct": "模型 μ",
            "risk_score": "風險分數",
            "selected_reason": "選入原因",
            "Solver": "求解器",
            "Optimality Gap": "最佳化落差",
            "Constraint Violations": "限制違規數",
            "Runtime": "執行時間",
            "Status": "狀態",
            "Notes": "備註",
            "Selected": "目前選擇",
        },
        "en": {
            "ticker": "Ticker",
            "name": "Company",
            "market": "Market",
            "role": "Supply-Chain Role",
            "latest_price": "Latest Price",
            "latest_price_display": "Latest Price",
            "currency": "Currency",
            "price_date": "Price Date",
            "expected_return_pct": "Model μ",
            "risk_score": "Risk Score",
            "selected_reason": "Selection Rationale",
            "Solver": "Solver",
            "Optimality Gap": "Optimality Gap",
            "Constraint Violations": "Constraint Violations",
            "Runtime": "Runtime",
            "Status": "Status",
            "Notes": "Notes",
            "Selected": "Selected",
        },
    }
    return df.rename(columns=labels[lang])


def create_fallback_stock_data() -> pd.DataFrame:
    """Create fallback mock data when the backend is unavailable."""
    rows = [
        ("NVDA", "NVIDIA", "US", "AI晶片 / IC設計", 0.125, 82, "AI 算力需求與 GPU 生態系優勢"),
        ("AMD", "AMD", "US", "高效能運算 / IC設計", 0.095, 76, "HPC 與 AI 加速器成長動能"),
        ("QCOM", "Qualcomm", "US", "行動通訊 / IC設計", 0.065, 58, "通訊晶片與邊緣 AI 應用"),
        ("AMAT", "Applied Materials", "US", "半導體關鍵設備", 0.072, 62, "半導體設備資本支出受惠"),
        ("ASML", "ASML", "US", "EUV設備", 0.080, 55, "先進製程 EUV 關鍵設備壟斷地位"),
        ("2330.TW", "TSMC", "TW", "晶圓代工", 0.088, 60, "先進製程與全球晶圓代工核心"),
        ("2454.TW", "MediaTek", "TW", "IC設計", 0.070, 57, "行動晶片與邊緣裝置需求"),
        ("3711.TW", "ASE", "TW", "封裝測試", 0.058, 48, "先進封裝與測試需求提升"),
        ("6488.TWO", "GlobalWafers", "TW", "矽晶圓材料", 0.052, 42, "矽晶圓材料供應鏈防禦性"),
        ("8035.T", "Tokyo Electron", "JP", "半導體設備", 0.074, 59, "製程設備與日本半導體供應鏈關鍵角色"),
        ("6857.T", "Advantest", "JP", "測試設備", 0.078, 64, "AI/HPC 晶片測試需求增加"),
        ("4063.T", "Shin-Etsu", "JP", "材料", 0.050, 38, "矽晶圓與材料端防禦性"),
        ("005930.KS", "Samsung Electronics", "KR", "記憶體 / 晶圓製造", 0.064, 54, "記憶體與晶圓製造雙重布局"),
        ("000660.KS", "SK Hynix", "KR", "HBM記憶體", 0.102, 73, "HBM 記憶體受惠 AI 伺服器需求"),
        ("042700.KS", "Hanmi Semiconductor", "KR", "封裝設備", 0.086, 68, "TC Bonder 與先進封裝設備受惠"),
    ]
    df = pd.DataFrame(
        rows,
        columns=["ticker", "name", "market", "role", "expected_return", "risk_score", "selected_reason"],
    )
    df["latest_price"] = None
    df["price_date"] = None
    df["currency"] = None
    df["updated_at"] = None
    return df


def api_get(path: str, timeout: int = 10) -> Any:
    """Call a backend GET endpoint."""
    response = requests.get(f"{API_BASE_URL}{path}", timeout=timeout)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict | None = None, timeout: int = 30) -> Any:
    """Call a backend POST endpoint."""
    response = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def load_latest_prices(lang: str) -> tuple[pd.DataFrame, str | None]:
    """Load stocks plus latest prices from the backend."""
    try:
        data = api_get("/market/latest-prices")
        return pd.DataFrame(data), None
    except requests.RequestException:
        return create_fallback_stock_data(), t(lang, "backend_down")


def generate_portfolio_from_backend(payload: dict, lang: str) -> tuple[dict | None, str | None]:
    """Request portfolio generation from FastAPI."""
    timeout = 180 if payload.get("solver") in {"Compare All", "QAOA Simulator"} else 30
    try:
        return api_post("/portfolio/generate", payload=payload, timeout=timeout), None
    except requests.RequestException:
        return None, t(lang, "portfolio_api_error")


def load_qaoa_reference() -> dict | None:
    """Load QAOA simulator and hardware reference tables from the backend."""
    try:
        return api_get("/solver/qaoa-reference")
    except requests.RequestException:
        return None


def get_recommended_portfolio(theme: str, scenario: str, data: pd.DataFrame, market_target: dict[str, int]) -> pd.DataFrame:
    """Fallback rule-based portfolio selection if backend is unavailable."""
    theme_map = {
        "AI 半導體": ["NVDA", "2330.TW", "2454.TW", "6857.T", "000660.KS"],
        "Chip 4 供應鏈": ["ASML", "2330.TW", "3711.TW", "8035.T", "005930.KS"],
        "高波動防禦型": ["ASML", "2330.TW", "6488.TWO", "4063.T", "005930.KS"],
        "地緣政治風險避險型": ["AMAT", "2330.TW", "3711.TW", "4063.T", "005930.KS"],
        "先進製程受惠型": ["ASML", "2330.TW", "2454.TW", "8035.T", "042700.KS"],
    }
    tickers = theme_map[theme]
    if scenario == "事件衝擊日":
        tickers = ["NVDA", "2330.TW", "3711.TW", "8035.T", "000660.KS"]
    ranked_tickers = tickers + [
        ticker for ticker in data.sort_values("expected_return", ascending=False)["ticker"].tolist() if ticker not in tickers
    ]
    selected_tickers: list[str] = []
    for market, target in market_target.items():
        market_candidates = data[data["market"] == market]["ticker"].tolist()
        selected_tickers.extend([ticker for ticker in ranked_tickers if ticker in market_candidates][:target])
    portfolio = data[data["ticker"].isin(selected_tickers)].copy()
    if portfolio.empty:
        return portfolio
    portfolio["order"] = portfolio["ticker"].apply(selected_tickers.index)
    return portfolio.sort_values("order").drop(columns=["order"])


def create_solver_comparison(selected_solver: str, lang: str) -> pd.DataFrame:
    """Fallback solver table when backend benchmark API is unavailable."""
    df = pd.DataFrame(
        [
            {
                "Solver": solver,
                "Optimality Gap": None,
                "Constraint Violations": None,
                "Runtime": "N/A",
                "Status": "Backend unavailable",
                "Notes": "Start FastAPI to run real solver benchmarks.",
                "Selected": "Compare" if selected_solver == "Compare All" else "No",
            }
            for solver in SOLVERS[1:]
        ]
    )
    if selected_solver != "Compare All":
        df.loc[df["Solver"] == selected_solver, "Selected"] = "Yes"
    return localize_solver_df(df, lang)


def compute_portfolio_metrics(portfolio_df: pd.DataFrame, cardinality: int, market_target: dict[str, int], supply_chain_enabled: bool) -> dict:
    """Fallback portfolio metrics if backend is unavailable."""
    market_counts = portfolio_df["market"].value_counts().to_dict() if not portfolio_df.empty else {}
    constraint_pass = len(portfolio_df) == cardinality and all(
        market_counts.get(market, 0) == target for market, target in market_target.items()
    )
    tickers = set(portfolio_df["ticker"]) if not portfolio_df.empty else set()
    supply_chain_checked = "2330.TW" in tickers and bool(tickers.intersection({"NVDA", "AMD", "ASML", "8035.T"}))
    return {
        "expected_return": 0.0 if portfolio_df.empty else float(portfolio_df["expected_return"].mean()),
        "risk_score": 0.0 if portfolio_df.empty else float(portfolio_df["risk_score"].mean()),
        "constraint_status": "Pass" if constraint_pass else "Warning",
        "supply_chain_status": "Disabled" if not supply_chain_enabled else "Checked" if supply_chain_checked else "Review",
    }


def add_display_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add display-oriented columns for tables and chart hovers."""
    result = df.copy()
    if "expected_return" in result.columns:
        result["expected_return_pct"] = result["expected_return"].apply(format_percent)
    if "latest_price" in result.columns:
        result["latest_price_display"] = result.apply(
            lambda row: "N/A" if pd.isna(row.get("latest_price")) else f"{row.get('latest_price'):,.2f}",
            axis=1,
        )
    return result


def localize_solver_df(df: pd.DataFrame, lang: str) -> pd.DataFrame:
    """Translate solver table values for display."""
    result = df.copy()
    if "Solver" in result.columns:
        result["Solver"] = result["Solver"].map(lambda value: SOLVER_LABELS[lang].get(value, value))
    if lang == "zh":
        for col in ["Status", "Selected"]:
            if col in result.columns:
                result[col] = result[col].map(lambda value: STATUS_ZH.get(value, value))
        if "Notes" in result.columns:
            def translate_note(value: Any) -> Any:
                if isinstance(value, str) and value.startswith("Install requirements-quantum.txt"):
                    return "請安裝 requirements-quantum.txt 以執行 Qiskit QAOA 模擬器。"
                if isinstance(value, str) and value.startswith("Qiskit QAOA simulator"):
                    return value.replace("Qiskit QAOA simulator", "Qiskit QAOA 模擬器").replace("COBYLA maxiter", "COBYLA 最大迭代")
                if isinstance(value, str) and value.startswith("QAOA simulator failed"):
                    return value.replace("QAOA simulator failed", "QAOA 模擬器執行失敗")
                if isinstance(value, str) and value.startswith("QAOA simulator exceeded"):
                    return "QAOA 模擬器超過時間上限；可參考下方 QAOA 真機/模擬測試表，或縮小候選池後再跑。"
                if isinstance(value, str) and value.startswith("QAOA simulator process returned no result"):
                    return "QAOA 模擬器子程序沒有回傳結果。"
                return {
                    "Exact enumeration benchmark over all K-stock combinations.": "完整枚舉所有 K 檔組合的精確基準。",
                    "Local simulated annealing heuristic, steps=900, seed=42.": "本機模擬退火啟發式求解，steps=900，seed=42。",
                    "Select QAOA Simulator to execute the optional Qiskit QAOA program.": "選擇 QAOA 模擬器後，系統才會執行選配的 Qiskit QAOA 程式。",
                    "Historical IBM Quantum hardware reference is shown below; no live hardware job was submitted.": "下方顯示歷史 IBM Quantum 真機參考資料；本次沒有送出即時真機 job。",
                    "Start FastAPI to run real solver benchmarks.": "請啟動 FastAPI 以執行真實求解器比較。",
                }.get(value, value)

            result["Notes"] = result["Notes"].map(translate_note)
    return result


def localize_qaoa_efficiency(rows: list[dict], lang: str) -> pd.DataFrame:
    """Localize QAOA execution reference rows."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    columns = {
        "zh": {
            "rebalance_date": "調倉日",
            "sim_time": "Sim Time（模擬耗時）",
            "sim_evals": "Sim Evals（評估次數）",
            "hardware_usage": "HW Usage（真機實際耗時）",
            "hardware_job_id": "HW Job ID（真機任務代碼）",
        },
        "en": {
            "rebalance_date": "Rebalance Date",
            "sim_time": "Simulator Time",
            "sim_evals": "Simulator Evaluations",
            "hardware_usage": "Hardware Usage",
            "hardware_job_id": "Hardware Job ID",
        },
    }
    return df.rename(columns=columns[lang])


def localize_qaoa_quality(rows: list[dict], lang: str) -> pd.DataFrame:
    """Localize QAOA solution-quality reference rows."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if lang == "en":
        scenario_map = {
            "2019-05-13 (極端大跌)": "2019-05-13 (Extreme Selloff)",
            "2019-06-19 (極端大漲)": "2019-06-19 (Extreme Rally)",
            "2019-06-24 (平穩日)": "2019-06-24 (Stable Day)",
            "2020-03-04 (高波動)": "2020-03-04 (High Volatility)",
            "2026-04-08 (事件衝擊)": "2026-04-08 (Event Shock)",
        }
        df["rebalance_scenario"] = df["rebalance_scenario"].map(lambda value: scenario_map.get(value, value))
    columns = {
        "zh": {
            "rebalance_scenario": "調倉日（市場情境）",
            "bf_energy": "BF 基準能量",
            "qaoa_sim_gap": "QAOA 模擬 GAP",
            "qaoa_sim_violations": "QAOA 模擬違規",
            "qaoa_hardware_gap": "QAOA 真機 GAP",
            "qaoa_hardware_violations": "QAOA 真機違規",
        },
        "en": {
            "rebalance_scenario": "Rebalance Date (Scenario)",
            "bf_energy": "BF Benchmark Energy",
            "qaoa_sim_gap": "QAOA Simulator Gap",
            "qaoa_sim_violations": "QAOA Simulator Violations",
            "qaoa_hardware_gap": "QAOA Hardware Gap",
            "qaoa_hardware_violations": "QAOA Hardware Violations",
        },
    }
    return df.rename(columns=columns[lang])


def localize_status(value: str, lang: str) -> str:
    """Translate status labels."""
    return STATUS_ZH.get(value, value) if lang == "zh" else value


def plot_portfolio_weight(portfolio_df: pd.DataFrame, lang: str) -> go.Figure:
    """Plot equal-weight portfolio allocation as a donut chart."""
    weight = 100 / len(portfolio_df) if len(portfolio_df) else 0
    fig = px.pie(
        portfolio_df,
        names="ticker",
        values=[weight] * len(portfolio_df),
        hole=0.58,
        title="投資組合權重" if lang == "zh" else "Portfolio Weight",
    )
    fig.update_traces(textinfo="label+percent", marker_line_width=1)
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=55, b=10), showlegend=False)
    return fig


def plot_solver_gap(solver_df: pd.DataFrame, lang: str) -> go.Figure:
    """Plot solver optimality gap comparison."""
    plot_df = localize_solver_df(solver_df.dropna(subset=["Optimality Gap"]).copy(), lang)
    if plot_df.empty:
        plot_df = pd.DataFrame(
            [{"Solver": "沒有已設定求解器" if lang == "zh" else "No configured solver", "Optimality Gap": 0, "Selected": "N/A"}]
        )
    fig = px.bar(
        plot_df,
        x="Solver",
        y="Optimality Gap",
        color="Selected",
        text="Optimality Gap",
        title="求解器最佳化落差" if lang == "zh" else "Solver Optimality Gap",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(height=360, yaxis_title="最佳化落差 (%)" if lang == "zh" else "Optimality Gap (%)", margin=dict(t=55, b=10))
    return fig


def plot_solver_violations(solver_df: pd.DataFrame, lang: str) -> go.Figure:
    """Plot solver constraint violation counts."""
    plot_df = localize_solver_df(solver_df.dropna(subset=["Constraint Violations"]).copy(), lang)
    if plot_df.empty:
        plot_df = pd.DataFrame(
            [{"Solver": "沒有已設定求解器" if lang == "zh" else "No configured solver", "Constraint Violations": 0, "Selected": "N/A"}]
        )
    fig = px.bar(
        plot_df,
        x="Solver",
        y="Constraint Violations",
        color="Selected",
        text="Constraint Violations",
        title="限制違規數" if lang == "zh" else "Constraint Violations",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=360, yaxis_title="違規數" if lang == "zh" else "Violation Count", margin=dict(t=55, b=10))
    return fig


def plot_market_allocation(portfolio_df: pd.DataFrame, market_target: dict[str, int], lang: str) -> go.Figure:
    """Plot target vs actual market allocation."""
    actual = portfolio_df["market"].value_counts().to_dict() if not portfolio_df.empty else {}
    rows = []
    for market, target in market_target.items():
        rows.append({"Market": market, "Type": "目標" if lang == "zh" else "Target", "Count": target})
        rows.append({"Market": market, "Type": "實際" if lang == "zh" else "Actual", "Count": actual.get(market, 0)})
    fig = px.bar(
        pd.DataFrame(rows),
        x="Market",
        y="Count",
        color="Type",
        barmode="group",
        text="Count",
        title="市場配置：目標 vs 實際" if lang == "zh" else "Market Allocation: Target vs Actual",
    )
    fig.update_layout(height=360, margin=dict(t=55, b=10), yaxis=dict(dtick=1), yaxis_title="檔數" if lang == "zh" else "Count")
    return fig


def selection_color_map(lang: str) -> dict[str, str]:
    """Use identical selected/candidate colors across portfolio charts."""
    selected_label = "已選入" if lang == "zh" else "Selected"
    candidate_label = "候選" if lang == "zh" else "Candidate"
    return {
        selected_label: "#0f6fc6",
        candidate_label: "#86c8f5",
    }


def plot_risk_return(stock_df: pd.DataFrame, portfolio_df: pd.DataFrame, lang: str) -> go.Figure:
    """Plot candidate and selected stocks on a risk-return map."""
    selected_label = "已選入" if lang == "zh" else "Selected"
    candidate_label = "候選" if lang == "zh" else "Candidate"
    selected = set(portfolio_df["ticker"]) if not portfolio_df.empty else set()
    scatter_df = localize_stock_text(add_display_columns(stock_df), lang)
    scatter_df["selected"] = scatter_df["ticker"].apply(
        lambda ticker: selected_label if ticker in selected else candidate_label
    )
    scatter_df["marker_size"] = scatter_df["selected"].map({selected_label: 18, candidate_label: 9})
    fig = px.scatter(
        scatter_df,
        x="risk_score",
        y="expected_return",
        color="selected",
        color_discrete_map=selection_color_map(lang),
        category_orders={"selected": [selected_label, candidate_label]},
        size="marker_size",
        text="ticker",
        hover_data=["ticker", "name", "market", "role", "expected_return_pct", "risk_score", "latest_price_display", "price_date", "currency"],
        title="風險報酬圖" if lang == "zh" else "Risk-Return Map",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(
        height=360,
        margin=dict(t=55, b=10),
        xaxis_title="風險分數" if lang == "zh" else "Risk Score",
        yaxis_title="預期報酬" if lang == "zh" else "Expected Return",
        yaxis_tickformat=".0%",
        legend_title_text="狀態" if lang == "zh" else "Status",
    )
    return fig


def build_portfolio_signal_frame(model_signal_df: pd.DataFrame, portfolio_df: pd.DataFrame) -> pd.DataFrame:
    """Build selected-portfolio rows with equal weights and model signal contribution."""
    if model_signal_df.empty or portfolio_df.empty:
        return pd.DataFrame()

    selected_tickers = portfolio_df["ticker"].dropna().tolist()
    data = model_signal_df[model_signal_df["ticker"].isin(selected_tickers)].copy()
    if data.empty:
        return data

    data["order"] = data["ticker"].apply(selected_tickers.index)
    data = data.sort_values("order").drop(columns=["order"])
    data["model_predicted_return"] = pd.to_numeric(
        data["model_predicted_return"],
        errors="coerce",
    ).fillna(0.0)
    data["weight"] = 1 / len(data)
    data["expected_return_contribution"] = data["weight"] * data["model_predicted_return"]
    data["weight_pct"] = data["weight"].map(lambda value: f"{value * 100:.1f}%")
    data["model_mu_pct"] = data["model_predicted_return"].map(lambda value: f"{value * 100:.2f}%")
    data["contribution_pct"] = data["expected_return_contribution"].map(lambda value: f"{value * 100:.2f}%")
    return data


def compute_portfolio_signal_summary(portfolio_signal_df: pd.DataFrame) -> dict[str, float | int]:
    """Summarize equal-weight portfolio metrics from model μ."""
    if portfolio_signal_df.empty:
        return {
            "portfolio_expected_return": 0.0,
            "average_mu": 0.0,
            "positive_count": 0,
            "selected_count": 0,
        }
    return {
        "portfolio_expected_return": float(portfolio_signal_df["expected_return_contribution"].sum()),
        "average_mu": float(portfolio_signal_df["model_predicted_return"].mean()),
        "positive_count": int((portfolio_signal_df["model_predicted_return"] > 0).sum()),
        "selected_count": int(len(portfolio_signal_df)),
    }


def plot_portfolio_signal_contribution(portfolio_signal_df: pd.DataFrame, lang: str) -> go.Figure:
    """Plot selected stocks' equal-weight contribution to model expected return."""
    plot_df = portfolio_signal_df.copy()
    if plot_df.empty:
        plot_df = pd.DataFrame(
            [
                {
                    "ticker": "N/A",
                    "expected_return_contribution": 0.0,
                    "model_predicted_return": 0.0,
                    "weight_pct": "0.0%",
                    "model_signal_source": "N/A",
                }
            ]
        )
    plot_df["signal_direction"] = plot_df["expected_return_contribution"].apply(
        lambda value: "正貢獻" if (lang == "zh" and value >= 0) else "負貢獻" if lang == "zh" else "Positive" if value >= 0 else "Negative"
    )
    color_map = {
        "正貢獻": "#0f6fc6",
        "負貢獻": "#d55e5e",
        "Positive": "#0f6fc6",
        "Negative": "#d55e5e",
    }
    fig = px.bar(
        plot_df,
        x="ticker",
        y="expected_return_contribution",
        color="signal_direction",
        color_discrete_map=color_map,
        text="expected_return_contribution",
        hover_data=["ticker", "model_predicted_return", "weight_pct", "model_signal_source"],
        title="模型訊號貢獻（選入股票，等權重）" if lang == "zh" else "Model Signal Contribution (Selected, Equal Weight)",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#7f8ea3", line_width=1)
    fig.update_traces(texttemplate="%{text:.2%}", textposition="outside")
    fig.update_layout(
        height=360,
        margin=dict(t=55, b=10),
        yaxis_title="對投組預期報酬的貢獻" if lang == "zh" else "Contribution to Portfolio Expected Return",
        yaxis_tickformat=".2%",
        xaxis_title="股票代號" if lang == "zh" else "Ticker",
        showlegend=False,
    )
    return fig


def plot_model_signal(model_signal_df: pd.DataFrame, lang: str) -> go.Figure:
    """Plot short-horizon model μ separately from the display risk-return map."""
    selected_label = "已選入" if lang == "zh" else "Selected"
    candidate_label = "候選" if lang == "zh" else "Candidate"
    if model_signal_df.empty or "model_predicted_return" not in model_signal_df.columns:
        model_signal_df = pd.DataFrame(
            [
                {
                    "ticker": "N/A",
                    "name": "N/A",
                    "market": "N/A",
                    "model_predicted_return": 0.0,
                    "model_signal_source": "N/A",
                    "selected": False,
                }
            ]
        )

    plot_df = model_signal_df.copy()
    plot_df["model_predicted_return"] = pd.to_numeric(
        plot_df["model_predicted_return"],
        errors="coerce",
    ).fillna(0.0)
    plot_df["selected_label"] = plot_df["selected"].map(
        {
            True: selected_label,
            False: candidate_label,
        }
    )
    plot_df["source_label"] = plot_df["model_signal_source"].fillna("seeded_baseline")

    fig = px.bar(
        plot_df.sort_values("model_predicted_return", ascending=False),
        x="ticker",
        y="model_predicted_return",
        color="selected_label",
        color_discrete_map=selection_color_map(lang),
        category_orders={"selected_label": [selected_label, candidate_label]},
        text="model_predicted_return",
        hover_data=["ticker", "name", "market", "source_label"],
        title=(
            "短期模型訊號 μ（戰術預測，不是長期報酬定位）"
            if lang == "zh"
            else "Short-Horizon Model Signal μ (Tactical, Not Long-Term Positioning)"
        ),
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#7f8ea3", line_width=1)
    fig.update_traces(texttemplate="%{text:.2%}", textposition="outside")
    fig.update_layout(
        height=360,
        margin=dict(t=55, b=10),
        yaxis_title="短期預測報酬 μ" if lang == "zh" else "Short-Horizon Predicted Return μ",
        yaxis_tickformat=".2%",
        xaxis_title="股票代號" if lang == "zh" else "Ticker",
        legend_title_text="狀態" if lang == "zh" else "Status",
    )
    return fig


def plot_supply_chain_network(lang: str) -> go.Figure:
    """Plot a simple semiconductor dependency network."""
    nodes = {"NVDA": (0, 1), "AMD": (0, -1), "TSMC": (1, 0), "ASML": (2, 0)}
    edges = [("NVDA", "TSMC"), ("AMD", "TSMC"), ("TSMC", "ASML")]
    edge_x, edge_y = [], []
    for start, end in edges:
        edge_x.extend([nodes[start][0], nodes[end][0], None])
        edge_y.extend([nodes[start][1], nodes[end][1], None])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=2, color="#7f8ea3"), hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=[value[0] for value in nodes.values()],
            y=[value[1] for value in nodes.values()],
            mode="markers+text",
            text=list(nodes.keys()),
            textposition="bottom center",
            marker=dict(size=28, color="#2f6fed", line=dict(width=2, color="white")),
            hovertext=list(nodes.keys()),
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title="供應鏈依賴網路" if lang == "zh" else "Supply Chain Dependency Network",
        height=360,
        showlegend=False,
        margin=dict(l=10, r=10, t=55, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="white",
    )
    return fig


def get_scenario_scores(scenario: str) -> dict[str, int]:
    """Return mock scenario risk factor scores."""
    return {
        "大跌日": [90, 70, 65, 45, 80],
        "大漲日": [60, 40, 45, 85, 70],
        "高波動日": [95, 65, 75, 60, 75],
        "平穩日": [30, 35, 40, 60, 45],
        "事件衝擊日": [85, 90, 85, 70, 65],
    }[scenario]


def plot_scenario_radar(scenario: str, lang: str) -> go.Figure:
    """Plot scenario risk scores as a radar chart."""
    categories = (
        ["市場波動", "地緣政治風險", "供應鏈風險", "AI 需求動能", "估值壓力"]
        if lang == "zh"
        else ["Market Volatility", "Geopolitical Risk", "Supply Chain Risk", "AI Demand Momentum", "Valuation Pressure"]
    )
    values = get_scenario_scores(scenario)
    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=SCENARIO_LABELS[lang][scenario],
                line_color="#2f6fed",
            )
        ]
    )
    fig.update_layout(
        title="情境風險雷達圖" if lang == "zh" else "Scenario Risk Radar",
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        height=430,
        margin=dict(l=40, r=40, t=55, b=30),
        showlegend=False,
    )
    return fig


def risk_source_label(source: str | None, rolling_window: Any, lang: str) -> str:
    """Localize the risk contribution data source."""
    if source == "rolling_covariance_60d":
        window = int(rolling_window) if pd.notna(rolling_window) else 60
        return f"{window} 日 rolling covariance Σ" if lang == "zh" else f"{window}-day rolling covariance Σ"
    if source == "risk_score_fallback":
        return "風險分數 fallback" if lang == "zh" else "Risk-score fallback"
    return "N/A"


def build_fallback_risk_contribution_frame(portfolio_df: pd.DataFrame) -> pd.DataFrame:
    """Build a local risk-score fallback when backend covariance data is absent."""
    if portfolio_df.empty:
        return pd.DataFrame()

    result = portfolio_df.copy()
    selected_count = len(result)
    if selected_count == 0:
        return pd.DataFrame()

    result["weight"] = 1 / selected_count
    risk_scores = pd.to_numeric(result.get("risk_score"), errors="coerce").fillna(0.0)
    weighted_scores = risk_scores * result["weight"]
    total = float(weighted_scores.sum())
    if total <= 0:
        result["risk_contribution_pct"] = 1 / selected_count
        result["risk_contribution"] = result["risk_contribution_pct"]
    else:
        result["risk_contribution_pct"] = weighted_scores / total
        result["risk_contribution"] = weighted_scores
    result["marginal_risk"] = risk_scores
    result["portfolio_variance"] = None
    result["annualized_volatility"] = None
    result["risk_source"] = "risk_score_fallback"
    result["rolling_window"] = None
    return result


def prepare_risk_contribution_frame(risk_df: pd.DataFrame, portfolio_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize backend risk contribution rows for plotting and summaries."""
    result = risk_df.copy()
    if result.empty or "risk_contribution_pct" not in result.columns:
        result = build_fallback_risk_contribution_frame(portfolio_df)
    if result.empty:
        return result

    for column in ["weight", "risk_contribution", "risk_contribution_pct", "marginal_risk", "portfolio_variance", "annualized_volatility"]:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    result["risk_contribution_pct"] = result["risk_contribution_pct"].fillna(0.0)
    result["weight_pct"] = result["weight"].fillna(0.0).map(lambda value: f"{value * 100:.1f}%")
    return result


def plot_portfolio_risk_contribution(risk_df: pd.DataFrame, portfolio_df: pd.DataFrame, lang: str) -> go.Figure:
    """Plot selected stocks' contribution to current portfolio risk."""
    plot_df = prepare_risk_contribution_frame(risk_df, portfolio_df)
    if plot_df.empty:
        plot_df = pd.DataFrame(
            [
                {
                    "ticker": "N/A",
                    "name": "N/A",
                    "market": "N/A",
                    "risk_contribution_pct": 0.0,
                    "weight_pct": "0.0%",
                    "risk_source": "N/A",
                    "rolling_window": None,
                }
            ]
        )

    fig = px.bar(
        plot_df,
        x="ticker",
        y="risk_contribution_pct",
        text="risk_contribution_pct",
        hover_data=["ticker", "name", "market", "weight_pct", "risk_source"],
        title="各股票對投組風險的貢獻" if lang == "zh" else "Risk Contribution by Selected Stock",
    )
    fig.update_traces(marker_color="#0f6fc6", texttemplate="%{text:.1%}", textposition="outside")
    fig.update_layout(
        height=430,
        margin=dict(l=40, r=20, t=55, b=30),
        xaxis_title="股票代號" if lang == "zh" else "Ticker",
        yaxis_title="風險貢獻占比" if lang == "zh" else "Risk Contribution Share",
        yaxis_tickformat=".0%",
        showlegend=False,
    )
    return fig


def summarize_risk_contribution(risk_df: pd.DataFrame, portfolio_df: pd.DataFrame, lang: str) -> dict[str, str]:
    """Return display strings for the portfolio risk contribution summary card."""
    data = prepare_risk_contribution_frame(risk_df, portfolio_df)
    if data.empty:
        return {
            "source": "N/A",
            "max_ticker": "N/A",
            "max_share": "N/A",
            "annualized_volatility": "N/A",
            "portfolio_variance": "N/A",
        }

    max_idx = data["risk_contribution_pct"].abs().idxmax()
    max_row = data.loc[max_idx]
    variance = data["portfolio_variance"].dropna()
    volatility = data["annualized_volatility"].dropna()
    return {
        "source": risk_source_label(max_row.get("risk_source"), max_row.get("rolling_window"), lang),
        "max_ticker": str(max_row.get("ticker", "N/A")),
        "max_share": format_percent(abs(float(max_row.get("risk_contribution_pct", 0.0)))),
        "annualized_volatility": format_percent(float(volatility.iloc[0])) if not volatility.empty else "N/A",
        "portfolio_variance": f"{float(variance.iloc[0]):.6f}" if not variance.empty else "N/A",
    }


def create_supply_chain_table(lang: str) -> pd.DataFrame:
    """Create the key supply-chain dependency table."""
    if lang == "zh":
        return pd.DataFrame(
            [
                ("NVDA -> TSMC", "AI 晶片設計依賴先進晶圓代工", "已檢查"),
                ("AMD -> TSMC", "HPC 晶片設計依賴先進晶圓代工", "已檢查"),
                ("TSMC -> ASML", "先進晶圓代工依賴 EUV 設備", "已檢查"),
            ],
            columns=["依賴關係", "依賴類型", "狀態"],
        )
    return pd.DataFrame(
        [
            ("NVDA -> TSMC", "AI chip design depends on advanced foundry", "Checked"),
            ("AMD -> TSMC", "HPC chip design depends on advanced foundry", "Checked"),
            ("TSMC -> ASML", "Advanced foundry depends on EUV equipment", "Checked"),
        ],
        columns=["Dependency", "Dependency Type", "Status"],
    )


def generate_fallback_explanation(theme: str, scenario: str, solver: str, metrics: dict, supply_chain_enabled: bool, cardinality: int, market_target: dict[str, int], lang: str) -> str:
    """Generate localized explanation when backend is unavailable."""
    if lang == "en":
        supply_note = "Supply-chain constraints are enabled." if supply_chain_enabled else "Supply-chain constraints are disabled."
        return (
            f"The dashboard is using local fallback logic. Theme: {THEME_LABELS['en'][theme]}; "
            f"scenario: {SCENARIO_LABELS['en'][scenario]}; constraints: K={cardinality}, "
            f"TW={market_target['TW']}, US={market_target['US']}, JP={market_target['JP']}, KR={market_target['KR']}. "
            f"Expected return is {format_percent(metrics['expected_return'])}, average risk score is {metrics['risk_score']:.1f}. "
            f"{supply_note} Solver: {solver}."
        )
    supply_note = "供應鏈限制已啟用。" if supply_chain_enabled else "供應鏈限制已關閉。"
    return (
        f"目前使用本機 fallback 邏輯產生 Demo 組合。主題為「{THEME_LABELS['zh'][theme]}」，情境為「{SCENARIO_LABELS['zh'][scenario]}」，"
        f"限制為 K={cardinality}、TW={market_target['TW']}、US={market_target['US']}、JP={market_target['JP']}、KR={market_target['KR']}。"
        f"預期報酬為 {format_percent(metrics['expected_return'])}，平均風險分數為 {metrics['risk_score']:.1f}。"
        f"{supply_note}求解器選擇為 {SOLVER_LABELS['zh'].get(solver, solver)}。"
    )


def section_title(title: str, caption: str | None = None) -> None:
    """Render a dashboard section title."""
    st.markdown(f"<h3 class='section-title'>{title}</h3>", unsafe_allow_html=True)
    if caption:
        st.markdown(f"<div class='section-caption'>{caption}</div>", unsafe_allow_html=True)


def render_price_status(stock_df: pd.DataFrame, lang: str) -> None:
    """Render latest price status metrics."""
    update_result = st.session_state.get("last_price_update")
    updated_rows = stock_df[stock_df["latest_price"].notna()] if "latest_price" in stock_df else pd.DataFrame()
    if update_result:
        last_updated = update_result.get("updated_at", "N/A")
        updated_count = update_result.get("updated_count", 0)
        failed_count = update_result.get("failed_count", 0)
    elif not updated_rows.empty:
        last_updated = str(updated_rows["updated_at"].dropna().max())
        updated_count = int(len(updated_rows))
        failed_count = 0
    else:
        st.info(t(lang, "not_updated"))
        return
    status_cols = st.columns(3)
    status_cols[0].metric(t(lang, "last_updated"), format_taipei_time(last_updated))
    status_cols[1].metric(t(lang, "updated_count"), updated_count)
    status_cols[2].metric(t(lang, "failed_count"), failed_count)


def main() -> None:
    """Render the Streamlit dashboard."""
    st.set_page_config(page_title="ChipQ Scenario ETF Builder", layout="wide")

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; }
        .hero-card {
            padding: 26px 30px;
            border: 1px solid #d9e2ef;
            border-radius: 10px;
            background: linear-gradient(135deg, #f8fbff 0%, #eef5ff 100%);
        }
        .hero-title { font-size: 2.25rem; font-weight: 760; color: #1f2937; margin-bottom: 0.2rem; }
        .hero-subtitle { font-size: 1.1rem; color: #2f6fed; font-weight: 650; margin-bottom: 0.7rem; }
        .hero-text { font-size: 0.98rem; color: #4b5563; line-height: 1.7; max-width: 1160px; }
        .section-title { margin: 0 0 0.25rem 0; color: #1f2937; font-weight: 720; }
        .section-caption { color: #6b7280; font-size: 0.92rem; margin-bottom: 0.7rem; }
        .note-card { padding: 16px 18px; border: 1px solid #d9e2ef; border-radius: 8px; background: #ffffff; color: #374151; line-height: 1.65; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    lang_col_a, lang_col_b = st.columns([4, 1])
    with lang_col_b:
        language_choice = st.segmented_control("Language", ["ZH", "EN"], default="ZH")
    lang = "en" if language_choice == "EN" else "zh"

    stock_df, load_error = load_latest_prices(lang)

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">{t(lang, "title")}</div>
            <div class="hero-subtitle">{t(lang, "subtitle")}</div>
            <div class="hero-text">{t(lang, "hero")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if load_error:
        st.warning(load_error)

    st.divider()
    section_title(t(lang, "top_panel"), t(lang, "top_caption"))
    col_theme, col_scenario, col_solver, col_explain, col_supply, col_update, col_generate = st.columns([1.35, 1.1, 1.25, 0.9, 1.1, 1.1, 1.1])
    with col_theme:
        theme_select = st.selectbox(t(lang, "theme"), THEMES, format_func=lambda value: THEME_LABELS[lang][value])
    with col_scenario:
        scenario_select = st.selectbox(t(lang, "scenario"), SCENARIOS, index=4, format_func=lambda value: SCENARIO_LABELS[lang][value])
    with col_solver:
        solver_select = st.selectbox(t(lang, "solver"), SOLVERS, format_func=lambda value: SOLVER_LABELS[lang].get(value, value))
    with col_explain:
        explanation_mode = st.selectbox("Explanation Mode", ["template", "local", "openai"], index=0)
    with col_supply:
        supply_chain_toggle = st.toggle(t(lang, "supply_toggle"), value=True)
    with col_update:
        st.write("")
        update_clicked = st.button(t(lang, "update_prices"), width="stretch")
    with col_generate:
        st.write("")
        generated = st.button(t(lang, "generate"), type="primary", width="stretch")

    if update_clicked:
        with st.spinner(t(lang, "updating_prices")):
            try:
                result = api_post("/market/update-prices", timeout=90)
                st.session_state["last_price_update"] = result
                stock_df, load_error = load_latest_prices(lang)
                st.success(t(lang, "price_update_success").format(updated=result["updated_count"], failed=result["failed_count"]))
                if result["failed_tickers"]:
                    st.warning(t(lang, "failed_tickers").format(tickers=", ".join(result["failed_tickers"])))
            except requests.RequestException:
                st.error(t(lang, "price_update_error"))

    st.divider()
    section_title(t(lang, "constraints_input"), t(lang, "constraints_input_caption"))
    input_cols = st.columns(4)
    with input_cols[0]:
        target_tw = st.number_input("TW", min_value=0, max_value=15, value=2, step=1)
    with input_cols[1]:
        target_us = st.number_input("US", min_value=0, max_value=15, value=1, step=1)
    with input_cols[2]:
        target_jp = st.number_input("JP", min_value=0, max_value=15, value=1, step=1)
    with input_cols[3]:
        target_kr = st.number_input("KR", min_value=0, max_value=15, value=1, step=1)
    market_target = {"TW": int(target_tw), "US": int(target_us), "JP": int(target_jp), "KR": int(target_kr)}
    cardinality = sum(market_target.values())
    st.success(t(lang, "constraint_valid"))

    st.divider()
    section_title(t(lang, "constraint_summary"), t(lang, "constraint_summary_caption"))
    constraint_cols = st.columns(5)
    constraint_cols[0].metric(t(lang, "cardinality"), f"K = {cardinality}")
    constraint_cols[1].metric(t(lang, "taiwan"), f"TW = {market_target['TW']}")
    constraint_cols[2].metric(t(lang, "us"), f"US = {market_target['US']}")
    constraint_cols[3].metric(t(lang, "japan"), f"JP = {market_target['JP']}")
    constraint_cols[4].metric(t(lang, "korea"), f"KR = {market_target['KR']}")

    st.divider()
    section_title(t(lang, "price_status"), t(lang, "price_status_caption"))
    render_price_status(stock_df, lang)

    payload = {
        "theme": theme_select,
        "scenario": scenario_select,
        "solver": solver_select,
        "model_type": PORTFOLIO_MODEL_SIGNAL,
        "language": lang,
        "supply_chain_enabled": supply_chain_toggle,
        "cardinality": cardinality,
        "market_target": market_target,
        "explanation_mode": explanation_mode,
    }
    spinner_text = t(lang, "qaoa_generating") if solver_select in {"Compare All", "QAOA Simulator"} else t(lang, "portfolio_generating")
    with st.spinner(spinner_text):
        backend_result, backend_error = generate_portfolio_from_backend(payload, lang)
    if generated and backend_error:
        st.error(backend_error)
        if solver_select in {"Compare All", "QAOA Simulator"}:
            st.warning(t(lang, "portfolio_api_timeout_hint"))
    elif generated:
        st.success(t(lang, "portfolio_success"))

    if backend_result:
        portfolio_df = pd.DataFrame(backend_result["portfolio"])
        stock_df = pd.DataFrame(backend_result["risk_return_data"])
        model_signal_df = pd.DataFrame(backend_result.get("model_signal_data", []))
        risk_contribution_df = pd.DataFrame(backend_result.get("risk_contribution_data", []))
        metrics = backend_result["metrics"]
        solver_df = pd.DataFrame(backend_result["solver_comparison"])
        ai_explanation = backend_result["ai_explanation"]
    else:
        portfolio_df = get_recommended_portfolio(theme_select, scenario_select, stock_df, market_target)
        model_signal_df = pd.DataFrame()
        risk_contribution_df = pd.DataFrame()
        metrics = compute_portfolio_metrics(portfolio_df, cardinality, market_target, supply_chain_toggle)
        solver_df = create_solver_comparison(solver_select, lang)
        ai_explanation = generate_fallback_explanation(theme_select, scenario_select, solver_select, metrics, supply_chain_toggle, cardinality, market_target, lang)

    portfolio_df = add_display_columns(portfolio_df)
    stock_df = add_display_columns(stock_df)

    st.divider()
    left_col, right_col = st.columns([1.45, 1])
    with left_col:
        section_title(t(lang, "recommended"), t(lang, "recommended_caption"))
        table_cols = ["ticker", "name", "market", "role", "latest_price_display", "currency", "price_date", "expected_return_pct", "risk_score", "selected_reason"]
        portfolio_display = localize_table_columns(localize_stock_text(portfolio_df[table_cols], lang), lang)
        st.dataframe(portfolio_display, width="stretch", hide_index=True)
    with right_col:
        section_title(t(lang, "portfolio_kpi"), t(lang, "portfolio_kpi_caption"))
        kpi_cols_a = st.columns(2)
        kpi_cols_b = st.columns(2)
        kpi_cols_a[0].metric(t(lang, "expected_return"), format_percent(metrics["expected_return"]))
        kpi_cols_a[1].metric(t(lang, "risk_score"), f"{metrics['risk_score']:.1f}")
        kpi_cols_b[0].metric(t(lang, "constraint_status"), localize_status(metrics["constraint_status"], lang))
        kpi_cols_b[1].metric(t(lang, "supply_status"), localize_status(metrics["supply_chain_status"], lang))
        st.plotly_chart(plot_portfolio_weight(portfolio_df, lang), width="stretch")

    st.divider()
    section_title(t(lang, "solver_comparison"), t(lang, "solver_caption").format(solver=SOLVER_LABELS[lang].get(solver_select, solver_select)))
    solver_display = localize_table_columns(localize_solver_df(solver_df, lang), lang)
    st.dataframe(solver_display, width="stretch", hide_index=True)
    solver_col_a, solver_col_b = st.columns(2)
    with solver_col_a:
        st.plotly_chart(plot_solver_gap(solver_df, lang), width="stretch")
    with solver_col_b:
        st.plotly_chart(plot_solver_violations(solver_df, lang), width="stretch")

    qaoa_reference = load_qaoa_reference()
    if qaoa_reference:
        section_title(t(lang, "qaoa_reference"), t(lang, "qaoa_reference_caption"))
        qaoa_col_a, qaoa_col_b = st.columns([1, 1.25])
        with qaoa_col_a:
            st.markdown(f"**{t(lang, 'qaoa_efficiency')}**")
            st.dataframe(
                localize_qaoa_efficiency(qaoa_reference.get("efficiency", []), lang),
                width="stretch",
                hide_index=True,
            )
        with qaoa_col_b:
            st.markdown(f"**{t(lang, 'qaoa_quality')}**")
            st.dataframe(
                localize_qaoa_quality(qaoa_reference.get("quality", []), lang),
                width="stretch",
                hide_index=True,
            )

    st.divider()
    section_title(t(lang, "portfolio_visual"), t(lang, "portfolio_visual_caption"))
    portfolio_signal_df = build_portfolio_signal_frame(model_signal_df, portfolio_df)
    portfolio_signal_summary = compute_portfolio_signal_summary(portfolio_signal_df)
    visual_a, visual_b, visual_c = st.columns(3)
    with visual_a:
        st.plotly_chart(plot_market_allocation(portfolio_df, market_target, lang), width="stretch")
    with visual_b:
        st.plotly_chart(plot_portfolio_signal_contribution(portfolio_signal_df, lang), width="stretch")
    with visual_c:
        st.plotly_chart(plot_supply_chain_network(lang), width="stretch")

    signal_cols = st.columns(4)
    signal_cols[0].metric(
        "模型投組預期報酬" if lang == "zh" else "Model Portfolio Expected Return",
        format_percent(portfolio_signal_summary["portfolio_expected_return"]),
    )
    signal_cols[1].metric(
        "平均 μ" if lang == "zh" else "Average μ",
        format_percent(portfolio_signal_summary["average_mu"]),
    )
    signal_cols[2].metric(
        "正訊號檔數" if lang == "zh" else "Positive Signals",
        f"{portfolio_signal_summary['positive_count']} / {portfolio_signal_summary['selected_count']}",
    )
    signal_cols[3].metric(
        "等權重" if lang == "zh" else "Equal Weight",
        f"{100 / portfolio_signal_summary['selected_count']:.1f}%" if portfolio_signal_summary["selected_count"] else "N/A",
    )

    st.divider()
    section_title(t(lang, "scenario_impact"), t(lang, "scenario_caption"))
    scenario_col_a, scenario_col_b = st.columns([1.3, 1])
    with scenario_col_a:
        st.plotly_chart(plot_portfolio_risk_contribution(risk_contribution_df, portfolio_df, lang), width="stretch")
    with scenario_col_b:
        risk_summary = summarize_risk_contribution(risk_contribution_df, portfolio_df, lang)
        st.markdown(
            f"""
            <div class="note-card">
                <b>{"投組風險摘要" if lang == "zh" else "Portfolio Risk Summary"}</b><br>
                {"這張圖會跟本次推薦投組、等權重配置與風險共變異數連動。" if lang == "zh" else "This chart updates with the recommended portfolio, equal weights, and risk covariance."}
                <ul>
                    <li><b>{"資料來源" if lang == "zh" else "Source"}</b>: {risk_summary["source"]}</li>
                    <li><b>{"最大風險貢獻" if lang == "zh" else "Largest Contributor"}</b>: {risk_summary["max_ticker"]} ({risk_summary["max_share"]})</li>
                    <li><b>{"年化波動" if lang == "zh" else "Annualized Volatility"}</b>: {risk_summary["annualized_volatility"]}</li>
                    <li><b>{"投組變異數" if lang == "zh" else "Portfolio Variance"}</b>: {risk_summary["portfolio_variance"]}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    section_title(t(lang, "supply_check"), t(lang, "supply_caption"))
    st.dataframe(create_supply_chain_table(lang), width="stretch", hide_index=True)
    st.info(t(lang, "supply_enabled") if supply_chain_toggle else t(lang, "supply_disabled"))

    st.divider()
    section_title(t(lang, "ai_explanation"), t(lang, "ai_caption"))
    st.info(ai_explanation)

    st.divider()
    st.caption(t(lang, "footer"))


if __name__ == "__main__":
    main()
