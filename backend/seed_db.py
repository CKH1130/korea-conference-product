import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from backend.database import init_db, upsert_stock


STOCKS = [
    {
        "ticker": "NVDA",
        "name": "NVIDIA",
        "market": "US",
        "role": "AI晶片 / IC設計",
        "expected_return": 0.125,
        "risk_score": 82,
        "selected_reason": "AI 算力需求與 GPU 生態系優勢",
    },
    {
        "ticker": "AMD",
        "name": "AMD",
        "market": "US",
        "role": "高效能運算 / IC設計",
        "expected_return": 0.095,
        "risk_score": 76,
        "selected_reason": "HPC 與 AI 加速器成長動能",
    },
    {
        "ticker": "QCOM",
        "name": "Qualcomm",
        "market": "US",
        "role": "行動通訊 / IC設計",
        "expected_return": 0.065,
        "risk_score": 58,
        "selected_reason": "通訊晶片與邊緣 AI 應用",
    },
    {
        "ticker": "AMAT",
        "name": "Applied Materials",
        "market": "US",
        "role": "半導體關鍵設備",
        "expected_return": 0.072,
        "risk_score": 62,
        "selected_reason": "半導體設備資本支出受惠",
    },
    {
        "ticker": "ASML",
        "name": "ASML",
        "market": "US",
        "role": "EUV設備",
        "expected_return": 0.080,
        "risk_score": 55,
        "selected_reason": "先進製程 EUV 關鍵設備壟斷地位",
    },
    {
        "ticker": "2330.TW",
        "name": "TSMC",
        "market": "TW",
        "role": "晶圓代工",
        "expected_return": 0.088,
        "risk_score": 60,
        "selected_reason": "先進製程與全球晶圓代工核心",
    },
    {
        "ticker": "2454.TW",
        "name": "MediaTek",
        "market": "TW",
        "role": "IC設計",
        "expected_return": 0.070,
        "risk_score": 57,
        "selected_reason": "行動晶片與邊緣裝置需求",
    },
    {
        "ticker": "3711.TW",
        "name": "ASE",
        "market": "TW",
        "role": "封裝測試",
        "expected_return": 0.058,
        "risk_score": 48,
        "selected_reason": "先進封裝與測試需求提升",
    },
    {
        "ticker": "6488.TWO",
        "name": "GlobalWafers",
        "market": "TW",
        "role": "矽晶圓材料",
        "expected_return": 0.052,
        "risk_score": 42,
        "selected_reason": "矽晶圓材料供應鏈防禦性",
    },
    {
        "ticker": "8035.T",
        "name": "Tokyo Electron",
        "market": "JP",
        "role": "半導體設備",
        "expected_return": 0.074,
        "risk_score": 59,
        "selected_reason": "製程設備與日本半導體供應鏈關鍵角色",
    },
    {
        "ticker": "6857.T",
        "name": "Advantest",
        "market": "JP",
        "role": "測試設備",
        "expected_return": 0.078,
        "risk_score": 64,
        "selected_reason": "AI/HPC 晶片測試需求增加",
    },
    {
        "ticker": "4063.T",
        "name": "Shin-Etsu",
        "market": "JP",
        "role": "材料",
        "expected_return": 0.050,
        "risk_score": 38,
        "selected_reason": "矽晶圓與材料端防禦性",
    },
    {
        "ticker": "005930.KS",
        "name": "Samsung Electronics",
        "market": "KR",
        "role": "記憶體 / 晶圓製造",
        "expected_return": 0.064,
        "risk_score": 54,
        "selected_reason": "記憶體與晶圓製造雙重布局",
    },
    {
        "ticker": "000660.KS",
        "name": "SK Hynix",
        "market": "KR",
        "role": "HBM記憶體",
        "expected_return": 0.102,
        "risk_score": 73,
        "selected_reason": "HBM 記憶體受惠 AI 伺服器需求",
    },
    {
        "ticker": "042700.KS",
        "name": "Hanmi Semiconductor",
        "market": "KR",
        "role": "封裝設備",
        "expected_return": 0.086,
        "risk_score": 68,
        "selected_reason": "TC Bonder 與先進封裝設備受惠",
    },
]


def seed_stocks() -> None:
    """Seed the 15-stock semiconductor universe."""
    init_db()
    for stock in STOCKS:
        upsert_stock(stock)


if __name__ == "__main__":
    seed_stocks()
    print(f"Seeded {len(STOCKS)} stocks into backend/data/chipq.db")
