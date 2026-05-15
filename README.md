# ChipQ Scenario ETF Builder

QUBO-ready 主題式 ETF 多情境選股平台。

這是一個 Python + FastAPI + Streamlit + SQLite 的金融科技 Dashboard Demo，用來展示如何把半導體市場情境、供應鏈限制、跨市場配置限制與投資目標，轉換成可量化、可求解、可解釋的主題式 ETF 投資組合。

## 專案結構

```text
backend/
  main.py                         FastAPI API
  database.py                     SQLite schema and query helpers
  models.py                       Pydantic models
  seed_db.py                      Seed 15 semiconductor stocks
  data/chipq.db                   SQLite database, created after seeding
  artifacts/                      Saved LSTM / BiLSTM-Transformer model artifacts
  ml/
    lstm_model.py                 Baseline LSTM model
    bilstm_transformer_model.py   BiLSTM + Transformer Encoder model
  services/
    market_data_service.py        yfinance latest price fetch and persistence
    prediction_service.py         Training, prediction, metrics, μ generation, rolling covariance
    qubo_service.py               μ-source-aware QUBO optimization
    portfolio_service.py          Portfolio generation
    solver_service.py             Real Brute Force, Simulated Annealing, optional QAOA benchmark
    explanation_service.py        Chinese explanation text
frontend/
  app.py                          Streamlit dashboard
app.py                            Compatibility launcher for Streamlit
train_bilstm_transformer.py       CLI trainer for LSTM / BiLSTM-Transformer
predict_expected_return.py        CLI μ prediction helper
requirements.txt
requirements-quantum.txt          Optional Qiskit dependencies for QAOA Simulator
```

## 安裝

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 初始化資料庫

```bash
python backend/seed_db.py
```

這會建立 `backend/data/chipq.db`，並寫入 15 檔半導體股票基本資料。

## 啟動後端

```bash
uvicorn backend.main:app --reload
```

後端預設網址：

```text
http://127.0.0.1:8000
```

主要 API：

- `POST /market/update-prices`：使用 yfinance 從過去 5 年價格視窗取得最新可用價格並寫入 SQLite
- `GET /market/latest-prices`：回傳股票基本資料與最新價格
- `POST /portfolio/generate`：依照主題、情境、solver 與 constraints 產生投資組合，並執行 solver benchmark
- `GET /solver/latest-results`：回傳最新一次 persisted solver benchmark
- `GET /models`：回傳可用 μ 來源模型與訓練狀態：`historical_mean`、`lstm`、`bilstm_transformer`
- `POST /train`：訓練 `lstm` 或 `bilstm_transformer`
- `POST /predict`：用指定模型輸出 predicted-return μ vector
- `POST /optimize`：將 μ 與 60-day rolling covariance Σ 送入 QUBO 最佳化

## BiLSTM-Transformer 資料流

```text
yfinance adjusted close / close price
  -> daily return
  -> sliding window X: (samples, window_size, 1)
  -> future horizon return y
  -> BiLSTM(bidirectional=True)
  -> TransformerEncoder(batch_first=True)
  -> fully connected layer
  -> per-stock predicted_return
  -> μ vector
  -> QUBO: -μᵀx + λxᵀΣx + P1 H_card + P2 H_market + P3 H_dep
```

每檔股票會各自訓練一個單輸出 PyTorch artifact，儲存在 `backend/artifacts/<model_type>/<ticker>.pt`。BiLSTM-Transformer 只負責產生 μ；Σ 仍由價格資料的 rolling covariance 計算，預設 rolling window 為 60 個交易日。

## 訓練 BiLSTM-Transformer

透過 API：

```bash
curl -X POST http://127.0.0.1:8000/train \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "bilstm_transformer",
    "stock_list": ["NVDA", "2330.TW", "ASML"],
    "start_date": "2021-01-01",
    "end_date": "2026-05-13",
    "window_size": 60,
    "forecast_horizon": 1,
    "epochs": 20,
    "batch_size": 32,
    "learning_rate": 0.001,
    "hidden_size": 64,
    "transformer_heads": 4,
    "transformer_layers": 2,
    "dropout": 0.1
  }'
```

或使用 CLI：

```bash
python train_bilstm_transformer.py \
  --model-type bilstm_transformer \
  --stocks NVDA 2330.TW ASML \
  --start-date 2021-01-01 \
  --end-date 2026-05-13 \
  --window-size 60 \
  --forecast-horizon 1 \
  --epochs 20
```

LSTM baseline 仍可用同一支 CLI 訓練：

```bash
python train_bilstm_transformer.py --model-type lstm --stocks NVDA 2330.TW ASML
```

## 產生 μ

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "bilstm_transformer",
    "stock_list": ["NVDA", "2330.TW", "ASML"],
    "date": "2026-05-13",
    "window_size": 60,
    "forecast_horizon": 1
  }'
```

CLI：

```bash
python predict_expected_return.py \
  --model-type bilstm_transformer \
  --stocks NVDA 2330.TW ASML \
  --date 2026-05-13
```

`historical_mean` 不需要訓練，會直接用近期 daily return 均值產生 μ。

## QUBO 最佳化

```bash
curl -X POST http://127.0.0.1:8000/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "bilstm_transformer",
    "stock_list": ["NVDA", "ASML", "2330.TW", "2454.TW", "8035.T", "005930.KS"],
    "risk_aversion_lambda": 1.0,
    "cardinality_k": 3,
    "market_constraints": {"US": 1, "TW": 1, "JP": 1, "KR": 0},
    "supply_chain_constraints": true,
    "solver": "Brute Force",
    "window_size": 60,
    "forecast_horizon": 1,
    "rolling_cov_window": 60
  }'
```

回傳會包含 `selected_stocks`、`weights`、`binary_selection`、`predicted_returns`、`portfolio_expected_return`、`portfolio_risk`、`objective_energy`、`solver_name`、`constraint_status`、`constraint_violation`、`model_type_used`。

## 啟動前端

另開一個 terminal：

```bash
streamlit run frontend/app.py
```

前端預設網址：

```text
http://localhost:8501
```

## 使用方式

1. 先啟動後端 `uvicorn backend.main:app --reload`
2. 再啟動前端 `streamlit run frontend/app.py`
3. 使用右上方 `ZH / EN` 一鍵切換中文版或英文版頁面
4. 在 Dashboard 點擊 `Update Latest Prices`
5. 等待 yfinance 更新最新價格並寫入 SQLite
6. 選擇 theme、scenario、solver
7. 調整 TW、US、JP、KR；系統會自動計算 `K = TW + US + JP + KR`
8. 點擊 `Generate Portfolio`
9. 查看推薦組合、最新價格、solver 比較、風險報酬圖、供應鏈檢查與 AI Explanation

## 選用：啟用 OpenAI / 本地 Hugging Face LLM 來產生 AI Explanation

預設專案使用內建的範本文字產生 AI Explanation。若想要讓系統呼叫 LLM（外部或本地模型）來產生更自然語言的說明，可以選擇下列方式：

- OpenAI（需要 API key 與網路連線）

  安裝：
  ```bash
  source .venv/bin/activate
  pip install openai
  ```

  設定環境變數並啟用：
  ```bash
  export OPENAI_API_KEY="你的_API_KEY"
  export EXPLANATION_MODE=openai
  # 可選：指定模型
  export EXPLANATION_OPENAI_MODEL="gpt-3.5-turbo"
  ```

- 本地 Hugging Face 模型（以 `google/flan-t5-small` 為範例，較小可在 CPU 上跑；需網路下載模型）

  安裝：
  ```bash
  source .venv/bin/activate
  pip install torch transformers
  ```

  設定環境變數並啟用：
  ```bash
  export EXPLANATION_MODE=local
  export HF_LLM_MODEL="google/flan-t5-small"
  ```

  ## 本地測試與測試連結

  啟動順序：

  1. 啟動後端（預設埠 8000）：

  ```bash
  source .venv/bin/activate
  uvicorn backend.main:app --reload
  ```

  2. 啟動前端（Streamlit，預設埠 8501）：

  ```bash
  source .venv/bin/activate
  streamlit run frontend/app.py
  ```

  3. 在瀏覽器開啟測試連結：

  - Streamlit Dashboard: http://localhost:8501
  - Backend API root (FastAPI): http://127.0.0.1:8000

  使用說明：在 Dashboard 的控制列（Generate 按鈕旁）有一個 `Explanation Mode` 選單，可即時選擇 `template`（預設範本文字）、`local`（本地 Hugging Face 模型）或 `openai`（使用 OpenAI API）。選擇後點擊 `Generate`，前端會把選項送到後端並立即呈現回傳的 AI Explanation。

  注意：模型會從 Hugging Face 下載（`~300MB` 左右），建議設定 `HF_TOKEN` 以提高下載速率與配額：
  ```bash
  export HF_TOKEN="<你的_hf_token>"
  ```

重啟後端服務以套用設定：
```bash
uvicorn backend.main:app --reload
```

安全與效能提醒：
- 本地模型的品質會依模型大小與硬體（CPU/GPU）而異；如需更佳文本品質請考慮更大的模型或使用 GPU。 
- 使用 OpenAI 時依據 API 使用量計費，請注意憑證安全。

前端維持原本版面，不顯示模型訓練或預測控制區。`Generate Portfolio` 會在後端自動以 `bilstm_transformer` 作為 μ 訊號來源，將模型輸出的 predicted return 寫入原本的 `expected_return` 欄位，再交給既有 solver / portfolio 流程。若某些 ticker 尚未有 BiLSTM-Transformer artifact，後端會對可用 ticker 套用模型 μ，缺模型或資料不足者才退回 `historical_mean` 或 seeded baseline。

## 測試三種 μ 來源

1. 使用 `Historical Mean`：不需訓練，可直接呼叫 `/predict` 或 `/optimize`。
2. 使用 `LSTM`：先以 `model_type=lstm` 呼叫 `/train`，再呼叫 `/predict` 或 `/optimize`。
3. 使用 `BiLSTM-Transformer`：先以 `model_type=bilstm_transformer` 呼叫 `/train`，再呼叫 `/predict`、`/optimize`，或讓前端 `Generate Portfolio` 自動使用。

## Solver Comparison

`Solver Comparison` 目前不是 mock data。

- `Brute Force`：完整枚舉所有 K 檔組合，作為 exact benchmark。
- `Simulated Annealing`：使用本機啟發式 simulated annealing，與 Brute Force 使用相同 objective 和 constraints。
- `QAOA Simulator`：如果已安裝 Qiskit 選配套件，後端會把目前 objective 與 constraints 轉成 `QuadraticProgram` / QUBO，並使用 QAOA simulator 求解。若尚未安裝，會顯示 `Install required`，不填假數值。
- `QAOA Hardware`：目前顯示為歷史 IBM Quantum 真機測試參考表，不會假裝本次 Dashboard 已即時送出真機 job。

每次呼叫 `POST /portfolio/generate` 都會把 solver 結果寫入 SQLite 的 `solver_results` 表。

若要啟用 QAOA Simulator：

```bash
pip install -r requirements-quantum.txt
```

重新啟動後端後，`QAOA Simulator` 會嘗試執行 Qiskit QAOA。實體 IBM Quantum Hardware 需要另外設定 IBM Quantum token、backend、queue 與 job 管理流程；本 Demo 目前只呈現歷史真機參考資料。

## 注意

- yfinance 需要網路連線。
- Yahoo Finance 提供的是最新可用價格，可能是延遲報價或最近一個交易日收盤價，不是券商級即時報價。
- 目前價格更新會使用過去 5 年資料視窗抓取最新可用 OHLCV，但 SQLite 只保存每檔股票最新價格紀錄。
- 不同市場有不同交易時間，因此 `latest_price` 可能是最近一個交易日的收盤價，不一定是當天盤中價格。
- 若某些 ticker 更新失敗，後端仍會保存成功 ticker，前端會顯示 failed tickers。
- 若尚未更新價格，portfolio 仍可生成，`latest_price` 會顯示空值或 N/A。

## Model Note

This demo uses seeded stock metadata, latest available Yahoo Finance prices, real local Brute Force / Simulated Annealing benchmarks, and explicit QUBO-ready constraints.
