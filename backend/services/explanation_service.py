import os
from typing import Any, List, Optional

# Optional torch import for device selection
try:
    import torch
except Exception:
    torch = None

DEFAULT_MARKET_TARGET = {"TW": 2, "US": 1, "JP": 1, "KR": 1}


def format_percent(value: float) -> str:
    """Convert decimal returns to display percentages."""
    return f"{value * 100:.1f}%"


# Optional imports for LLM support; failures are handled at runtime.
_has_openai = False
_has_transformers = False
try:
    import openai
    _has_openai = True
except Exception:
    openai = None

try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    _has_transformers = True
except Exception:
    AutoTokenizer = None
    AutoModelForSeq2SeqLM = None


def _call_openai_chat(prompt: str) -> Optional[str]:
    if not _has_openai:
        return None
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        openai.api_key = key
        model = os.getenv("EXPLANATION_OPENAI_MODEL", "gpt-3.5-turbo")
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return None


def _call_local_hf(prompt: str) -> Optional[str]:
    if not _has_transformers:
        return None
    model_name = os.getenv("HF_LLM_MODEL", "google/flan-t5-small")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        # choose device
        device = "cpu"
        if torch is not None and torch.cuda.is_available():
            device = "cuda"
        try:
            model.to(device)
        except Exception:
            pass

        # Tokenize with truncation and padding to avoid unexpected empty outputs
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, padding=True, max_length=1024)
        if torch is not None:
            inputs = {k: v.to(device) for k, v in inputs.items()}

        gen_kwargs = {
            "max_new_tokens": int(os.getenv("HF_MAX_NEW_TOKENS", "256")),
            "num_beams": int(os.getenv("HF_NUM_BEAMS", "5")),
            "early_stopping": True,
            "do_sample": False,
        }
        with (torch.no_grad() if torch is not None else _noop_context()):
            outputs = model.generate(**inputs, **gen_kwargs)
        text = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return text
    except Exception:
        return None


def _noop_context():
    """Fallback context manager when torch is not available."""
    class Ctx:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    return Ctx()


def _call_llm(prompt: str, provider: str) -> Optional[str]:
    if provider == "openai":
        return _call_openai_chat(prompt)
    if provider == "local":
        return _call_local_hf(prompt)
    return None


def _rule_based_local_explanation(
    theme: str,
    scenario: str,
    solver: str,
    metrics: dict,
    supply_chain_enabled: bool,
    cardinality: int,
    market_target: dict[str, int],
    language: str,
    per_stock_records: Optional[List[dict[str, Any]]],
) -> str:
    """Deterministic local explanation generator when LLM is unavailable or produces poor output.

    This produces clear, structured Traditional Chinese output using existing metrics
    and per-stock contribution records (no external model required).
    """
    if language == "en":
        # Simple English deterministic explanation
        lines = []
        lines.append(f"Theme: {theme}. Scenario: {scenario}.")
        lines.append(
            f"Expected return: {format_percent(metrics.get('expected_return',0.0))}, average risk: {metrics.get('risk_score',0.0):.2f}, constraint: {metrics.get('constraint_status')}, supply-chain: {metrics.get('supply_chain_status')}.")
        if per_stock_records:
            lines.append("Per-stock contributions:")
            for r in per_stock_records:
                pct = r.get("risk_contribution_pct")
                lines.append(f"- {r.get('ticker')}: contribution {pct:.2%}.")
        lines.append(f"Solver: {solver}.")
        return "\n\n".join(lines)

    # Chinese (Traditional) deterministic explanation
    parts = []
    parts.append(f"本次主題：{theme}；情境：{scenario}。")
    parts.append(
        f"主要指標：預期報酬 {format_percent(metrics.get('expected_return',0.0))}，平均風險分數 {metrics.get('risk_score',0.0):.2f}，限制狀態 {metrics.get('constraint_status')}，供應鏈狀態 {metrics.get('supply_chain_status')}。"
    )
    if per_stock_records:
        parts.append("各檔股票對投組風險貢獻：")
        bullets = []
        for r in per_stock_records:
            ticker = r.get("ticker")
            pct = r.get("risk_contribution_pct") or 0.0
            contrib = r.get("risk_contribution")
            # format percentage safely
            try:
                pct_text = format_percent(float(pct))
            except Exception:
                pct_text = f"{pct}"
            bullets.append(f"- {ticker}: 貢獻約 {pct_text}（原始值 {contrib}）。")
        parts.append("\n".join(bullets))
    parts.append(f"所用求解器：{solver}，顧及解品質與運算時間的取捨。")
    return "\n\n".join(parts)


def generate_ai_explanation(
    theme: str,
    scenario: str,
    solver: str,
    metrics: dict,
    supply_chain_enabled: bool,
    cardinality: int = 5,
    market_target: dict[str, int] | None = None,
    language: str = "zh",
    per_stock_records: Optional[List[dict[str, Any]]] = None,
    provider: Optional[str] = None,
) -> str:
    """Generate a localized explanation for the current portfolio selection.

    Behavior:
    - If environment variable `EXPLANATION_MODE` is set to `openai` or `local`,
      attempt to call the corresponding LLM provider. If the call fails or the
      provider is unavailable, fall back to the template-based explanation.
    - `per_stock_records` may contain per-ticker risk/contribution fields and
      will be included in the LLM prompt when provided.
    """
    if market_target is None:
        market_target = DEFAULT_MARKET_TARGET

    mode = (provider or os.getenv("EXPLANATION_MODE", "template")).lower()

    # Build a compact prompt for LLM providers
    def _build_prompt() -> str:
        mt = f"TW:{market_target.get('TW',0)},US:{market_target.get('US',0)},JP:{market_target.get('JP',0)},KR:{market_target.get('KR',0)}"
        # Use explicit instructions to control language and format. For Chinese request, prefer Traditional Chinese.
        lang_label = 'English' if language == 'en' else 'Chinese (Traditional)'
        # High-level context
        parts = [
            f"Language: {lang_label}.",
            f"Theme: {theme}.",
            f"Scenario: {scenario}.",
            f"Solver: {solver}.",
            f"Constraints: select {cardinality} stocks with market targets {mt}.",
            f"Metrics: expected_return={metrics.get('expected_return')}, risk_score={metrics.get('risk_score')}, constraint_status={metrics.get('constraint_status')}, supply_chain_status={metrics.get('supply_chain_status')}.",
        ]

        # Include per-stock contribution details if available
        if per_stock_records:
            parts.append("Per-stock contributions (ticker, weight/risk contribution):")
            for r in per_stock_records:
                t = r.get("ticker")
                pct = r.get("risk_contribution_pct")
                contrib = r.get("risk_contribution")
                parts.append(f"{t}: risk_contribution={contrib}, risk_contribution_pct={pct}")

        # Output instructions: concise, structured, and prefer Traditional Chinese when language != 'en'
        if language == 'en':
            instr = (
                "Please produce a concise, plain-language explanation (2-4 short paragraphs). "
                "Paragraph 1: short summary of why the portfolio fits the theme and scenario. "
                "Paragraph 2: mention key metrics (expected return, risk) and constraint status. "
                "Paragraph 3: list notable per-stock contributions in a bullet-like format (one sentence per stock). "
                "Finish with one sentence about the solver choice and tradeoffs."
            )
        else:
            instr = (
                "請以繁體中文產生 2-4 段簡短說明，段落以空行分隔："
                "第1 段：一句話總結為何此組合符合主題與情境。"
                "第2 段：說明主要指標（預期報酬、風險）與限制狀態。"
                "第3 段：若有每檔貢獻，逐行列出每檔摘要（每行一檔，請以 '-' 開頭，格式：'- TICKER: 主要影響（xx%）'）。"
                "最後以一句話說明所用求解器的選擇理由與取捨。"
            )

        # Add a tiny example to steer generation format (helps small models)
        if language != 'en':
            example = (
                "範例輸出：\n\n"
                "第一段：此組合聚焦 AI 半導體，在平穩日情境下優先選擇具有穩健 AI 訊號與供應鏈完整性的公司。\n\n"
                "第二段：預期報酬約 5.0%，平均風險分數 1.2，限制狀態為通過。\n\n"
                "第三段：\n- NVDA: 貢獻 40%（主要來自高 μ 與市值權重）。\n- 2330.TW: 貢獻 30%（供應鏈關鍵且波動較低）。\n\n"
            )
            parts.append(example)

        parts.append(instr)
        # Join with double newlines to encourage paragraph breaks
        return "\n\n".join(parts)

    if mode in ("openai", "local"):
        prompt = _build_prompt()
        llm_provider = mode
        llm_resp = _call_llm(prompt, llm_provider)
        # If LLM returned something usable, prefer it. If it returned None or very short/garbled text,
        # fall back to a deterministic local generator so the frontend shows a meaningful explanation.
        if llm_resp is not None and isinstance(llm_resp, str):
            text = llm_resp.strip()
            # Heuristic: consider responses with low alphanumeric content or very short as poor.
            alpha_count = sum(1 for c in text if c.isalnum())
            if len(text) >= 80 and alpha_count >= 20:
                return text
        # LLM missing or poor — use rule-based local explanation
        return _rule_based_local_explanation(
            theme,
            scenario,
            solver,
            metrics,
            supply_chain_enabled,
            cardinality,
            market_target,
            language,
            per_stock_records,
        )

    # Fallback: original template-based explanations
    if language == "en":
        theme_notes_en = {
            "AI 半導體": "This theme emphasizes AI chips, HBM memory, and advanced process exposure. ",
            "Chip 4 供應鏈": "This theme emphasizes the semiconductor supply-chain roles across the United States, Taiwan, Japan, and Korea. ",
            "高波動防禦型": "This theme favors more defensive materials, equipment, and large manufacturing names. ",
            "地緣政治風險避險型": "This theme uses cross-market allocation to reduce single-market and policy concentration risk. ",
            "先進製程受惠型": "This theme focuses on EUV, advanced foundry, testing, and packaging equipment beneficiaries. ",
        }
        scenario_notes_en = {
            "事件衝擊日": "The current scenario is an event-shock day, so diversification and supply-chain risk control receive more attention. ",
            "大跌日": "The current scenario is a selloff day, so volatility control and cross-market diversification receive more attention. ",
            "大漲日": "The current scenario is a rally day, so AI growth momentum and expected return receive more attention. ",
            "高波動日": "The current scenario is a high-volatility day, so defensive exposure and constraint satisfaction receive more attention. ",
            "平穩日": "The current scenario is stable, so the system balances expected return, risk, and supply-chain completeness. ",
        }
        solver_notes_en = {
            "QAOA Hardware": "QAOA Hardware is shown as historical IBM Quantum reference data; a live hardware run would require token, backend, queue, and hardware-noise management.",
            "Brute Force": "Brute Force is used as the exact benchmark for this small universe; its cost rises quickly as the universe expands.",
            "Simulated Annealing": "Simulated Annealing is a faster classical heuristic and is compared against the exact Brute Force benchmark.",
            "QAOA Simulator": "QAOA Simulator is implemented as an optional Qiskit path that converts the current objective and constraints into a QUBO before running QAOA.",
            "Compare All": "The system compares configured solvers to show the tradeoff among solution quality, constraint violations, and runtime.",
        }
        supply_note_en = (
            "Supply-chain constraints are enabled, so key dependencies such as NVIDIA, AMD, TSMC, and ASML are checked. "
            if supply_chain_enabled
            else "Supply-chain constraints are disabled, so the result mainly reflects market allocation and return-risk scores. "
        )
        return (
            f"{scenario_notes_en.get(scenario, '')}{theme_notes_en.get(theme, '')}"
            f"Under the constraints of selecting {cardinality} stocks, Taiwan {market_target.get('TW', 0)}, "
            f"United States {market_target.get('US', 0)}, Japan {market_target.get('JP', 0)}, and Korea {market_target.get('KR', 0)}, "
            f"the portfolio expected return is {format_percent(metrics['expected_return'])}, "
            f"the average risk score is {metrics['risk_score']:.1f}, "
            f"the constraint status is {metrics['constraint_status']}, and the supply-chain status is {metrics['supply_chain_status']}. "
            f"{supply_note_en}{solver_notes_en.get(solver, '')}"
        )

    scenario_notes = {
        "事件衝擊日": "本次情境為事件衝擊日，系統會更加重視跨市場分散與供應鏈風險控制。",
        "大跌日": "本次情境為大跌日，系統會偏向控制波動與維持跨市場分散。",
        "大漲日": "本次情境為大漲日，系統會更重視 AI 成長動能與預期報酬。",
        "高波動日": "本次情境為高波動日，系統會提高防禦性與限制滿足度的重要性。",
        "平穩日": "本次情境為平穩日，系統會在報酬、風險與供應鏈完整性之間取得平衡。",
    }
    theme_notes = {
        "AI 半導體": "本主題偏重 AI 晶片、HBM 記憶體與先進製程相關標的。",
        "Chip 4 供應鏈": "本主題強調美、台、日、韓在半導體供應鏈中的分工與互補。",
        "高波動防禦型": "本主題偏向材料、設備與大型製造商，以降低組合波動。",
        "地緣政治風險避險型": "本主題透過跨市場配置降低單一市場與政策風險。",
        "先進製程受惠型": "本主題聚焦 EUV、先進代工、測試與封裝設備受惠標的。",
    }
    solver_notes = {
        "QAOA Hardware": "若採用 QAOA Hardware，需注意目前 NISQ 硬體仍可能受到雜訊與電路深度限制影響，導致解品質與約束滿足度不穩定。",
        "Brute Force": "Brute Force 在本 Demo 的小規模問題中可作為全域最佳解基準，但當標的池擴大時，計算成本會快速上升。",
        "Simulated Annealing": "Simulated Annealing 速度較快，適合作為傳統啟發式基準。",
        "QAOA Simulator": "QAOA Simulator 可觀察量子啟發式方法在無硬體雜訊下的解品質，但仍需與精確解比較。",
        "Compare All": "系統同步比較不同求解器，協助使用者觀察解品質、限制違規與執行時間之間的取捨。",
    }
    supply_note = (
        "供應鏈限制已啟用，因此系統會檢查 NVDA、AMD、TSMC、ASML 等關鍵依賴關係。"
        if supply_chain_enabled
        else "供應鏈限制已關閉，因此本次結果主要依據市場配置與 mock 報酬風險分數。"
    )

    return (
        f"{scenario_notes.get(scenario, '')}{theme_notes.get(theme, '')}"
        f"在固定選 {cardinality} 檔股票、台灣 {market_target.get('TW', 0)} 檔、美國 {market_target.get('US', 0)} 檔、"
        f"日本 {market_target.get('JP', 0)} 檔、韓國 {market_target.get('KR', 0)} 檔的限制下，"
        f"本次組合的預期報酬為 {format_percent(metrics['expected_return'])}，"
        f"平均風險分數為 {metrics['risk_score']:.1f}，限制狀態為 {metrics['constraint_status']}，"
        f"供應鏈狀態為 {metrics['supply_chain_status']}。{supply_note}"
        f"{solver_notes.get(solver, '')}"
    )
