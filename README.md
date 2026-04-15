# AILA Agent System (Research Edition)

This repository contains:

1. **Multi-agent dialogue assessment** (Streamlit UI) — plan-based interview: questioner creates a criterion_plan, examiner freezes per-question scoring standards, evaluator scores on the 0–5 questionnaire scale.
2. **Traditional questionnaire** (Streamlit UI) — 4 domains / 22 items, 0–5 self-report.
3. **Batch benchmark runner** — simulate 100 personas and run both modes to export comparable scores.

The 22 items are aligned between the two modes using the same ids:

- 领域一：参与 AI — 1.1–1.7
- 领域二：利用 AI 创造 — 2.1–2.5
- 领域三：管理 AI — 3.1–3.5
- 领域四：设计 AI — 4.1–4.5

## Install

```bash
pip install -r requirements.txt
```

## Configure model

This project uses OpenRouter (OpenAI-compatible) by default.

Environment variables:

- `OPENROUTER_SYSTEM_API_KEY` (required) — system/agents model key
- `OPENROUTER_USER_API_KEY` (optional) — benchmark simulated user model key (defaults to system key if unset)
- `OPENROUTER_BASE_URL` (optional, default: https://openrouter.ai/api/v1)

Model selection:

- `AILA_SYSTEM_MODEL_NAME` — the system/agents model (controller/questioner/examiner/thinker/evaluator)
- `AILA_USER_MODEL_NAME` — the benchmark simulated user model

Rate limiting / throughput:

- **Default behavior**: this build does **NOT** apply client-side RPM throttling (runs as fast as the provider allows).
- If you want to re-enable a local cap (not recommended for speed experiments):
  - set `DISABLE_CLIENT_RPM_LIMIT=0` (or `AILA_DISABLE_CLIENT_RPM_LIMIT=0`)
  - then set `AILA_RPM_LIMIT` to a number (requests/minute)

Provider-side 429 handling is still enabled (retry with backoff).

### Timeout / retries

- `AILA_LLM_TIMEOUT` (seconds, default: 180)
- `AILA_LLM_RETRIES` (default: 2)

Note: this build intentionally does **not** set `max_tokens` caps (experiment requirement).

If your model supports it and you want to reduce hidden reasoning verbosity, you can still set:

- `AILA_REASONING_EFFORT` (default: none) — passed via OpenRouter `extra_body` (when supported)

### Evaluator prompting (zero-shot vs few-shot)

- `AILA_EVALUATOR_PROMPT_MODE` = `zero_shot` (default) or `few_shot`
- `AILA_EVALUATOR_FEWSHOT_K` (default: 3)
- `AILA_EVALUATOR_FEWSHOT_SAVE_PATH` (optional) — if set, will save the generated few-shot bank JSON once.

## Run Streamlit app

```bash
streamlit run main.py
```

In the first screen you can choose:

- **多智能体对话（开放式提问）**
- **传统问卷（0-5自评）**

## Batch benchmark (100 personas)

The repo includes the persona prompt file in `data/AILA_100_simple_prompts.txt`.

Run:

```bash
python benchmark_runner.py \
  --out_dir outputs/run_001 \
  --config_id plan_llm_v1 \
  --max_personas 100 \
  --seed 42 \
  --workers 8
```

Outputs (CSVs) will be written to `outputs/run_001/`:

- `traditional_scores.csv`
- `multiagent_scores.csv`
- `diff_multiagent_minus_traditional.csv`
- `summary_domain_means.csv`

Raw model outputs for each persona are saved to `outputs/run_001/raw/` for debugging.

## Files added in this integration

- `traditional_questionnaire.py`: the 4-domain/22-item statements + scoring scale
- `persona_library.py`: load and wrap persona prompts for both modes
- `benchmark_runner.py`: batch runner (traditional + multi-agent)
