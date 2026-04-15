"""AILA Agent System configuration.

This repository is designed as an experiment platform:
- System LLM (agents) and User/Test LLM (benchmark simulated user) can use DIFFERENT models.
- Uses OpenRouter's OpenAI-compatible API.
- By default, we do NOT apply client-side RPM throttling (run as fast as the provider allows).

All settings can be overridden via environment variables.
"""

from __future__ import annotations

import os


# -----------------------------
# App / version
# -----------------------------
APP_VERSION = "0.8.2-exp-output-limits"


# -----------------------------
# OpenRouter (OpenAI-compatible)
# -----------------------------
# NOTE: Set env var OPENROUTER_*_API_KEY before running.
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# Dual-key setup: system vs user/test (both via OpenRouter).
# If OPENROUTER_USER_API_KEY is not set, it will default to the system key.
OPENROUTER_SYSTEM_API_KEY = os.getenv("OPENROUTER_SYSTEM_API_KEY", "").strip()
OPENROUTER_USER_API_KEY = os.getenv("OPENROUTER_USER_API_KEY", "").strip() or OPENROUTER_SYSTEM_API_KEY

# Dual-model setup: system vs user/test.
# If AILA_USER_MODEL_NAME is not set, it will default to the system model.
SYSTEM_MODEL_NAME = os.getenv("AILA_SYSTEM_MODEL_NAME", "openai/gpt-5.1").strip()
USER_MODEL_NAME = os.getenv("AILA_USER_MODEL_NAME", "qwen/qwen3.5-plus-02-15").strip() or SYSTEM_MODEL_NAME

# Backward-compatible alias (system model).
MODEL_NAME = SYSTEM_MODEL_NAME

# Optional headers recommended by OpenRouter (safe defaults)
OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "http://localhost")
OPENROUTER_APP_TITLE = os.getenv("OPENROUTER_APP_TITLE", "AILA-Agent-System")


# -----------------------------
# Interaction control
# -----------------------------
# VAGUE is allowed only once per criterion.
MAX_VAGUE_FOLLOWUP = 1

# CONFLICT clarification retries (avoid infinite loops)
MAX_CONFLICT_FOLLOWUP = 1

# Heuristic threshold used in Thinker templates (not for routing)
MIN_CHARS_FOR_SUBSTANTIVE = 30


# -----------------------------
# Structured outputs
# -----------------------------
# Prefer json_schema. If the selected model rejects it, code falls back to json_object.
PREFER_JSON_SCHEMA = os.getenv("AILA_PREFER_JSON_SCHEMA", "1").strip().lower() in {"1", "true", "yes", "y"}


# -----------------------------
# LLM runtime policies
# -----------------------------
# Disable client-side RPM throttling by default. Let the provider enforce limits.
# Set env DISABLE_CLIENT_RPM_LIMIT=0 (or AILA_DISABLE_CLIENT_RPM_LIMIT=0) if you want to re-enable.
DISABLE_CLIENT_RPM_LIMIT = os.getenv(
    "DISABLE_CLIENT_RPM_LIMIT", os.getenv("AILA_DISABLE_CLIENT_RPM_LIMIT", "1")
).strip().lower() in {"1", "true", "yes", "y"}


# -----------------------------
# Research / UI
# -----------------------------
# Test build: show the current criterion id to the user.
SHOW_CRITERION_ID_TO_USER = True


# -----------------------------
# Request timeout / retry
# -----------------------------
# NOTE:
# OpenRouter may default `max_tokens` to the model's maximum (e.g., 65536). Some keys/providers
# will reject requests up-front if the requested max_tokens would exceed the remaining credit
# limit, even if the model would not actually generate that many tokens.
#
# To make benchmark runs robust, we set a conservative default max_tokens cap. Override via env:
#   - AILA_DEFAULT_MAX_TOKENS=4096   (default)
#   - AILA_DEFAULT_MAX_TOKENS=0      (disable cap; may trigger OpenRouter 402 on low credits)

DEFAULT_MAX_TOKENS = int(os.getenv("AILA_DEFAULT_MAX_TOKENS", "1000").strip() or "1000")

# -----------------------------
# Output length limits (hard caps)
# -----------------------------
# These limits are enforced in utils/llm.py for TEXT-mode outputs.
# They help keep each system reply concise and under token budgets.
HARD_MAX_OUTPUT_TOKENS = int(os.getenv("AILA_HARD_MAX_OUTPUT_TOKENS", "1000").strip() or "1000")
MAX_OUTPUT_WORDS = int(os.getenv("AILA_MAX_OUTPUT_WORDS", "200").strip() or "200")
# Fallback safety cap for text length (approx; characters, not tokens)
MAX_OUTPUT_CHARS = int(os.getenv("AILA_MAX_OUTPUT_CHARS", "6000").strip() or "6000")

LLM_TIMEOUT_S = float(os.getenv("AILA_LLM_TIMEOUT", "180"))

# Retry settings (override via env if needed)
LLM_RETRIES = int(os.getenv("AILA_LLM_RETRIES", "2"))
LLM_RETRY_BASE_SLEEP = float(os.getenv("AILA_LLM_RETRY_BASE_SLEEP", "0.5"))
LLM_RETRY_MAX_SLEEP = float(os.getenv("AILA_LLM_RETRY_MAX_SLEEP", "8.0"))


# -----------------------------
# Evaluator prompting (zero-shot vs few-shot)
# -----------------------------
# - zero_shot: current behavior
# - few_shot: evaluator generates a small set of examples once per run and reuses them
EVALUATOR_PROMPT_MODE = os.getenv("AILA_EVALUATOR_PROMPT_MODE", "zero_shot").strip().lower()
EVALUATOR_FEWSHOT_K = int(os.getenv("AILA_EVALUATOR_FEWSHOT_K", "3"))
EVALUATOR_FEWSHOT_SEED = os.getenv("AILA_EVALUATOR_FEWSHOT_SEED", "").strip()
