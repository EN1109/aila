# utils/llm.py

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from collections import deque
from functools import lru_cache
from typing import Any, Dict, Optional, Tuple

from langchain_core.messages import AIMessage

import config


_WORD_UNIT_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[\u4e00-\u9fff]")

def _limit_text_output(text: str, *, max_words: int, max_chars: int) -> str:
    """Hard-limit TEXT-mode outputs.

    - max_words counts English-like word tokens and CJK characters as units.
    - max_chars is a final safety cap.
    """
    if not isinstance(text, str):
        text = str(text)

    t = text.strip()
    if not t:
        return ""

    # Safety cap first (keep head)
    if isinstance(max_chars, int) and max_chars > 0 and len(t) > max_chars:
        t = t[:max_chars].rstrip() + "…"

    if not isinstance(max_words, int) or max_words <= 0:
        return t

    units = list(_WORD_UNIT_RE.finditer(t))
    if len(units) <= max_words:
        return t

    cut_idx = units[max_words - 1].end()
    return (t[:cut_idx].rstrip() + "…")


class _OutputLimiterLLM:
    """Wrap an LLM and hard-limit its TEXT-mode outputs."""

    def __init__(self, inner, *, max_words: int, max_chars: int):
        self._inner = inner
        self._max_words = int(max_words) if max_words is not None else 0
        self._max_chars = int(max_chars) if max_chars is not None else 0

    def invoke(self, prompt: Any) -> AIMessage:
        msg = self._inner.invoke(prompt)
        try:
            content = msg.content
        except Exception:  # noqa: BLE001
            content = str(msg)
        limited = _limit_text_output(content, max_words=self._max_words, max_chars=self._max_chars)
        # Preserve metadata when possible
        try:
            return AIMessage(
                content=limited,
                additional_kwargs=getattr(msg, "additional_kwargs", None) or {},
                response_metadata=getattr(msg, "response_metadata", None) or {},
            )
        except Exception:  # noqa: BLE001
            return AIMessage(content=limited)



class MockLLM:
    """Deterministic mock LLM for smoke tests.

    Enable by setting:
        AILA_USE_MOCK_LLM=1
    """

    def __init__(self, mode: str = "text"):
        self.mode = mode

    def invoke(self, prompt: Any) -> AIMessage:
        text = prompt if isinstance(prompt, str) else str(prompt)

        # --- Controller diagnosis (VALID / VAGUE / CONFLICT) ---
        if (
            ("diagnosis" in text.lower() or "路由诊断" in text or "路由诊断器" in text)
            and "VALID" in text
            and "VAGUE" in text
            and "CONFLICT" in text
        ):
            ans = _extract_between(text, "用户最新有效回答", "\n\n") or _extract_between(text, "回答", "\n\n")
            marker = _extract_tag_marker(ans)
            tag = marker or ("VAGUE" if len((ans or "").strip()) < int(config.MIN_CHARS_FOR_SUBSTANTIVE) else "VALID")
            payload: Dict[str, Any] = {
                "tag": tag,
                "rationale": "(mock) diagnosis",
                "missing_info": ["步骤", "例子"] if tag == "VAGUE" else [],
                "conflicts": [],
            }
            if tag == "CONFLICT":
                payload["conflicts"] = [
                    {
                        "prev_claim": "我从不使用AI",
                        "new_claim": "我每天用ChatGPT写作业",
                        "condition": "日常学习",
                        "why_exclusive": "同一条件下互斥",
                    }
                ]
            return AIMessage(content=json.dumps(payload, ensure_ascii=False))

        # --- Questioner plan generation ---
        if "criterion_plan" in text or "覆盖全部" in text and "unscored_ids" in text:
            ids = re.findall(r"\b\d\.\d\b", text)
            ids = list(dict.fromkeys(ids))
            plan = [{"criterion_id": cid, "reason": "(mock) plan"} for cid in ids]
            if not plan:
                plan = [{"criterion_id": "1.1", "reason": "(mock) plan"}]
            return AIMessage(content=json.dumps({"plan": plan, "notes": "(mock)"}, ensure_ascii=False))

        # --- Questioner candidates ---
        if "candidates" in text and "expected_evidence" in text:
            m = re.search(r"criterion_id\s*[:：]\s*([\d\.]+)", text)
            cid = m.group(1) if m else "1.1"
            candidates = [
                {
                    "question": f"(mock) Q{i+1} for {cid}",
                    "intent": "(mock) observe evidence",
                    "expected_evidence": ["步骤", "理由", "例子"],
                }
                for i in range(3)
            ]
            return AIMessage(content=json.dumps({"criterion_id": cid, "candidates": candidates}, ensure_ascii=False))

        # --- Examiner selection + scoring standard ---
        if "scoring_standard" in text and "anchors" in text:
            m = re.search(r"criterion_id\s*[:：]\s*([\d\.]+)", text)
            cid = m.group(1) if m else "1.1"
            payload = {
                "criterion_id": cid,
                "selected_question": f"(mock) selected question for {cid}",
                "selection_reason": "(mock) best separation",
                "scoring_standard": {
                    "anchors": {str(i): f"(mock) anchor {i}" for i in range(6)},
                    "dimensions": [
                        {"name": "方法步骤", "what_to_look_for": "(mock)"},
                        {"name": "验证与反思", "what_to_look_for": "(mock)"},
                    ],
                    "low_score_rules": [
                        {"pattern": "明确说不会/拒答", "suggested_score": 0},
                        {"pattern": "长篇跑题/胡编", "suggested_score": 0},
                    ],
                    "judge_checklist": ["(mock) step", "(mock) example", "(mock) safety"],
                },
            }
            return AIMessage(content=json.dumps(payload, ensure_ascii=False))

        # --- Thinker rewrite ---
        if "只输出追问" in text or ("追问" in text and "助教" in text):
            return AIMessage(content="(mock) 你能补充一下具体步骤和一个例子吗？")

        # --- Evaluator scoring ---
        if "matched_anchor" in text and "evidence_points" in text and "score" in text:
            ans = _extract_between(text, "用户回答", "\n\n") or ""
            marker = _extract_tag_marker(ans)
            score = 3
            if marker == "VAGUE":
                score = 1
            if marker == "CONFLICT":
                score = 1
            if marker == "VALID":
                score = 4
            payload = {
                "criterion_id": "1.1",
                "score": score,
                "reasoning": "(mock) scoring",
                "matched_anchor": str(score),
                "evidence_points": ["(mock) evidence"],
            }
            return AIMessage(content=json.dumps(payload, ensure_ascii=False))

        return AIMessage(content="(mock)")


def _extract_between(text: str, start: str, end: str) -> str:
    if not text or start not in text:
        return ""
    s = text.split(start, 1)[1]
    if end in s:
        s = s.split(end, 1)[0]
    return s.strip()


def _extract_tag_marker(answer: str) -> str:
    """Extract marker like 【TAG=VALID】 / [TAG=VALID] from answer."""
    if not answer:
        return ""
    m = re.search(r"【\s*TAG\s*=\s*([A-Za-z_]+)\s*】", answer)
    if m:
        return m.group(1).strip().upper()
    m = re.search(r"\[\s*TAG\s*=\s*([A-Za-z_]+)\s*\]", answer)
    if m:
        return m.group(1).strip().upper()
    return ""


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    if any(s in msg for s in ["429", "rate limit", "temporarily unavailable", "timeout", "502", "503", "504"]):
        return True
    sc = getattr(exc, "status_code", None)
    if sc in {429, 500, 502, 503, 504}:
        return True
    return False


def _is_rate_limit_error(exc: Exception) -> bool:
    """Best-effort detection for OpenAI/OpenRouter rate limit errors."""
    name = exc.__class__.__name__.lower()
    if "ratelimit" in name:
        return True
    msg = str(exc).lower()
    return "rate limit" in msg or "free-models-per-min" in msg or " 429" in msg


def _extract_reset_ms_from_exc(exc: Exception) -> Optional[int]:
    """Try to extract X-RateLimit-Reset (ms epoch) from various error shapes."""
    # 1) OpenAI SDK: exc.response.headers
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers is not None:
        try:
            v = headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset")
            if v:
                return int(v)
        except Exception:  # noqa: BLE001
            pass

    # 2) OpenAI SDK: exc.body (dict). OpenRouter duplicates rate headers in JSON metadata.
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        try:
            md_headers = (
                body.get("error", {})
                .get("metadata", {})
                .get("headers", {})
            )
            v = md_headers.get("X-RateLimit-Reset") or md_headers.get("x-ratelimit-reset")
            if v:
                return int(v)
        except Exception:  # noqa: BLE001
            pass

    # 3) Fallback: regex from exception text
    msg = str(exc)
    m = re.search(r"X-RateLimit-Reset['\"]?\s*[:=]\s*['\"]?(\d{10,})", msg)
    if m:
        try:
            return int(m.group(1))
        except Exception:  # noqa: BLE001
            return None
    return None


class _SlidingWindowRateLimiter:
    """Simple global RPM limiter (single-process).

    Goal: stay *below* OpenRouter free-tier rpm caps (e.g. 16/min) to avoid 429.
    """

    def __init__(self, rpm: int, window_s: float = 60.0):
        self._rpm = max(0, int(rpm))
        self._window_s = float(window_s)
        self._lock = threading.Lock()
        self._ts = deque()  # monotonic timestamps of sent requests

    @property
    def enabled(self) -> bool:
        return self._rpm > 0

    def wait_for_slot(self) -> None:
        if not self.enabled:
            return

        while True:
            sleep_s = 0.0
            with self._lock:
                now = time.monotonic()
                # prune
                while self._ts and (now - self._ts[0]) >= self._window_s:
                    self._ts.popleft()

                if len(self._ts) < self._rpm:
                    self._ts.append(now)
                    return

                # Need to wait until the oldest timestamp exits the window.
                oldest = self._ts[0]
                sleep_s = max(0.01, self._window_s - (now - oldest) + 0.05)

            time.sleep(sleep_s)


def _default_rpm_limit() -> int:
    """Determine RPM cap.

    Experiment build default: disable client-side throttling (run as fast as provider allows).

    - If config.DISABLE_CLIENT_RPM_LIMIT is true -> 0 (disabled)
    - Else if AILA_RPM_LIMIT is set -> use it.
    - Else -> 0 (disabled)
    """
    if bool(getattr(config, "DISABLE_CLIENT_RPM_LIMIT", False)):
        return 0
    v = os.getenv("AILA_RPM_LIMIT", "").strip()
    if v.isdigit():
        return int(v)
    return 0


_GLOBAL_RATE_LIMITER = _SlidingWindowRateLimiter(
    rpm=_default_rpm_limit(),
    window_s=float(os.getenv("AILA_RPM_WINDOW_S", "60")),
)


class _RetryLLM:
    """Add retry/backoff around .invoke()."""

    def __init__(self, inner, *, retries: int = 2, base_sleep: float = 0.5, max_sleep: float = 8.0):
        self._inner = inner
        self._retries = max(0, int(retries))
        self._base_sleep = float(base_sleep)
        self._max_sleep = float(max_sleep)

    def invoke(self, prompt: Any) -> AIMessage:
        """Invoke with:

        1) Global client-side rate limiting (prevents OpenRouter 429 on free tier)
        2) Rate-limit-aware backoff (waits until reset when available)
        3) Standard transient retry/backoff
        """

        attempt = 0
        last_exc: Optional[Exception] = None

        while True:
            # Client-side throttle: keep below provider RPM caps.
            _GLOBAL_RATE_LIMITER.wait_for_slot()

            try:
                return self._inner.invoke(prompt)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc

                # If provider still returns 429, wait until reset (or a conservative default)
                # and retry without consuming the normal retry budget.
                if _is_rate_limit_error(exc):
                    reset_ms = _extract_reset_ms_from_exc(exc)
                    if reset_ms is not None:
                        now_ms = int(time.time() * 1000)
                        sleep_s = max(1.0, (reset_ms - now_ms) / 1000.0 + 0.5)
                    else:
                        # Fallback: wait a bit longer than the free-tier 16/min interval.
                        sleep_s = float(os.getenv("AILA_RATELIMIT_BACKOFF_S", "5.0"))
                    time.sleep(sleep_s)
                    continue

                # Non-rate-limit errors: use bounded retry budget.
                if not _is_transient_error(exc) or attempt >= self._retries:
                    raise

                sleep_s = min(self._max_sleep, self._base_sleep * (2**attempt)) * (0.5 + random.random())
                time.sleep(sleep_s)
                attempt += 1

        raise last_exc  # type: ignore[misc]


class _SchemaFallbackLLM:
    """Try json_schema first, fall back to json_object when needed.

    Some models/providers may:
    - reject `json_schema` / `response_format`, OR
    - truncate outputs at the `max_tokens` boundary, which makes structured parsing fail.

    We prefer structured outputs (json_schema) for stability, but we must survive:
    - LengthFinishReasonError (truncated JSON)
    - provider incompatibilities

    Strategy:
    1) Try json_schema.
    2) On schema/reponse_format rejection: use json_object.
    3) On truncation/parse error: retry json_object with a *compression prefix*.
    4) If still truncated: retry once with a larger max_tokens (capped) using json_object.
    """

    COMPRESS_PREFIX = (
        "重要：你上一轮输出被截断，导致JSON无法解析。\n"
        "请只输出一个JSON对象（不要Markdown/不要解释）。\n"
        "请尽量精简措辞，避免无关解释与多余字段。\n"
        "如果写不下，请缩短措辞，而不是补充说明。\n"
        "现在重新输出："
    )

    COMPRESS_PREFIX_2 = (
        "重要：仍然超长或被截断。\n"
        "请输出*最短*JSON对象（不要Markdown/不要解释/不要换行）。\n"
        "所有字符串字段尽量短：reasoning<=20字；数组最多2项；每项<=10字。\n"
        "现在重新输出："
    )

    def __init__(self, schema_llm, object_llm):
        self._schema_llm = schema_llm
        self._object_llm = object_llm

    @staticmethod
    def _is_length_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        name = exc.__class__.__name__.lower()
        return (
            "length limit" in msg
            or "finishreason" in msg
            or "could not parse" in msg
            or "lengthfinishreasonerror" in name
        )

    def _object_invoke_compact(self, prompt: Any, *, prefix: str) -> AIMessage:
        # We mostly pass plain strings in this project.
        if isinstance(prompt, str):
            compact_prompt = f"{prefix}\n\n{prompt}"
        else:
            compact_prompt = prompt

        return self._object_llm.invoke(compact_prompt)

    def invoke(self, prompt: Any) -> AIMessage:
        try:
            return self._schema_llm.invoke(prompt)
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            # Provider rejects schema / response_format
            if any(s in msg for s in ["json_schema", "response_format", "invalid", "unsupported"]):
                try:
                    return self._object_llm.invoke(prompt)
                except Exception as exc2:  # noqa: BLE001
                    if self._is_length_error(exc2):
                        try:
                            return self._object_invoke_compact(prompt, prefix=self.COMPRESS_PREFIX)
                        except Exception as exc3:  # noqa: BLE001
                            if self._is_length_error(exc3):
                                return self._object_invoke_compact(prompt, prefix=self.COMPRESS_PREFIX_2)
                    raise

            # Structured parsing failed due to truncation: compact retry.
            if self._is_length_error(exc):
                try:
                    return self._object_invoke_compact(prompt, prefix=self.COMPRESS_PREFIX)
                except Exception as exc2:  # noqa: BLE001
                    if self._is_length_error(exc2):
                        return self._object_invoke_compact(prompt, prefix=self.COMPRESS_PREFIX_2)
                    raise

            raise


def _build_openrouter_chat(
    *,
    mode: str,
    model_name: str,
    api_key: str,
    base_url: str,
    json_schema: Optional[Dict[str, Any]] = None,
    timeout_s: Optional[float] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
):
    from langchain_openai import ChatOpenAI

    if not api_key:
        raise RuntimeError("OpenRouter API key is not set. Please export OPENROUTER_SYSTEM_API_KEY (required) and optionally OPENROUTER_USER_API_KEY.")

    model_kwargs: Dict[str, Any] = {}
    extra_body: Optional[Dict[str, Any]] = None
    if mode == "json_object":
        model_kwargs["response_format"] = {"type": "json_object"}
    elif mode == "json_schema":
        model_kwargs["response_format"] = {"type": "json_schema", "json_schema": json_schema or {}}

    # Speed & stability: many "thinking" models will spend a lot of tokens on reasoning,
    # which can cause Structured Outputs to be truncated (LengthFinishReasonError).
    # OpenRouter supports a unified `reasoning` config; effort="none" may disable reasoning.
    # Some providers may reject it; we handle that with a fallback wrapper in get_llm().
    if reasoning_effort is None:
        reasoning_effort = os.getenv("AILA_REASONING_EFFORT", "none").strip().lower() or "none"
    extra_body = {"reasoning": {"effort": reasoning_effort}} if reasoning_effort else None

    # Defaults
    timeout_s = float(timeout_s if timeout_s is not None else config.LLM_TIMEOUT_S)

    if temperature is None:
        # Lower temperature improves schema adherence and typically reduces verbosity.
        temperature = 0.7 if mode == "text" else 0.0

    kwargs: Dict[str, Any] = {
        "model_name": model_name,
        "openai_api_key": api_key,
        "openai_api_base": base_url,
        "temperature": float(temperature),
        "timeout": timeout_s,
        "max_retries": 0,  # we implement our own retry wrapper
        "default_headers": {
            "HTTP-Referer": config.OPENROUTER_HTTP_REFERER,
            "X-Title": config.OPENROUTER_APP_TITLE,
        },
        "extra_body": extra_body,
        "model_kwargs": model_kwargs,
        "disable_streaming": True,
    }

    # Only pass max_tokens if explicitly set (experiment build default: no cap).
    if max_tokens is not None:
        kwargs["max_tokens"] = int(max_tokens)

    return ChatOpenAI(**kwargs)


@lru_cache(maxsize=64)
def _cached_llm(
    profile: str,
    mode: str,
    schema_key: str,
    max_tokens_key: int,
    timeout_bucket: int,
    temperature_bucket: int,
    reasoning_key: str,
    model_name: str,
    api_key: str,
    base_url: str,
):
    """Cache LLM clients.

    - profile/model participates in cache key (system vs user)
    - max_tokens participates in cache key (only if explicitly set)
    - timeout is bucketed to int seconds for cache stability
    - temperature bucketed by 0.01
    """

    use_mock = os.getenv("AILA_USE_MOCK_LLM", "").strip().lower() in {"1", "true", "yes", "y"}
    if use_mock:
        return MockLLM(mode=mode)

    json_schema = json.loads(schema_key) if schema_key else None
    max_tokens = None if int(max_tokens_key) < 0 else int(max_tokens_key)
    return _build_openrouter_chat(
        mode=mode,
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
        json_schema=json_schema,
        timeout_s=float(timeout_bucket),
        max_tokens=max_tokens,
        temperature=float(temperature_bucket) / 100.0,
        reasoning_effort=str(reasoning_key or "").strip() or None,
    )


class _ReasoningFallbackLLM:
    """Try a primary reasoning setting, fall back to a safer one if rejected."""

    def __init__(self, primary, fallback):
        self._primary = primary
        self._fallback = fallback

    @staticmethod
    def _is_reasoning_reject(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(s in msg for s in ["reasoning", "effort", "thinking", "unsupported", "invalid"])

    def invoke(self, prompt: Any) -> AIMessage:
        try:
            return self._primary.invoke(prompt)
        except Exception as exc:  # noqa: BLE001
            if self._is_reasoning_reject(exc):
                return self._fallback.invoke(prompt)
            raise


def get_llm(
    *,
    profile: str = "system",
    mode: str = "text",
    json_schema: Optional[Dict[str, Any]] = None,
    max_tokens: Optional[int] = None,
    timeout_s: Optional[float] = None,
    temperature: Optional[float] = None,
):
    """Get an LLM instance.

    mode:
      - text: free-form text
      - json_object: request JSON object output
      - json_schema: request Structured Outputs (json_schema). May fall back to json_object.

    NOTE: We apply a conservative default max_tokens cap via config.DEFAULT_MAX_TOKENS to avoid
    OpenRouter credit pre-check failures. Override with AILA_DEFAULT_MAX_TOKENS or pass max_tokens.
    """

    retries = int(os.getenv("AILA_LLM_RETRIES", str(config.LLM_RETRIES)))
    base_sleep = float(os.getenv("AILA_LLM_RETRY_BASE_SLEEP", str(config.LLM_RETRY_BASE_SLEEP)))
    max_sleep = float(os.getenv("AILA_LLM_RETRY_MAX_SLEEP", str(config.LLM_RETRY_MAX_SLEEP)))

    # Defaults
    if timeout_s is None:
        timeout_s = config.LLM_TIMEOUT_S
    if temperature is None:
        temperature = 0.7 if mode == "text" else 0.0

    # Default max_tokens cap (see config.DEFAULT_MAX_TOKENS). This prevents OpenRouter from
    # assuming a huge max_tokens (e.g., 65536) and rejecting requests due to insufficient credits.
    if max_tokens is None:
        try:
            default_cap = int(getattr(config, "DEFAULT_MAX_TOKENS", 4096))
        except Exception:  # noqa: BLE001
            default_cap = 4096
        max_tokens = None if default_cap <= 0 else default_cap

    
    # Hard cap: enforce output token budget regardless of DEFAULT_MAX_TOKENS overrides.
    try:
        hard_cap = int(getattr(config, "HARD_MAX_OUTPUT_TOKENS", 0) or 0)
    except Exception:  # noqa: BLE001
        hard_cap = 0
    if hard_cap > 0:
        if max_tokens is None:
            max_tokens = hard_cap
        else:
            max_tokens = min(int(max_tokens), hard_cap)
    timeout_bucket = int(round(float(timeout_s)))
    temperature_bucket = int(round(float(temperature) * 100.0))

    profile_norm = (profile or "system").strip().lower()
    if profile_norm not in {"system", "user"}:
        profile_norm = "system"

    # Resolve OpenRouter credentials & model
    if profile_norm == "user":
        model_name = str(getattr(config, "USER_MODEL_NAME", "") or "").strip() or str(config.MODEL_NAME)
        # User/test key is optional; if absent, default to the system key.
        api_key = (str(getattr(config, "OPENROUTER_USER_API_KEY", "") or "").strip()
                   or str(getattr(config, "OPENROUTER_SYSTEM_API_KEY", "") or "").strip())
    else:
        model_name = str(getattr(config, "SYSTEM_MODEL_NAME", "") or "").strip() or str(config.MODEL_NAME)
        # System/agents key is required for real API calls.
        api_key = str(getattr(config, "OPENROUTER_SYSTEM_API_KEY", "") or "").strip()
    base_url = str(getattr(config, "OPENROUTER_BASE_URL", "") or "").strip() or "https://openrouter.ai/api/v1"

    max_tokens_key = int(max_tokens) if max_tokens is not None else -1

    # Reasoning control: default to "none" for output stability, but fall back to "low"
    # if the provider/model rejects disabling reasoning.
    desired_reasoning = os.getenv("AILA_REASONING_EFFORT", "none").strip().lower() or "none"
    fallback_reasoning = os.getenv("AILA_REASONING_FALLBACK_EFFORT", "low").strip().lower() or "low"
    if desired_reasoning == fallback_reasoning:
        fallback_reasoning = desired_reasoning

    if mode == "json_schema" and json_schema and config.PREFER_JSON_SCHEMA:
        schema_key = json.dumps(json_schema, ensure_ascii=False, sort_keys=True)
        schema_primary = _cached_llm(
            profile_norm,
            "json_schema",
            schema_key,
            max_tokens_key,
            timeout_bucket,
            temperature_bucket,
            desired_reasoning,
            model_name,
            api_key,
            base_url,
        )
        schema_fallback = _cached_llm(
            profile_norm,
            "json_schema",
            schema_key,
            max_tokens_key,
            timeout_bucket,
            temperature_bucket,
            fallback_reasoning,
            model_name,
            api_key,
            base_url,
        )
        object_primary = _cached_llm(
            profile_norm,
            "json_object",
            "",
            max_tokens_key,
            timeout_bucket,
            temperature_bucket,
            desired_reasoning,
            model_name,
            api_key,
            base_url,
        )
        object_fallback = _cached_llm(
            profile_norm,
            "json_object",
            "",
            max_tokens_key,
            timeout_bucket,
            temperature_bucket,
            fallback_reasoning,
            model_name,
            api_key,
            base_url,
        )
        schema_client = _ReasoningFallbackLLM(schema_primary, schema_fallback)
        object_client = _ReasoningFallbackLLM(object_primary, object_fallback)
        inner = _SchemaFallbackLLM(schema_client, object_client)
    else:
        schema_key = json.dumps(json_schema, ensure_ascii=False, sort_keys=True) if json_schema else ""
        primary = _cached_llm(
            profile_norm,
            mode,
            schema_key,
            max_tokens_key,
            timeout_bucket,
            temperature_bucket,
            desired_reasoning,
            model_name,
            api_key,
            base_url,
        )
        fallback = _cached_llm(
            profile_norm,
            mode,
            schema_key,
            max_tokens_key,
            timeout_bucket,
            temperature_bucket,
            fallback_reasoning,
            model_name,
            api_key,
            base_url,
        )
        inner = _ReasoningFallbackLLM(primary, fallback)

    wrapped = inner
    if mode == "text":
        try:
            max_words = int(getattr(config, "MAX_OUTPUT_WORDS", 200))
        except Exception:  # noqa: BLE001
            max_words = 200
        try:
            max_chars = int(getattr(config, "MAX_OUTPUT_CHARS", 6000))
        except Exception:  # noqa: BLE001
            max_chars = 6000
        wrapped = _OutputLimiterLLM(inner, max_words=max_words, max_chars=max_chars)

    return _RetryLLM(wrapped, retries=retries, base_sleep=base_sleep, max_sleep=max_sleep)
