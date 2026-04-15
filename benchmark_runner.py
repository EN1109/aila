"""benchmark_runner.py

Batch benchmark: 100 personas × (traditional questionnaire + multi-agent system).

What it does
------------
1) Loads personas from `data/AILA_100_simple_prompts.txt`
2) For each persona:
   - Traditional survey: one-shot JSON (22 scores + rationales)
   - Multi-agent system: run the LangGraph workflow end-to-end with an LLM-simulated user
3) Exports only the user-requested artifacts:
   - traditional_scores.csv (per-item scores only)
   - multiagent_scores.csv (per-item scores only)
   - multiagent_rationales.csv (per-item reasoning)
   - transcripts/{persona_id}.txt (full dialogue transcript with speaker labels)

Usage
-----
From the repository folder:

    pip install -r requirements.txt

    python benchmark_runner.py \
        --out_dir outputs/run_001 \
        --config_id baseline_v1 \
        --max_personas 100 \
        --seed 42

Notes
-----
- This script needs the same runtime deps as the Streamlit app (langgraph, langchain-ollama...).
- It will call the configured Ollama endpoint in config.py (or env overrides).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from traditional_questionnaire import DOMAIN_ORDER, ITEMS, SCORE_SCALE
from persona_library import Persona, load_personas


# -----------------------------
# Minimal JSON helpers
# -----------------------------


def _safe_json_loads(text: str) -> Dict[str, Any]:
    """Best-effort JSON parsing (handles extra wrapping text)."""
    if not text:
        return {}
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _coerce_int(x: Any, default: int = 0) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _clamp(n: int, low: int = 0, high: int = 5) -> int:
    return max(low, min(high, n))


# -----------------------------
# Prompt building
# -----------------------------


def _questionnaire_text() -> str:
    """Render the 22-item questionnaire as a compact plaintext block."""
    lines: List[str] = []
    for domain in DOMAIN_ORDER:
        lines.append(f"【{domain}】")
        for iid in sorted([k for k, it in ITEMS.items() if it.domain == domain]):
            it = ITEMS[iid]
            lines.append(f"{it.id} {it.title}")
            lines.append(it.statement)
            lines.append("")
    return "\n".join(lines).strip()


def build_traditional_prompt(persona: Persona) -> str:
    """Create a single-shot prompt that asks for strict JSON output."""
    qtext = _questionnaire_text()
    ids = sorted(ITEMS.keys())
    ids_json = json.dumps(ids, ensure_ascii=False)

    # Traditional questionnaire mode = first-person self-assessment.
    # We explicitly override any earlier instructions in the persona block about how to respond.
    score_scale_text = "\n".join([f"{k} = {SCORE_SCALE[k]}" for k in sorted(SCORE_SCALE.keys())])
    return f"""{persona.prompt_for_traditional()}

【作答方式（覆盖上文任何冲突要求）】
你就是该 persona 本人，请以第一人称、根据你自己的背景与经历，认真填写下面的 AI 素养传统问卷。
评分规则只有一条：
1) 根据自己的人设，参考评分规则去估计自己在这个细则可能获得几分

【0~5 参考量表（与问卷一致）】
{score_scale_text}

现在请你回答下列AI素养传统问卷（4领域/22题）。

【重要输出格式要求】
- 你必须只输出JSON（不要Markdown，不要解释文字）
- scores 必须包含所有22个题号，题号必须严格使用 1.1–4.5（与下方一致）
- 每题分数是 0-5 的整数

JSON格式：
{{
  "persona_id": "{persona.id}",
  "scores": {{"1.1": 0, "1.2": 0, ...}}
}}

题号列表（必须全部出现）：{ids_json}

问卷题目：
{qtext}
"""


def parse_persona_user_info(persona: Persona) -> str:
    """Extract a compact user_info string for the Questioner.

We look for bullet lines in the persona prompt:
    - 年龄：...
    - 背景：...
    - 最常使用的AI类型：...
    - 使用频率：...
    - 性格/行为标签：...
    """
    lines = [ln.strip() for ln in persona.prompt_raw.splitlines()]
    keep: List[str] = []
    for ln in lines:
        if ln.startswith("- 年龄") or ln.startswith("- 背景") or ln.startswith("- 最常使用的AI类型") or ln.startswith("- 使用频率") or ln.startswith("- 性格/行为标签"):
            keep.append(ln.lstrip("- ").strip())
    body = "；".join(keep)
    return f"{persona.id}；{body}" if body else persona.id


def _format_system_user_history(messages: List[Any]) -> str:
    """Format the visible dialogue history (system ask / user answer).

Only uses `state.messages` (AIMessage + HumanMessage), so it does NOT include internal agent prompts.
"""

    lines: List[str] = []
    for m in messages or []:
        m_type = getattr(m, "type", "") or ""
        speaker = "你" if m_type == "human" else "系统"
        content = (getattr(m, "content", "") or "").strip()
        if not content:
            continue
        lines.append(f"{speaker}：{content}")
    return "\n".join(lines).strip()


def build_multiagent_user_answer_prompt(*, persona: Persona, history: str, question: str) -> str:
    """Prompt used to simulate this persona answering an open-ended question.

Visibility policy (per requirement):
persona + (system问 / user答 history) + current question
"""

    history_block = history.strip() or "(暂无历史)"
    return f"""{persona.prompt_for_multiagent()}

下面是你与评估系统截至目前的对话历史（系统问 / 你答）：

{history_block}

现在系统问你一个新问题。请只回答内容本身（不要输出分数/题号/JSON）：

【当前问题】
{question}

【作答要求】
- 以第一人称回答
- 参考自己的人设给出自己人设的知识背景下，可能做出什么样的回答
- 建议用几句话简洁作答（例如 2-6 句；非硬性限制）
"""


def _scores_row(*, persona_id: str, scores: Dict[str, int]) -> Dict[str, Any]:
    """Per user requirement: only keep per-item scores (no totals/averages)."""
    row: Dict[str, Any] = {"persona_id": persona_id}
    for iid in sorted(ITEMS.keys()):
        row[iid] = scores.get(iid, "")
    return row


def _rationales_row(*, persona_id: str, rationales: Dict[str, str]) -> Dict[str, Any]:
    """Per user requirement: per-item reasoning (no extra columns)."""
    row: Dict[str, Any] = {"persona_id": persona_id}
    for iid in sorted(ITEMS.keys()):
        row[iid] = (rationales.get(iid, "") or "").strip()
    return row


def _format_transcript(messages: List[Any], question_history: List[Dict[str, Any]] | None = None) -> str:
    """Readable transcript with explicit speaker labels.

    Extra requirement (user): label system questions with the criterion id (e.g., 1.1).

    - Any non-human message is labeled as 系统
    - Human message (from the LLM-simulated user) is labeled as 模拟用户
    """

    qmap: Dict[int, str] = {}
    for rec in (question_history or []):
        try:
            idx = int(rec.get("message_index"))
            cid = str(rec.get("criterion_id") or "").strip()
            if cid:
                qmap[idx] = cid
        except Exception:
            continue

    lines: List[str] = []
    for i, m in enumerate(messages or [], start=1):
        m_type = getattr(m, "type", "") or ""
        speaker = "模拟用户" if m_type == "human" else "系统"
        content = (getattr(m, "content", "") or "").strip()

        # 0-based message index in the list
        msg_idx0 = i - 1
        if speaker == "系统" and msg_idx0 in qmap:
            speaker = f"系统(细则 {qmap[msg_idx0]})"

        lines.append(f"{i:03d} {speaker}: {content}")

    return "\n\n".join(lines).strip() + "\n"


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use UTF-8 with BOM so Excel on Windows opens Chinese text correctly.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    return float(sum(vals) / len(vals)) if vals else 0.0


# -----------------------------
# Main benchmark logic
# -----------------------------


def run_traditional_for_persona(*, persona: Persona) -> Tuple[Dict[str, int], str]:
    """Return (scores, raw_model_output).

    Per user requirement, we only keep per-item scores for the traditional questionnaire.
    """
    # Lazy import: keep this script importable even if deps are missing
    from utils.llm import get_llm

    llm = get_llm(profile="user", mode="json_object")
    prompt = build_traditional_prompt(persona)
    resp = llm.invoke(prompt)
    raw = getattr(resp, "content", "") or ""
    payload = _safe_json_loads(raw)

    scores_in = payload.get("scores", {}) if isinstance(payload.get("scores", {}), dict) else {}

    scores: Dict[str, int] = {}
    for iid in ITEMS.keys():
        scores[iid] = _clamp(_coerce_int(scores_in.get(iid, 0), default=0), 0, 5)
    return scores, raw


def run_multiagent_for_persona(
    *,
    persona: Persona,
    config_id: str,
    recursion_limit: int = 80,
    user_history_turns: int | None = None,
) -> Dict[str, Any]:
    """Run the existing LangGraph workflow end-to-end for one persona.

Returns the final state dict (including scores/rationales/messages...).
"""
    # Lazy imports to avoid import errors when the user only wants traditional mode.
    from graph import create_graph
    import config as aila_config

    from langchain_core.messages import HumanMessage

    graph = create_graph()

    state: Dict[str, Any] = {
        "messages": [],
        "user_info": parse_persona_user_info(persona),
        "scores": {},
        "rationales": {},
        "next_agent": "controller",
        "is_evaluated": False,
        "current_question": "",
        "current_criterion_id": None,
        "asked_criteria": {},
        "conversation_id": f"{persona.id}-{int(time.time())}",
        "model_name": getattr(aila_config, "SYSTEM_MODEL_NAME", aila_config.MODEL_NAME),
        "config_id": config_id,
        "timestamps": [time.time()],
        "version": aila_config.APP_VERSION,
        "diagnosis_tag": None,
        "diagnosis_payload": {"tag": "VAGUE", "rationale": "", "missing_info": [], "conflicts": []},
        "pending_followup_type": None,
        "vague_followup_used": False,
        "conflict_followup_used": 0,
        "criterion_plan": [],
        "criterion_plan_created_at": None,
        "criterion_plan_updated_at": None,
        "criterion_plan_notes": "",
        "candidate_questions": [],
        "examiner_selected_question": "",
        "examiner_scoring_standard": {},
        "examiner_scoring_frozen": False,
        "examiner_scoring_for_criterion_id": None,
        "examiner_scoring_for_question": None,
        "current_turn_answer_versions": [],
        "current_turn_answer_active": "",
        "question_history": [],
        "current_question_start_index": 0,
        "evidence_log": [],
    }

    # First invoke: system asks first question
    state = graph.invoke(state, {"recursion_limit": recursion_limit})

    # Separate LLM instance for simulating user answers (temperature can be lower)
    from utils.llm import get_llm

    user_llm = get_llm(profile="user", mode="text")

    # Loop until all criteria are scored
    while True:
        scores = state.get("scores", {}) or {}
        unscored = [k for k, v in scores.items() if int(v) == -1]
        if not unscored:
            break
        if state.get("next_agent") == "end":
            break

        # The last assistant message is the question / follow-up
        msgs = state.get("messages", []) or []
        if not msgs:
            # Defensive: ask the graph to move forward
            state = graph.invoke(state, {"recursion_limit": recursion_limit})
            continue

        question = getattr(msgs[-1], "content", "") or ""

        # Build the user-visible history: persona + (system问/user答 history) + current question.
        history_msgs = list(msgs[:-1])  # exclude the current question itself
        if user_history_turns is not None and user_history_turns > 0:
            # Count turns roughly by messages; keep the last N*2 messages.
            keep_n = int(user_history_turns) * 2
            history_msgs = history_msgs[-keep_n:]
        history_text = _format_system_user_history(history_msgs)

        user_prompt = build_multiagent_user_answer_prompt(persona=persona, history=history_text, question=question)
        user_resp = user_llm.invoke(user_prompt)
        answer = (getattr(user_resp, "content", "") or "").strip()
        if not answer:
            answer = "我不太确定。"

        # Send user answer back to the system
        msgs2 = list(msgs) + [HumanMessage(content=answer)]
        input_state = dict(state)
        input_state["messages"] = msgs2
        input_state["next_agent"] = "controller"
        input_state["is_evaluated"] = False

        state = graph.invoke(input_state, {"recursion_limit": recursion_limit})

    return state


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch benchmark for AILA (traditional + multi-agent).")
    ap.add_argument("--personas", default="data/AILA_100_simple_prompts.txt")
    ap.add_argument("--out_dir", default="outputs/run")
    ap.add_argument("--config_id", default="baseline_v1")
    ap.add_argument("--max_personas", type=int, default=100)
    ap.add_argument("--start_persona", type=int, default=1, help="1-indexed start persona number (e.g., 2 for P002).")
    ap.add_argument("--end_persona", type=int, default=None, help="1-indexed end persona number inclusive (e.g., 50 for P050).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pause_sec", type=float, default=float(os.getenv("AILA_PAUSE_SEC", "0")), help="Pause (seconds) after each persona to avoid socket/queue exhaustion on Windows.")
    ap.add_argument("--workers", type=int, default=int(os.getenv("AILA_BENCHMARK_WORKERS", "1")), help="Parallel personas. Use >1 to speed up benchmark.")
    ap.add_argument("--preserve_order", type=int, default=1, help="Keep CSV output rows in persona input order (default 1).")
    ap.add_argument(
        "--user_history_turns",
        type=int,
        default=None,
        help="Optional: limit how much history the simulated user sees (turns). Default: full history.",
    )
    ap.add_argument("--skip_multiagent", action="store_true")
    ap.add_argument("--skip_traditional", action="store_true")
    ap.add_argument("--recursion_limit", type=int, default=80)
    ap.add_argument(
        "--debug_raw",
        action="store_true",
        help="Optional: save raw LLM outputs (traditional JSON / multiagent final state) for debugging.",
    )
    args = ap.parse_args()

    # Print the effective model choices (useful for experiment logs)
    try:
        import config as aila_config

        print(f"System/Agents model: {getattr(aila_config, 'SYSTEM_MODEL_NAME', getattr(aila_config, 'MODEL_NAME', ''))}")
        print(f"User/Test model: {getattr(aila_config, 'USER_MODEL_NAME', getattr(aila_config, 'MODEL_NAME', ''))}")
        print(f"Client-side RPM limit disabled: {bool(getattr(aila_config, 'DISABLE_CLIENT_RPM_LIMIT', False))}")
    except Exception:
        pass

    pause_sec = max(0.0, float(args.pause_sec))
    random.seed(args.seed)

    all_personas = load_personas(args.personas)

    # Select a range if provided (inclusive, 1-indexed).
    start = max(int(args.start_persona or 1), 1)
    end = int(args.end_persona) if args.end_persona is not None else len(all_personas)
    end = min(end, len(all_personas))
    if end < start:
        raise SystemExit(f"Invalid persona range: start_persona={start} > end_persona={end}")
    personas = all_personas[start - 1 : end]
    personas = personas[: max(int(args.max_personas), 0)]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    transcripts_dir = out_dir / "transcripts"
    if not args.skip_multiagent:
        transcripts_dir.mkdir(parents=True, exist_ok=True)

    debug_dir = out_dir / "debug_raw"
    if args.debug_raw:
        debug_dir.mkdir(parents=True, exist_ok=True)

    # Per user requirement: only export per-item scores (and for multiagent also rationales + transcripts)
    traditional_rows: List[Dict[str, Any]] = []
    multiagent_score_rows: List[Dict[str, Any]] = []
    multiagent_rationale_rows: List[Dict[str, Any]] = []

    preserve_order = bool(int(args.preserve_order or 0))
    workers = max(1, int(args.workers or 1))

    def _run_one(idx: int, persona: Persona) -> Dict[str, Any]:
        """Run traditional + multiagent for one persona and return all artifacts."""

        out: Dict[str, Any] = {"index": idx, "persona_id": persona.id}

        # --- Traditional questionnaire ---
        if not args.skip_traditional:
            trad_scores, trad_raw = run_traditional_for_persona(persona=persona)
            out["traditional_scores"] = trad_scores
            out["traditional_raw"] = trad_raw

        # --- Multi-agent system ---
        if not args.skip_multiagent:
            persona_retries = int(os.getenv("AILA_PERSONA_RETRIES", "2"))
            persona_backoff_s = float(os.getenv("AILA_PERSONA_RETRY_BACKOFF_S", "6"))

            final_state = None
            for attempt in range(persona_retries + 1):
                try:
                    final_state = run_multiagent_for_persona(
                        persona=persona,
                        config_id=args.config_id,
                        recursion_limit=args.recursion_limit,
                        user_history_turns=args.user_history_turns,
                    )
                    break
                except Exception as e:  # noqa: BLE001
                    msg = str(e).lower()
                    is_timeout = (
                        "timeout" in msg
                        or "timed out" in msg
                        or "readtimeout" in msg
                        or e.__class__.__name__.lower() in {"apitimeouterror", "readtimeout"}
                    )
                    if (not is_timeout) or (attempt >= persona_retries):
                        raise
                    sleep_s = persona_backoff_s * (2**attempt)
                    print(
                        f"  ↳ timeout on {persona.id} (attempt {attempt+1}/{persona_retries+1}); retrying in {sleep_s:.1f}s...",
                        flush=True,
                    )
                    time.sleep(sleep_s)

            assert final_state is not None

            ma_scores = {iid: int((final_state.get("scores", {}) or {}).get(iid, -1)) for iid in ITEMS.keys()}
            ma_rationales = {
                iid: str((final_state.get("rationales", {}) or {}).get(iid, "") or "").strip() for iid in ITEMS.keys()
            }
            out["multiagent_scores"] = ma_scores
            out["multiagent_rationales"] = ma_rationales

            out["transcript_text"] = _format_transcript(
                list(final_state.get("messages", []) or []),
                question_history=list(final_state.get("question_history", []) or []),
            )

            if args.debug_raw:
                out["multiagent_state_json"] = json.dumps(final_state, ensure_ascii=False, default=str, indent=2)

        if pause_sec > 0:
            time.sleep(pause_sec)

        return out

    results: List[Dict[str, Any]] = []

    if workers == 1:
        for idx, persona in enumerate(personas, start=1):
            print(f"[{idx}/{len(personas)}] {persona.id} ...", flush=True)
            results.append(_run_one(idx, persona))
    else:
        print(f"Running with parallel personas: workers={workers} (provider-side limits may still apply)")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_one, idx, persona): (idx, persona) for idx, persona in enumerate(personas, start=1)}
            done_n = 0
            for fut in as_completed(futs):
                idx, persona = futs[fut]
                done_n += 1
                try:
                    results.append(fut.result())
                    print(f"[{done_n}/{len(personas)}] DONE {persona.id}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[{done_n}/{len(personas)}] ERROR {persona.id}: {e}", flush=True)
                    raise

    if preserve_order:
        results.sort(key=lambda r: int(r.get("index", 0)))

    # Convert results -> CSV rows (in persona order)
    for r in results:
        pid = str(r.get("persona_id"))

        if not args.skip_traditional and "traditional_scores" in r:
            traditional_rows.append(_scores_row(persona_id=pid, scores=r.get("traditional_scores", {}) or {}))
            if args.debug_raw and ("traditional_raw" in r):
                (debug_dir / f"{pid}_traditional_raw.txt").write_text(str(r.get("traditional_raw", "")), encoding="utf-8")

        if not args.skip_multiagent and "multiagent_scores" in r:
            multiagent_score_rows.append(_scores_row(persona_id=pid, scores=r.get("multiagent_scores", {}) or {}))
            multiagent_rationale_rows.append(_rationales_row(persona_id=pid, rationales=r.get("multiagent_rationales", {}) or {}))

            # Transcript (required)
            transcript_text = str(r.get("transcript_text", "") or "")
            transcripts_dir.mkdir(parents=True, exist_ok=True)
            (transcripts_dir / f"{pid}.txt").write_text(transcript_text, encoding="utf-8-sig")

            if args.debug_raw and ("multiagent_state_json" in r):
                (debug_dir / f"{pid}_multiagent_state.json").write_text(str(r.get("multiagent_state_json", "")), encoding="utf-8")
    # Export CSVs (ONLY the requested ones)
    fieldnames = ["persona_id"] + sorted(ITEMS.keys())

    if traditional_rows:
        _write_csv(out_dir / "traditional_scores.csv", traditional_rows, fieldnames)

    if multiagent_score_rows:
        _write_csv(out_dir / "multiagent_scores.csv", multiagent_score_rows, fieldnames)
        _write_csv(out_dir / "multiagent_rationales.csv", multiagent_rationale_rows, fieldnames)

    print("\nDONE ✅")
    print(f"Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Avoid a huge traceback when users intentionally stop the benchmark.
        print("\nInterrupted by user (Ctrl+C). Exiting without further API calls.")