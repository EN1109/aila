# agents/evaluator.py

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate

import config
from knowledge import CRITERIA_DB
from state import AgentState
from traditional_questionnaire import ITEMS, SCORE_SCALE
from utils.llm import get_llm


EVALUATOR_SCHEMA: Dict[str, Any] = {
    "name": "aila_evaluator_score_v1",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "criterion_id": {"type": "string"},
            "score": {"type": "integer", "minimum": 0, "maximum": 5},
            # Keep outputs compact; long reasoning/evidence can hit max_tokens and break JSON parsing.
            "reasoning": {"type": "string", "maxLength": 280},
            "matched_anchor": {"type": "string", "maxLength": 2},
            "evidence_points": {
                "type": "array",
                "maxItems": 3,
                "items": {"type": "string", "maxLength": 80},
            },
        },
        "required": ["criterion_id", "score", "reasoning", "matched_anchor", "evidence_points"],
    },
}


FEWSHOT_BANK_SCHEMA: Dict[str, Any] = {
    "name": "aila_evaluator_fewshot_bank_v1",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "examples": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "task": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "survey_statement": {"type": "string"},
                                "question": {"type": "string"},
                                "scoring_standard": {"type": "object"},
                                "answer": {"type": "string"},
                            },
                            "required": ["survey_statement", "question", "scoring_standard", "answer"],
                        },
                        "output": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "criterion_id": {"type": "string"},
                                "score": {"type": "integer", "minimum": 0, "maximum": 5},
                                "reasoning": {"type": "string", "maxLength": 280},
                                "matched_anchor": {"type": "string", "maxLength": 2},
                                "evidence_points": {
                                    "type": "array",
                                    "maxItems": 3,
                                    "items": {"type": "string", "maxLength": 80},
                                },
                            },
                            "required": ["criterion_id", "score", "reasoning", "matched_anchor", "evidence_points"],
                        },
                    },
                    "required": ["task", "output"],
                },
            }
        },
        "required": ["examples"],
    },
}


_FEWSHOT_LOCK = threading.Lock()
_FEWSHOT_BANK: Optional[List[Dict[str, Any]]] = None


def _format_fewshot_examples(examples: List[Dict[str, Any]]) -> str:
    """Render few-shot examples into a compact prompt section."""

    blocks: List[str] = []
    for i, ex in enumerate(examples, start=1):
        task = ex.get("task") if isinstance(ex.get("task"), dict) else {}
        out = ex.get("output") if isinstance(ex.get("output"), dict) else {}

        blocks.append(
            "\n".join(
                [
                    f"【示例{i}】",
                    "输入：",
                    f"- 问卷条目：{str(task.get('survey_statement', '')).strip()}",
                    f"- 当前题目：{str(task.get('question', '')).strip()}",
                    f"- examiner_scoring_standard：{json.dumps(task.get('scoring_standard', {}), ensure_ascii=False)}",
                    f"- 用户回答：{str(task.get('answer', '')).strip()}",
                    "输出 JSON：",
                    json.dumps(out, ensure_ascii=False),
                ]
            )
        )

    return "\n\n".join(blocks).strip()


def _get_or_create_fewshot_bank() -> List[Dict[str, Any]]:
    """Generate evaluator few-shot examples once per process and cache them."""

    global _FEWSHOT_BANK
    if _FEWSHOT_BANK is not None:
        return _FEWSHOT_BANK

    with _FEWSHOT_LOCK:
        if _FEWSHOT_BANK is not None:
            return _FEWSHOT_BANK

        k = int(getattr(config, "EVALUATOR_FEWSHOT_K", 3) or 3)
        k = max(1, min(k, 8))
        seed = str(getattr(config, "EVALUATOR_FEWSHOT_SEED", "") or "").strip()

        prompt = ChatPromptTemplate.from_template(
            """
你是一个“AI素养能力测评”评分员。为了让你在后续评分时更稳定地输出符合格式的 JSON，我们需要你先生成 {k} 个评分示例（few-shot examples）。

要求：
1) 示例必须通用：不要引用任何具体 persona、不要引用任何真实对话内容。
2) 示例要覆盖不同分档（尽量包含低分/中分/高分的代表）。
3) 每个示例要包含：问卷条目、题干、一个简短但结构完整的 examiner_scoring_standard、一个用户回答、以及你应输出的 JSON 评分结果。
4) 输出必须是 JSON，且符合 schema（字段名严格一致）。
5) 文本尽量简洁（这是建议，不是硬性长度限制）。

问卷 0-5 量表含义：
{score_scale}

（可选提示）随机种子：{seed}
"""
        )

        llm = get_llm(mode="json_schema", json_schema=FEWSHOT_BANK_SCHEMA)
        resp = llm.invoke(
            prompt.format(
                k=k,
                score_scale=_score_scale_text(),
                seed=seed or "(未设置)",
            )
        )

        payload = _safe_json_loads(getattr(resp, "content", ""))
        examples = payload.get("examples") if isinstance(payload.get("examples"), list) else []

        # Defensive cleaning
        cleaned: List[Dict[str, Any]] = []
        for ex in examples[:k]:
            if not isinstance(ex, dict):
                continue
            task = ex.get("task")
            out = ex.get("output")
            if not isinstance(task, dict) or not isinstance(out, dict):
                continue
            cleaned.append({"task": task, "output": out})

        _FEWSHOT_BANK = cleaned

        # Optional: persist for audit
        save_path = os.getenv("AILA_EVALUATOR_FEWSHOT_SAVE_PATH", "").strip()
        if save_path and cleaned:
            try:
                p = Path(save_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                if not p.exists():
                    p.write_text(json.dumps({"examples": cleaned}, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

        return _FEWSHOT_BANK


def _safe_json_loads(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        s = text.find("{")
        e = text.rfind("}")
        if s != -1 and e != -1 and e > s:
            try:
                obj = json.loads(text[s : e + 1])
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}
        return {}


def _clamp(n: int, low: int, high: int) -> int:
    return max(low, min(high, n))


def _update_final_score(asked: Any, cid: str, final_score: int, ts: Optional[float] = None) -> Dict[str, Dict[str, Any]]:
    if not isinstance(asked, dict):
        asked = {}
    asked2: Dict[str, Dict[str, Any]] = dict(asked)
    rec: Dict[str, Any] = dict(asked2.get(cid, {}))
    rec["final_score"] = int(final_score)
    rec["ask_count"] = int(rec.get("ask_count", 0))
    ts_list = list(rec.get("timestamps") or [])
    if ts is not None:
        ts_list.append(ts)
    rec["timestamps"] = ts_list
    asked2[cid] = rec
    return asked2


def _score_scale_text() -> str:
    return "\n".join([f"{k}: {v}" for k, v in sorted(SCORE_SCALE.items(), key=lambda kv: kv[0])])


def evaluator_node(state: AgentState) -> AgentState:
    """Score the user's capability level for the current criterion.

Per latest design:
- Scoring is done on the original questionnaire scale (0-5) for this criterion.
- The output score is a "questionnaire_equivalent" estimate: what the user would likely pick
  on the original self-report questionnaire for this item.
- The ONLY scoring standard comes from the questionnaire 0-5 definitions + examiner_scoring_standard
  (frozen for this question).
- If answer is still insufficient after one VAGUE follow-up, evaluator must still assign a score (typically 0-2).
"""

    target_id = state.get("current_criterion_id")
    if not target_id or target_id not in CRITERIA_DB:
        return {"is_evaluated": True, "next_agent": "controller"}

    criterion = CRITERIA_DB[target_id]
    survey_item = ITEMS.get(target_id)

    current_scores: Dict[str, int] = state.get("scores", {}) or {}
    current_rationales: Dict[str, str] = state.get("rationales", {}) or {}
    updated_scores = dict(current_scores)
    updated_rationales = dict(current_rationales)

    answer = (state.get("current_turn_answer_active") or "").strip()
    question = (state.get("examiner_selected_question") or state.get("current_question") or "").strip()
    scoring_standard = state.get("examiner_scoring_standard") or {}

    now = time.time()
    ts_list = list(state.get("timestamps", []) or [])
    ts_list.append(now)

    if not answer:
        updated_scores[target_id] = 0
        updated_rationales[target_id] = "未提供可用于评估的回答（空回答）"
        asked2 = _update_final_score(state.get("asked_criteria", {}), target_id, 0, ts=now)
        evidence_log = list(state.get("evidence_log", []) or [])
        evidence_log.append({"criterion_id": target_id, "answer": "", "ts": now, "question": question})
        return {
            "scores": updated_scores,
            "rationales": updated_rationales,
            "asked_criteria": asked2,
            "timestamps": ts_list,
            "is_evaluated": True,
            "next_agent": "controller",
            "evidence_log": evidence_log,
        }

    llm = get_llm(mode="json_schema", json_schema=EVALUATOR_SCHEMA)

    fewshot_mode = str(getattr(config, "EVALUATOR_PROMPT_MODE", "zero_shot") or "zero_shot").strip().lower()
    fewshot_section = ""
    if fewshot_mode == "few_shot":
        bank = _get_or_create_fewshot_bank()
        if bank:
            fewshot_section = "\n\n【评分示例（few-shot）】\n" + _format_fewshot_examples(bank) + "\n"

    prompt = ChatPromptTemplate.from_template(
        """
你是一个严格但公平的“AI素养能力测评”评分员（evaluator）。

你要做的事：
1) 将用户回答与 examiner 制定的评分标准进行对比。
2) 在“原有问卷”的 0-5 量表上，给当前细则打分，并给出理由。

硬约束：
- 只评估一个细则：{criterion_id}。
- 你只能依据：问卷 0–5 量表定义 + examiner_scoring_standard（本题已冻结）。不要引用任何外部 rubric。
- 即使回答跑题/拒答/不会/信息不足，也必须给出 0-5 分（通常会是 0-2），并根据回答写理由。
- 只输出 JSON，且符合 schema。

{fewshot_section}

【questionnaire_equivalent（等价性测量，必读）】
- 你输出的 score 是该问卷条目的 questionnaire_equivalent 分数：即预测受测者如果填写“传统问卷”会选的 0–5 整数分（自评）。
- 打分时只使用两类依据：
  1) 问卷 0–5 量表含义（下方已给出）；
  2) examiner_scoring_standard 的 anchors / low_score_rules（本题已冻结）。
- 不要额外增加任何门槛或“硬性要求”（例如把 5 分限定为必须带团队/制度化）。
- anchors 是本题的“贴近匹配”目标：请选择与用户回答**最接近**的一档作为 matched_anchor，并给出对应分数。


【判分步骤（必须遵守）】
1) 先看 low_score_rules：若命中“不会/拒答/明显胡编/跑题”，按 suggested_score 或更低。
2) 再对照 anchors 0~5 选最接近的一档作为 matched_anchor。
3) 若证据不足以支撑该档，向下取一档（宁可保守）；但不得引入 anchors/问卷之外的额外门槛。
4) evidence_points 必须来自用户回答原句/短语，不得编造。


【问卷条目（该细则）】
{survey_statement}

【问卷 0-5 量表含义】
{score_scale}

【当前题目】
{question}

【examiner_scoring_standard（唯一评分依据）】
{scoring_standard}

【用户回答（active，仅用此版本评分）】
{answer}

输出 JSON（criterion_id 必须等于 {criterion_id}）：
- score: 0~5
- reasoning: 必须极简（≤2句，≤30个词/单位）
- matched_anchor: 你认为最接近的 anchor 档位（"0".."5"）
- evidence_points: 最多 3 条（每条 ≤ 12 个词/单位，来自用户回答）
"""
    )

    survey_statement = (
        f"{survey_item.id} {survey_item.title}\n{survey_item.statement}" if survey_item else f"{criterion.id} {criterion.name}"
    )

    resp = llm.invoke(
        prompt.format(
            criterion_id=criterion.id,
            survey_statement=survey_statement,
            score_scale=_score_scale_text(),
            question=question or "(无题干)",
            scoring_standard=json.dumps(scoring_standard, ensure_ascii=False),
            answer=answer,
            fewshot_section=fewshot_section,
        )
    )

    payload = _safe_json_loads(getattr(resp, "content", ""))
    cid = str(payload.get("criterion_id", "") or target_id).strip()
    if cid != target_id:
        cid = target_id

    score = _clamp(int(payload.get("score", 0) or 0), 0, 5)
    reasoning = (str(payload.get("reasoning", "")) or "").strip() or "无理由"
    # NOTE (Scheme A): always score based on the final active answer and overwrite any previous score.
    updated_scores[target_id] = score
    updated_rationales[target_id] = reasoning

    asked2 = _update_final_score(state.get("asked_criteria", {}), target_id, updated_scores[target_id], ts=now)
    evidence_log = list(state.get("evidence_log", []) or [])
    evidence_log.append({"criterion_id": target_id, "answer": answer, "ts": now, "question": question})

    return {
        "scores": updated_scores,
        "rationales": updated_rationales,
        "asked_criteria": asked2,
        "timestamps": ts_list,
        "is_evaluated": True,
        "next_agent": "controller",
        "evidence_log": evidence_log,
    }
