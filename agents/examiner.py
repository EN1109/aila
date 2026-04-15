# agents/examiner.py

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

import config
from knowledge import CRITERIA_DB
from traditional_questionnaire import ITEMS as SURVEY_ITEMS, SCORE_SCALE
from state import AgentState
from utils.llm import get_llm


EXAMINER_SCHEMA: Dict[str, Any] = {
    "name": "aila_examiner_select_and_standard_v1",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "criterion_id": {"type": "string"},
            "selected_question": {"type": "string", "maxLength": 240},
            "selection_reason": {"type": "string", "maxLength": 240},
            "scoring_standard": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "anchors": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            # Keep anchors short; long anchors increase truncation risk.
                            "0": {"type": "string", "maxLength": 180},
                            "1": {"type": "string", "maxLength": 180},
                            "2": {"type": "string", "maxLength": 180},
                            "3": {"type": "string", "maxLength": 180},
                            "4": {"type": "string", "maxLength": 180},
                            "5": {"type": "string", "maxLength": 180},
                        },
                        "required": ["0", "1", "2", "3", "4", "5"],
                    },
                    "dimensions": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "name": {"type": "string"},
                                "what_to_look_for": {"type": "string", "maxLength": 200},
                            },
                            "required": ["name", "what_to_look_for"],
                        },
                    },
                    "low_score_rules": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 3,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "pattern": {"type": "string"},
                                "suggested_score": {"type": "integer", "minimum": 0, "maximum": 5},
                            },
                            "required": ["pattern", "suggested_score"],
                        },
                    },
                    "judge_checklist": {
                        "type": "array",
                        "minItems": 3,
                        "maxItems": 5,
                        "items": {"type": "string", "maxLength": 80},
                    },
                },
                "required": ["anchors", "dimensions", "low_score_rules", "judge_checklist"],
            },
        },
        "required": ["criterion_id", "selected_question", "selection_reason", "scoring_standard"],
    },
}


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


def _format_candidates(candidates: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for i, c in enumerate(candidates, start=1):
        q = (c.get("question") or "").strip()
        intent = (c.get("intent") or "").strip()
        ev = c.get("expected_evidence") or []
        ev_text = ", ".join([str(x) for x in ev]) if isinstance(ev, list) else str(ev)
        lines.append(f"候选{i}：{q}\n- intent: {intent}\n- expected_evidence: {ev_text}")
    return "\n\n".join(lines) if lines else "(无候选题)"


def examiner_node(state: AgentState) -> AgentState:
    """Select the best question and generate frozen scoring standard.

Key requirements:
  - Examiner creates the *only* scoring standard (anchors) for the question.
  - Standard must be generated once and then frozen for this question.
  - Test build: show current criterion id to the user.
  - Reset per-question answer buffers and follow-up flags.
  """

    cid = state.get("current_criterion_id")
    if not cid or cid not in CRITERIA_DB:
        return {"next_agent": "end"}

    criterion = CRITERIA_DB[cid]
    survey_item = SURVEY_ITEMS.get(cid)
    survey_statement = (getattr(survey_item, 'statement', '') or '').strip() if survey_item else ''
    score_scale = "\n".join([f"{k} = {SCORE_SCALE[k]}" for k in sorted(SCORE_SCALE.keys())])
    candidates = list(state.get("candidate_questions", []) or [])

    # If already frozen for the same criterion & same question, do NOT regenerate.
    frozen = bool(state.get("examiner_scoring_frozen", False))
    if (
        frozen
        and state.get("examiner_selected_question")
        and state.get("examiner_scoring_standard")
        and state.get("examiner_scoring_for_criterion_id") == cid
        and state.get("examiner_scoring_for_question") == state.get("examiner_selected_question")
    ):
        selected_q = state.get("examiner_selected_question")
        question_to_user = selected_q
        if config.SHOW_CRITERION_ID_TO_USER:
            question_to_user = f"[当前细则：{cid}]\n{selected_q}"
        return _emit_question_and_reset(state, cid=cid, question_text=question_to_user, raw_question=selected_q)

    llm = get_llm(mode="json_schema", json_schema=EXAMINER_SCHEMA)
    prompt = ChatPromptTemplate.from_template(
        """
你是一个“AI素养能力测评”的考官（examiner）。你需要完成两件事：
1) 从候选题中选择 1 个最好的题目（必要时可轻微润色，但不能换考点）。
2) 为该题目制定 0~5 的评分标准（anchors），作为本题唯一评分依据。

重要：本系统不是要求用户答出正确答案，而是要合理评估其能力水平。

硬约束：
- 你必须只输出 JSON，且符合 schema。
- criterion_id 必须等于 {criterion_id}。

表达建议（非硬性限制）：
- 输出必须极简：selection_reason ≤ 2 句；每个 anchor ≤ 30 个词/单位；what_to_look_for ≤ 1 句；checklist 每条 ≤ 12 个词/单位。
- anchors / dimensions / low_score_rules / judge_checklist 尽量简洁但具体
- anchors 需要是“可观察、可执行”的回答特征，避免空泛形容词。
- 必须包含对“跑题/乱答/拒答/不会”等情况的低分规则（low_score_rules）。
- scoring_standard 一旦生成将被冻结；不要在后续追问中改变标准。



【用户背景】
{user_info}

【问卷条目（本题必须对齐该条陈述，不要扩展新考点）】
{survey_statement}

【问卷 0-5 量表含义（必须用于 anchors 的语义对齐）】
{score_scale}

【出题风格硬约束（为与传统问卷对齐）】
- selected_question 必须是对上面问卷条目的口语化“自评访谈式提问”，核心是问“你通常能做到什么程度/多频繁/是否独立完成”。
- 避免把问题写成知识问答或教学题（例如纯问“你如何评估…”）；要让受测者描述“自己平时怎么做/是否做过/做到什么水平”。
- 题目可以要求给1个真实例子，但必须允许受测者回答“没做过/不确定/不会”。

【低分规则要求（必须包含一条）】
- 如果回答明显是泛泛常识/假设性陈述，没有任何第一人称经历或可核验证据：建议分数应为 1-2。

【评估细则】
- criterion_id: {criterion_id}
- domain: {domain}
- name: {name}
- description: {description}

【候选题】
{candidates}

请输出：
- selected_question: 最终题干（清晰、口语化、贴合背景）
- selection_reason: 为什么它最能区分能力水平
- scoring_standard:
  - anchors: 0~5 每一档“典型回答特征/示例回答大纲”（简洁但具体）
  - dimensions: 2-3 个判分维度（例如：概念理解/方法步骤/验证反思/风险边界/结合情境等）
  - low_score_rules: 至少 2 条（如：明确说不会->0；明显胡编或长篇跑题->0/1）
  - judge_checklist: 3-5条简短检查点
"""
    )

    resp = llm.invoke(
        prompt.format(
            user_info=state.get("user_info", ""),
            survey_statement=survey_statement,
            score_scale=score_scale,
            criterion_id=criterion.id,
            domain=criterion.domain,
            name=criterion.name,
            description=criterion.description,
            candidates=_format_candidates(candidates),
        )
    )

    payload = _safe_json_loads(getattr(resp, "content", ""))
    selected_q = (payload.get("selected_question") or "").strip()
    if not selected_q:
        selected_q = (candidates[0].get("question") if candidates else "") or f"请结合你的真实情境，谈谈你在\"{criterion.name}\"方面会怎么做？为什么？"
        selected_q = str(selected_q).strip()

    scoring_standard = payload.get("scoring_standard") if isinstance(payload.get("scoring_standard"), dict) else {}

    updates: Dict[str, Any] = {
        "current_question": selected_q,
        "examiner_selected_question": selected_q,
        "examiner_scoring_standard": scoring_standard,
        "examiner_scoring_frozen": True,
        "examiner_scoring_for_criterion_id": cid,
        "examiner_scoring_for_question": selected_q,
    }

    question_to_user = selected_q
    if config.SHOW_CRITERION_ID_TO_USER:
        question_to_user = f"[当前细则：{cid}]\n{selected_q}"

    updates.update(_emit_question_and_reset(state, cid=cid, question_text=question_to_user, raw_question=selected_q))
    return updates


def _emit_question_and_reset(state: AgentState, *, cid: str, question_text: str, raw_question: str) -> Dict[str, Any]:
    start_index = len(state.get("messages", []) or [])
    now = time.time()

    ts_list = list(state.get("timestamps", []) or [])
    ts_list.append(now)

    history = list(state.get("question_history", []) or [])
    history.append({"criterion_id": cid, "message_index": start_index, "question": raw_question, "ts": now})

    return {
        "messages": [AIMessage(content=question_text)],
        "current_question_start_index": start_index,
        "question_history": history,
        "timestamps": ts_list,
        "is_evaluated": False,
        "next_agent": "wait_user_input",
        # reset per-question interaction flags
        "diagnosis_tag": None,
        "diagnosis_payload": {"tag": "VAGUE", "rationale": "", "missing_info": [], "conflicts": []},
        "pending_followup_type": None,
        "vague_followup_used": False,
        "conflict_followup_used": 0,
        # reset answers
        "current_turn_answer_versions": [],
        "current_turn_answer_active": "",
    }
