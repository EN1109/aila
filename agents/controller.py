# agents/controller.py

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate

import config
from knowledge import CRITERIA_DB, CRITERIA_IDS
from state import AgentState
from utils.llm import get_llm


DIAGNOSIS_SCHEMA: Dict[str, Any] = {
    "name": "aila_diagnosis_v1",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "tag": {"type": "string", "enum": ["VALID", "VAGUE", "CONFLICT"]},
            # Keep diagnosis outputs compact to avoid truncation in Structured Outputs.
            "rationale": {"type": "string", "maxLength": 240},
            "missing_info": {
                "type": "array",
                "maxItems": 3,
                "items": {"type": "string", "maxLength": 80},
            },
            "conflicts": {
                "type": "array",
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "prev_claim": {"type": "string", "maxLength": 120},
                        "new_claim": {"type": "string", "maxLength": 120},
                        "condition": {"type": "string", "maxLength": 80},
                        "why_exclusive": {"type": "string", "maxLength": 160},
                    },
                    "required": ["prev_claim", "new_claim", "condition", "why_exclusive"],
                },
            },
        },
        "required": ["tag", "rationale", "missing_info", "conflicts"],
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


def _build_history_snippets(state: AgentState, *, limit: int = 6) -> str:
    """Compact history for conflict checking.

Prefer `evidence_log` (final answers per criterion), fall back to last user messages.
"""

    log = list(state.get("evidence_log", []) or [])
    if log:
        rows: List[str] = []
        for item in log[-limit:]:
            cid = item.get("criterion_id")
            ans = (item.get("answer") or "").strip()
            if not ans:
                continue
            ans = ans.replace("\n", " ")
            rows.append(f"- ({cid}) {ans}")
        return "\n".join(rows) if rows else "(无)"

    msgs = list(state.get("messages", []) or [])
    humans = [m for m in msgs if getattr(m, "type", None) == "human"]
    rows = []
    for m in humans[-limit:]:
        t = (getattr(m, "content", "") or "").strip().replace("\n", " ")
        rows.append(f"- {t}")
    return "\n".join(rows) if rows else "(无)"


def _llm_diagnosis(*, state: AgentState, question: str, criterion_id: str, active_answer: str) -> Dict[str, Any]:
    criterion = CRITERIA_DB.get(criterion_id)
    criterion_name = criterion.name if criterion else ""
    criterion_desc = criterion.description if criterion else ""
    history = _build_history_snippets(state)

    prompt = ChatPromptTemplate.from_template(
        """
你是一个“对话式AI素养测评系统”的路由诊断器。

你只能输出 JSON（严格遵守 schema），并在以下三个标签中选择一个：
  - VALID: 信息足够，可以直接进行能力评分（即使回答跑题/不会/拒答，也仍然可以评分，只是分数会很低）。
  - VAGUE: 信息不足，无法据此判断能力水平；允许给一次补充机会。
  - CONFLICT: 与历史回答出现“同一事实在同一条件下的互斥断言”。

【额外优先级规则（非常重要）】
- 如果回答明确表示“不会/不了解/拒绝回答/没经验”，直接判 VALID（用于低分评分），不要判 VAGUE。
- 如果回答没有明确拒绝/不会，但也看不出“你本人通常能做到什么程度/是否独立完成/频率/真实例子”等自评证据（例如只是泛泛讲道理或第三人称描述），属于“缺信息”，优先判 VAGUE 以便追问补充。
- 只有在回答至少提供了一些可用于对齐能力档位的自评证据（哪怕很弱），才判 VALID。

【CONFLICT 的严格定义】
- 必须是同一主题/事实点，在相同条件下无法同时为真。
- 如果是“时间变了/条件变了/范围不同/补充说明”，不要判 CONFLICT。

【输入】
用户背景：{user_info}

当前细则：{criterion_id} / {criterion_name}
细则说明：{criterion_desc}

当前题目：{question}

用户最新有效回答（active）：
{active_answer}

历史回答摘要（用于冲突检查，可能包含不同细则）：
{history}

【输出要求】
1) 只输出 JSON
0) 输出必须极简：rationale ≤2句；missing_info ≤3条；conflicts ≤2组，每个字段尽量短。
2) 如果 tag=VAGUE：missing_info 给出 1-3 个最缺的要点（如“步骤/理由/例子/验证方法/边界与风险”）
3) 如果 tag=CONFLICT：conflicts 至少给出 1 组冲突对（prev_claim/new_claim/condition/why_exclusive）
4) 如果 tag=VALID：missing_info 与 conflicts 必须输出空数组
"""
    )

    llm = get_llm(mode="json_schema", json_schema=DIAGNOSIS_SCHEMA)
    resp = llm.invoke(
        prompt.format(
            user_info=state.get("user_info", ""),
            criterion_id=criterion_id,
            criterion_name=criterion_name,
            criterion_desc=criterion_desc,
            question=question or "",
            active_answer=active_answer or "",
            history=history or "(无)",
        )
    )

    payload = _safe_json_loads(getattr(resp, "content", ""))
    tag = (payload.get("tag") or "VAGUE").strip().upper()
    if tag not in {"VALID", "VAGUE", "CONFLICT"}:
        tag = "VAGUE"
    payload["tag"] = tag
    payload.setdefault("rationale", "")

    # Defensive: some providers may return null for array fields; coerce to list.
    mi = payload.get("missing_info")
    if not isinstance(mi, list):
        mi = []
    payload["missing_info"] = mi

    cf = payload.get("conflicts")
    if not isinstance(cf, list):
        cf = []
    payload["conflicts"] = cf
    if tag == "VALID":
        payload["missing_info"] = []
        payload["conflicts"] = []
    if tag == "VAGUE":
        payload["conflicts"] = []
    if tag == "CONFLICT":
        payload["missing_info"] = []
    return payload


def controller_node(state: AgentState) -> AgentState:
    scores: Dict[str, int] = state.get("scores", {})

    # 1) Cold start
    if not scores:
        now = time.time()
        return {
            "next_agent": "questioner",
            "scores": {cid: -1 for cid in CRITERIA_IDS},
            "rationales": {},
            "asked_criteria": {},
            "is_evaluated": False,
            "diagnosis_tag": None,
            "diagnosis_payload": {"tag": "VAGUE", "rationale": "", "missing_info": [], "conflicts": []},
            "pending_followup_type": None,
            "vague_followup_used": False,
            "conflict_followup_used": 0,
            "candidate_questions": [],
            "examiner_selected_question": "",
            "examiner_scoring_standard": {},
            "examiner_scoring_frozen": False,
            "examiner_scoring_for_criterion_id": None,
            "examiner_scoring_for_question": None,
            "criterion_plan": [],
            "criterion_plan_created_at": None,
            "criterion_plan_updated_at": None,
            "criterion_plan_notes": "",
            "question_history": [],
            "current_question_start_index": 0,
            "current_turn_answer_versions": [],
            "current_turn_answer_active": "",
            "timestamps": [now],
            "evidence_log": [],
        }

    # 2) After evaluation: next question or end
    if state.get("is_evaluated") is True:
        unscored = [k for k, v in scores.items() if v == -1]
        if not unscored:
            return {"next_agent": "end"}
        return {"next_agent": "questioner", "is_evaluated": False}

    # 3) Diagnose when user just replied
    messages = state.get("messages", []) or []
    last_message = messages[-1] if messages else None
    if last_message and getattr(last_message, "type", None) == "human":
        updates: Dict[str, Any] = {}
        now = time.time()

        ts_list = list(state.get("timestamps", []) or [])
        ts_list.append(now)
        updates["timestamps"] = ts_list

        criterion_id = state.get("current_criterion_id") or ""
        question = state.get("current_question", "")
        user_text = (getattr(last_message, "content", "") or "").strip()

        # --- versioned aggregation ---
        versions = list(state.get("current_turn_answer_versions", []) or [])
        prev_active = state.get("current_turn_answer_active", "")
        pending = state.get("pending_followup_type")

        def _supersede_last_active():
            for i in range(len(versions) - 1, -1, -1):
                if versions[i].get("status") == "active":
                    versions[i]["status"] = "superseded"
                    versions[i]["superseded_by"] = len(versions)
                    break

        if pending == "VAGUE" and prev_active:
            merged = f"{prev_active}\n\n补充：{user_text}".strip()
            _supersede_last_active()
            versions.append({"text": merged, "status": "active", "ts": now})
            active_answer = merged
        elif pending == "CONFLICT" and prev_active:
            _supersede_last_active()
            versions.append({"text": user_text, "status": "active", "ts": now})
            active_answer = user_text
        else:
            # normal first attempt or user overwrote without follow-up
            if versions:
                _supersede_last_active()
            versions.append({"text": user_text, "status": "active", "ts": now})
            active_answer = user_text

        updates["current_turn_answer_versions"] = versions
        updates["current_turn_answer_active"] = active_answer
        updates["pending_followup_type"] = None

        # --- diagnosis ---
        try:
            payload = _llm_diagnosis(state=state, question=question, criterion_id=criterion_id, active_answer=active_answer)
        except Exception as e:
            payload = {
                "tag": "VAGUE",
                "rationale": f"Diagnosis error: {e}",
                "missing_info": ["步骤", "例子"],
                "conflicts": [],
            }

        tag = payload.get("tag", "VAGUE")
        updates["diagnosis_tag"] = tag
        updates["diagnosis_payload"] = payload

        # --- routing ---
        if tag == "VALID":
            updates["next_agent"] = "evaluator"
            return updates

        if tag == "VAGUE":
            used = bool(state.get("vague_followup_used", False))
            if not used:
                updates["next_agent"] = "thinker"
                updates["vague_followup_used"] = True
                updates["pending_followup_type"] = "VAGUE"
                return updates
            updates["next_agent"] = "evaluator"
            return updates

        if tag == "CONFLICT":
            used_n = int(state.get("conflict_followup_used", 0) or 0)
            if used_n < int(config.MAX_CONFLICT_FOLLOWUP):
                updates["next_agent"] = "thinker"
                updates["conflict_followup_used"] = used_n + 1
                updates["pending_followup_type"] = "CONFLICT"
                return updates
            updates["next_agent"] = "evaluator"
            return updates

        updates["next_agent"] = "evaluator"
        return updates

    return {"next_agent": "questioner"}
