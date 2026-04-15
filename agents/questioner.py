# agents/questioner.py

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate

import config
from knowledge import CRITERIA_DB
from state import AgentState
from utils.llm import get_llm


PLAN_SCHEMA: Dict[str, Any] = {
    "name": "aila_criterion_plan_v1",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "plan": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "criterion_id": {"type": "string"},
                        "reason": {"type": "string", "maxLength": 120},
                    },
                    "required": ["criterion_id", "reason"],
                },
            },
            "notes": {"type": "string", "maxLength": 240},
        },
        "required": ["plan", "notes"],
    },
}


CANDIDATES_SCHEMA: Dict[str, Any] = {
    "name": "aila_question_candidates_v2",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "criterion_id": {"type": "string"},
            "candidates": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "question": {"type": "string", "maxLength": 220},
                        "intent": {"type": "string", "maxLength": 120},
                        "expected_evidence": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": 3,
                            "items": {"type": "string", "maxLength": 80},
                        },
                    },
                    "required": ["question", "intent", "expected_evidence"],
                },
            },
        },
        "required": ["criterion_id", "candidates"],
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


def _conversation_excerpt(state: AgentState, *, max_turns: int = 10) -> str:
    """Short excerpt for planning / question design."""

    msgs = list(state.get("messages", []) or [])
    tail = msgs[-max_turns:]
    lines: List[str] = []
    for m in tail:
        role = "用户" if getattr(m, "type", None) == "human" else "系统"
        content = (getattr(m, "content", "") or "").strip()
        if not content:
            continue
        lines.append(f"{role}：{content}")
    return "\n".join(lines) if lines else "(暂无对话)"


def _criteria_table(unscored_ids: List[str]) -> str:
    rows = []
    for cid in unscored_ids:
        c = CRITERIA_DB[cid]
        # NOTE: For planning we intentionally omit long descriptions to keep the output short
        # and to reduce the chance that the model copies long text into reasons/notes.
        rows.append({"id": c.id, "domain": c.domain, "name": c.name})
    return json.dumps(rows, ensure_ascii=False)


def _generate_plan(state: AgentState, unscored_ids: List[str]) -> Dict[str, Any]:
    llm = get_llm(mode="json_schema", json_schema=PLAN_SCHEMA)
    prompt = ChatPromptTemplate.from_template(
        """
你是一个“对话式AI素养能力测评”的出题规划师。

你的任务：为本次测评生成一个完整的出题顺序计划（criterion_plan）。

硬约束（必须遵守）：
1) 你只能从 unscored_ids 中选择细则编号，不能输出集合外 id。
2) 计划必须覆盖全部 unscored_ids，且不允许重复。
3) 输出必须是 JSON，且符合 schema。

表达建议（非硬性限制）：
- 输出必须极简：每条 reason ≤ 12 个词/单位；notes ≤ 2 句。
- 不要复制细则长段描述。
- 不要输出任何与 schema 无关的字段、前后缀说明或 Markdown。

规划目标：
- 根据用户背景和已有对话，形成结构化、有逻辑的测评顺序。
- 先问更贴合背景、能快速建立能力画像的细则；之后再覆盖剩余细则。
- 注意 4 个 domain 的结构，但不必平均分配。

【用户背景】
{user_info}

【最近对话摘录】
{excerpt}

【unscored_ids】
{unscored_ids}

【可选细则定义表（JSON数组，每项含 id/domain/name）】
{criteria_table}

请输出：
- plan: 一个数组，顺序即出题顺序，每项包含 criterion_id 和一句 reason。
- notes: 一段总体规划思路说明。
"""
    )
    resp = llm.invoke(
        prompt.format(
            user_info=state.get("user_info", ""),
            excerpt=_conversation_excerpt(state),
            unscored_ids=json.dumps(unscored_ids, ensure_ascii=False),
            criteria_table=_criteria_table(unscored_ids),
        )
    )
    return _safe_json_loads(getattr(resp, "content", ""))


def _generate_candidates(state: AgentState, *, criterion_id: str) -> Dict[str, Any]:
    c = CRITERIA_DB[criterion_id]
    llm = get_llm(mode="json_schema", json_schema=CANDIDATES_SCHEMA)
    prompt = ChatPromptTemplate.from_template(
        """
你是一个“对话式能力测评系统”的出题人。

目标：只出 3 道候选开放题（为了速度与稳定性），让考官从中选择最能区分 0~5 能力水平的一题。

重要原则：
- 不要求用户“答对标准答案”，而是让不同水平的人能呈现明显差异。
- 题目要贴合用户背景与真实场景，可让用户描述做法、理由、步骤、验证方法、风险边界等证据。
- 不要在题干里泄露评分标准。

【输出要求】
- candidates 固定 3 题（为了速度与一致性）
- 每题尽量简洁：question ≤ 2 句；intent ≤ 12 个词/单位；expected_evidence 每项 ≤ 8 个词/单位
- 只输出 JSON，禁止任何额外文字

【用户背景】
{user_info}

【最近对话摘录】
{excerpt}

【评估细则】
- criterion_id: {criterion_id}
- domain: {domain}
- name: {name}
- description: {description}

输出 JSON：
- criterion_id 必须等于 {criterion_id}
- candidates 为数组（必须为3项），每项包含：
  - question
  - intent
  - expected_evidence（2~3个短要点）
"""
    )
    resp = llm.invoke(
        prompt.format(
            user_info=state.get("user_info", ""),
            excerpt=_conversation_excerpt(state),
            criterion_id=c.id,
            domain=c.domain,
            name=c.name,
            description=c.description,
        )
    )
    return _safe_json_loads(getattr(resp, "content", ""))


def _touch_asked(asked: Dict[str, Dict[str, Any]], cid: str) -> Dict[str, Dict[str, Any]]:
    asked2 = dict(asked)
    rec = dict(asked2.get(cid, {}))
    rec["ask_count"] = int(rec.get("ask_count", 0)) + 1
    ts = list(rec.get("timestamps") or [])
    ts.append(time.time())
    rec["timestamps"] = ts
    rec.setdefault("final_score", None)
    asked2[cid] = rec
    return asked2


def questioner_node(state: AgentState) -> AgentState:
    scores = state.get("scores", {})
    unscored_ids = [cid for cid, v in scores.items() if v == -1]
    if not unscored_ids:
        return {"next_agent": "end"}

    now = time.time()
    plan = list(state.get("criterion_plan", []) or [])
    plan_ids = [p.get("criterion_id") for p in plan if p.get("criterion_id")]
    plan_set = set(plan_ids)
    unscored_set = set(unscored_ids)

    # Generate plan once at the beginning. After that, keep the original plan order and
    # simply skip already-scored criteria. Refresh only if the plan is missing any unscored id.
    plan_needs_refresh = (not plan) or (not unscored_set.issubset(plan_set))
    updates: Dict[str, Any] = {}

    if plan_needs_refresh:
        payload = _generate_plan(state, unscored_ids)
        plan_new = payload.get("plan", []) if isinstance(payload.get("plan"), list) else []

        cleaned: List[Dict[str, str]] = []
        seen: set[str] = set()
        for item in plan_new:
            cid = (item.get("criterion_id") or "").strip()
            if cid in unscored_set and cid not in seen:
                cleaned.append({"criterion_id": cid, "reason": str(item.get("reason", ""))})
                seen.add(cid)
        for cid in unscored_ids:
            if cid not in seen:
                cleaned.append({"criterion_id": cid, "reason": "(fallback) ensure coverage"})
                seen.add(cid)

        updates["criterion_plan"] = cleaned
        if state.get("criterion_plan_created_at") is None:
            updates["criterion_plan_created_at"] = now
        else:
            updates["criterion_plan_updated_at"] = now
        updates["criterion_plan_notes"] = str(payload.get("notes", ""))
        plan = cleaned

    # Pick next criterion from plan
    target_id = None
    for item in plan:
        cid = item.get("criterion_id")
        if cid in unscored_set:
            target_id = cid
            break
    if not target_id:
        target_id = unscored_ids[0]

    cand_payload = _generate_candidates(state, criterion_id=target_id)
    candidates = cand_payload.get("candidates", []) if isinstance(cand_payload.get("candidates"), list) else []
    cleaned_candidates: List[Dict[str, Any]] = []
    for c in candidates[:3]:
        q = (c.get("question") or "").strip()
        if not q:
            continue
        cleaned_candidates.append(
            {
                "question": q,
                "intent": str(c.get("intent", "")).strip(),
                "expected_evidence": list(c.get("expected_evidence", []) or []),
            }
        )

    if len(cleaned_candidates) < 3:
        crit = CRITERIA_DB[target_id]
        cleaned_candidates = [
            {
                "question": f"请结合你的真实情境，谈谈你在\"{crit.name}\"方面会怎么做？请说清楚理由，并举例。",
                "intent": "用具体情境观察其做法与理由",
                "expected_evidence": ["做法步骤", "理由", "例子"],
            },
            {
                "question": f"如果你用AI完成与\"{crit.name}\"相关的任务，你会如何验证或检查结果？",
                "intent": "观察其评估/验证意识",
                "expected_evidence": ["验证方法", "标准", "风险"],
            },
            {
                "question": "描述一次你（或你设想）使用AI遇到问题的经历，你怎么发现并改进？",
                "intent": "观察反思与迭代",
                "expected_evidence": ["发现问题", "调整策略", "改进结果"],
            },
        ]

    asked = _touch_asked(state.get("asked_criteria", {}) or {}, target_id)

    updates.update(
        {
            "current_criterion_id": target_id,
            "candidate_questions": cleaned_candidates,
            "asked_criteria": asked,
            "next_agent": "examiner",
            "is_evaluated": False,
            # new criterion => examiner must regenerate & freeze a fresh standard
            "examiner_scoring_frozen": False,
        }
    )
    return updates
