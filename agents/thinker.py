# agents/thinker.py

from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

import config
from state import AgentState
from utils.llm import get_llm


def _compact_list(items: List[str], *, max_items: int = 3) -> str:
    xs = [str(x).strip() for x in (items or []) if str(x).strip()]
    xs = xs[:max_items]
    if not xs:
        return ""
    return "、".join(xs)


def thinker_node(state: AgentState) -> AgentState:
    """Generate a single follow-up.

Tags:
  - VAGUE: allow exactly one补问机会（controller enforces).
  - CONFLICT: clarify mutually exclusive claims and ask user to provide the final version.
  """

    tag = (state.get("diagnosis_tag") or "VAGUE").upper()
    payload: Dict[str, Any] = state.get("diagnosis_payload", {}) or {}
    current_q = state.get("current_question", "") or state.get("examiner_selected_question", "") or ""

    # Latest user message
    last_user = ""
    msgs = list(state.get("messages", []) or [])
    if msgs and getattr(msgs[-1], "type", None) == "human":
        last_user = (getattr(msgs[-1], "content", "") or "").strip()

    if tag == "CONFLICT":
        conflicts = payload.get("conflicts", []) if isinstance(payload.get("conflicts"), list) else []
        first = conflicts[0] if conflicts else {}
        prev_claim = str(first.get("prev_claim", ""))
        new_claim = str(first.get("new_claim", ""))
        condition = str(first.get("condition", ""))

        base = (
            "我注意到你现在的说法和你之前的说法存在冲突（同一条件下互斥）。\n"
            f"- 之前：{prev_claim}\n"
            f"- 现在：{new_claim}\n"
        )
        if condition:
            base += f"条件/场景：{condition}\n"
        base += (
            "请你澄清一下：\n"
            "1) 在这个同一条件下，哪个说法才是你最终想表达的？（或说明条件其实不同）\n"
            "2) 请用一句话给出你的【最终版本表述】（系统会用它覆盖旧说法）。"
        )

        llm = get_llm(mode="text")
        prompt = ChatPromptTemplate.from_template(
            """
你是友善的AI助教，正在帮助受测者澄清前后矛盾的表述。
当前题目：{question}
用户最新回答：{user_msg}

请把下面的追问改写得更自然、礼貌、简短，保持信息不丢失：
{template}

只输出改写后的追问。
"""
        )
        try:
            resp = llm.invoke(prompt.format(question=current_q, user_msg=last_user, template=base))
            followup = (resp.content or "").strip() or base
        except Exception:
            followup = base

        return {
            "messages": [AIMessage(content=followup)],
            "next_agent": "wait_user_input",
            "is_evaluated": False,
        }

    # default: VAGUE
    missing = payload.get("missing_info", []) if isinstance(payload.get("missing_info"), list) else []
    missing_text = _compact_list([str(x) for x in missing], max_items=3)

    base = "你的回答信息还不够，我需要你再补充一点。"
    if missing_text:
        base += f"请重点补充：{missing_text}。"
    else:
        base += "请补充具体做法（步骤/理由/例子），让我能判断你的能力水平。"
    base += "\n请尽量用 2-3 个要点回答，并给一个具体例子。"

    llm = get_llm(mode="text")
    prompt = ChatPromptTemplate.from_template(
        """
你是一个引导用户深入思考的AI助教。
当前问题：{question}
用户回答：{user_msg}

请把下面追问改写得更自然、更像真人助教（1-2句为佳）：
{template}

只输出追问内容。
"""
    )

    try:
        resp = llm.invoke(prompt.format(question=current_q, user_msg=last_user, template=base))
        followup = (resp.content or "").strip() or base
    except Exception:
        followup = base

    return {
        "messages": [AIMessage(content=followup)],
        "next_agent": "wait_user_input",
        "is_evaluated": False,
    }
