"""smoke_test_runner.py

Deterministic smoke tests for the latest plan-based AILA agent system.

By default this runner enables a deterministic mock LLM:
    AILA_USE_MOCK_LLM=1

Scenarios:
1) VALID -> evaluator -> next question
2) VAGUE -> thinker(一次补问) -> VALID -> evaluator
3) CONFLICT -> thinker(澄清) -> VALID -> evaluator
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Dict

from langchain_core.messages import HumanMessage

import config
from graph import create_graph


def _make_initial_state(*, user_info: str, config_id: str = "plan_llm_v1") -> Dict[str, Any]:
    return {
        "messages": [],
        "user_info": user_info,
        "scores": {},
        "rationales": {},
        "next_agent": "controller",
        "is_evaluated": False,
        "current_question": "",
        "current_criterion_id": None,
        "asked_criteria": {},
        "conversation_id": str(uuid.uuid4()),
        "model_name": config.MODEL_NAME,
        "config_id": config_id,
        "timestamps": [time.time()],
        "version": config.APP_VERSION,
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


def _run_user_turn(graph, state: Dict[str, Any], user_text: str) -> Dict[str, Any]:
    msgs = list(state.get("messages", []))
    msgs.append(HumanMessage(content=user_text))

    input_state = dict(state)
    input_state["messages"] = msgs
    input_state["next_agent"] = "controller"
    input_state["is_evaluated"] = False
    return graph.invoke(input_state, {"recursion_limit": 50})


def _print_last_messages(state: Dict[str, Any], n: int = 4) -> None:
    msgs = list(state.get("messages", []))
    for m in msgs[-n:]:
        role = getattr(m, "type", "?")
        print(f"[{role}] {getattr(m, 'content', '')}")


def scenario_1_valid(graph) -> None:
    print("\n=== Scenario 1: VALID -> evaluator -> next question ===")
    s0 = _make_initial_state(user_info="测试用户")
    s1 = graph.invoke(s0)
    _print_last_messages(s1, n=2)

    s2 = _run_user_turn(graph, s1, "【TAG=VALID】我会先说明步骤，再举例说明，并解释为什么这样做。")
    _print_last_messages(s2, n=6)
    scored = {k: v for k, v in (s2.get("scores", {}) or {}).items() if v != -1}
    print("Scored items:", scored)


def scenario_2_vague_then_valid(graph) -> None:
    print("\n=== Scenario 2: VAGUE -> thinker -> VALID -> evaluator ===")
    s0 = _make_initial_state(user_info="测试用户")
    s1 = graph.invoke(s0)
    _print_last_messages(s1, n=2)

    s2 = _run_user_turn(graph, s1, "【TAG=VAGUE】差不多吧。")
    _print_last_messages(s2, n=6)

    s3 = _run_user_turn(graph, s2, "【TAG=VALID】补充：我会列出2-3步，并举一个真实例子说明怎么验证结果。")
    _print_last_messages(s3, n=8)
    scored = {k: v for k, v in (s3.get("scores", {}) or {}).items() if v != -1}
    print("Scored items:", scored)


def scenario_3_conflict_then_clarify(graph) -> None:
    print("\n=== Scenario 3: CONFLICT -> thinker -> VALID -> evaluator ===")
    s0 = _make_initial_state(user_info="测试用户")
    s1 = graph.invoke(s0)
    _print_last_messages(s1, n=2)

    s2 = _run_user_turn(graph, s1, "【TAG=CONFLICT】我从不使用AI，但我每天都用ChatGPT写作业。")
    _print_last_messages(s2, n=6)

    s3 = _run_user_turn(
        graph,
        s2,
        "【TAG=VALID】澄清：我以前不用AI，但最近每天用ChatGPT辅助写作业。最终表述：我现在几乎每天用AI辅助学习。",
    )
    _print_last_messages(s3, n=8)
    scored = {k: v for k, v in (s3.get("scores", {}) or {}).items() if v != -1}
    print("Scored items:", scored)


def main() -> None:
    os.environ.setdefault("AILA_USE_MOCK_LLM", "1")
    graph = create_graph()
    scenario_1_valid(graph)
    scenario_2_vague_then_valid(graph)
    scenario_3_conflict_then_clarify(graph)
    print("\nSMOKE TEST DONE ✅")


if __name__ == "__main__":
    main()
