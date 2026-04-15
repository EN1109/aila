# state.py

from __future__ import annotations

from typing import Annotated, Dict, List, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AskedCriterionRecord(TypedDict, total=False):
    """Per-criterion trace metadata for analytics / research."""

    ask_count: int
    final_score: Optional[int]
    timestamps: List[float]


class AnswerVersion(TypedDict, total=False):
    text: str
    status: str  # "active" | "superseded"
    ts: float
    superseded_by: Optional[int]


class PlanItem(TypedDict, total=False):
    criterion_id: str
    reason: str


class CandidateQuestion(TypedDict, total=False):
    question: str
    intent: str
    expected_evidence: List[str]


class DiagnosisConflict(TypedDict, total=False):
    prev_claim: str
    new_claim: str
    condition: str
    why_exclusive: str


class DiagnosisPayload(TypedDict, total=False):
    tag: str
    rationale: str
    missing_info: List[str]
    conflicts: List[DiagnosisConflict]


class ExaminerScoringStandard(TypedDict, total=False):
    anchors: Dict[str, str]  # "0".."5"
    dimensions: List[Dict[str, str]]
    low_score_rules: List[Dict[str, object]]
    judge_checklist: List[str]


class AgentState(TypedDict, total=False):
    # --- 基础对话数据 ---
    messages: Annotated[List[BaseMessage], add_messages]
    user_info: str

    # --- 评估数据 ---
    scores: Dict[str, int]  # -1 未评
    rationales: Dict[str, str]

    # --- 当前题目 ---
    current_question: str
    current_criterion_id: Optional[str]

    # --- 路由 ---
    next_agent: str
    is_evaluated: bool

    # --- 元数据 ---
    conversation_id: str
    model_name: str
    version: str
    timestamps: List[float]
    asked_criteria: Dict[str, AskedCriterionRecord]

    # --- 规划 ---
    criterion_plan: List[PlanItem]
    criterion_plan_created_at: Optional[float]
    criterion_plan_updated_at: Optional[float]
    criterion_plan_notes: str

    # --- 出题候选/考官标准 ---
    candidate_questions: List[CandidateQuestion]
    examiner_selected_question: str
    examiner_scoring_standard: ExaminerScoringStandard
    examiner_scoring_frozen: bool
    examiner_scoring_for_criterion_id: Optional[str]
    examiner_scoring_for_question: Optional[str]

    # --- 诊断 ---
    diagnosis_tag: Optional[str]  # VALID | VAGUE | CONFLICT
    diagnosis_payload: DiagnosisPayload
    pending_followup_type: Optional[str]  # None | "VAGUE" | "CONFLICT"
    vague_followup_used: bool
    conflict_followup_used: int

    # --- 当前题答案版本化（逻辑覆盖） ---
    current_turn_answer_versions: List[AnswerVersion]
    current_turn_answer_active: str

    # --- 记录每题对应细则（内部标注/研究） ---
    question_history: List[Dict[str, object]]
    current_question_start_index: int
    evidence_log: List[Dict[str, object]]