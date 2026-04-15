# main.py

from __future__ import annotations

import streamlit as st
import uuid
import time

from langchain_core.messages import HumanMessage, AIMessage

from graph import create_graph
import config
from traditional_questionnaire import DOMAIN_ORDER, ITEMS, SCORE_SCALE, domain_stats_from_scores, total_score

st.set_page_config(page_title="AILA - AI素养评估系统", layout="wide")
st.title("🤖 AILA 多智能体评估系统 (Research Edition)")

# --- Session State 初始化 (全量字段) ---
defaults = {
    "scores": {},
    "rationales": {},
    "messages": [],
    "step": "init",
    "is_evaluated": False,
    "conversation_id": str(uuid.uuid4()),
    "current_criterion_id": None,
    "current_question": "",
    "asked_criteria": {},
    "diagnosis_tag": None,
    "diagnosis_payload": {"tag": "VAGUE", "rationale": "", "missing_info": [], "conflicts": []},
    "pending_followup_type": None,
    "vague_followup_used": False,
    "conflict_followup_used": 0,
    "user_info": "",
    "config_id": "plan_llm_v1",
    "timestamps": [],
    "version": config.APP_VERSION,
    "assessment_mode": "multiagent",  # multiagent | traditional
    # Plan + examiner outputs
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
    # Answer versioning (logic override)
    "current_turn_answer_versions": [],
    "current_turn_answer_active": "",
    "question_history": [],
    "current_question_start_index": 0,
    "evidence_log": [],
}

for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

if "graph" not in st.session_state:
    st.session_state.graph = create_graph()

# --- 侧边栏 ---
with st.sidebar:
    st.header("📊 实时实验数据")
    st.caption(f"Session ID: {st.session_state.conversation_id}")
    st.write(f"用户背景: {st.session_state.user_info if st.session_state.user_info else '未设置'}")
    st.info(f"当前模式: {st.session_state.config_id}")
    st.success(f"当前细则: {st.session_state.current_criterion_id or '未开始'}")
    st.caption(f"Version: {st.session_state.version}")

    if st.session_state.criterion_plan:
        with st.expander("查看 criterion_plan（顺序/理由）", expanded=False):
            st.write(st.session_state.criterion_plan)
            if st.session_state.criterion_plan_notes:
                st.caption(st.session_state.criterion_plan_notes)

    if st.session_state.scores:
        # 计算总分时排除 -1 (未考)
        total_score_value = sum([s for s in st.session_state.scores.values() if s != -1])
        st.metric("当前总分", total_score_value)

        with st.expander("查看详细评分 & 理由", expanded=True):
            for cid, score in st.session_state.scores.items():
                reason = st.session_state.rationales.get(cid, "无记录")

                display_score = f"{score}分" if score >= 0 else "未考"

                st.markdown(f"**{cid} ({display_score})**")
                if score >= 0:
                    st.caption(f"Reason: {reason}")
    else:
        st.write("暂无评分数据")

# --- 阶段 1: 初始化 ---
if st.session_state.step == "init":
    with st.form("info"):
        st.subheader("实验配置")
        u_info = st.text_input("请输入受测者背景（如：大二计算机学生）：", value="小学生")
        exp_config = st.text_input("配置标识 (用于日志)", value="plan_llm_v1")
        st.caption("出题顺序由 LLM 自动规划（criterion_plan），不再提供 random/level/domain 等策略选择。")

        mode = st.radio(
            "选择评测模式",
            options=["多智能体对话（开放式提问）", "传统问卷（0-5自评）"],
            index=0,
        )

        if st.form_submit_button("开始评估"):
            st.session_state.user_info = u_info
            st.session_state.config_id = exp_config

            if mode.startswith("传统问卷"):
                st.session_state.assessment_mode = "traditional"
                st.session_state.step = "traditional"

                # Initialize scores dict for all 22 items
                st.session_state.scores = {cid: 0 for cid in ITEMS.keys()}
                st.session_state.rationales = {}
                st.rerun()

            st.session_state.assessment_mode = "multiagent"
            st.session_state.step = "chatting"

            initial_state = {
                "messages": [],
                "user_info": u_info,
                "scores": {},
                "rationales": {},
                "next_agent": "controller",
                "is_evaluated": False,
                "current_question": "",
                "current_criterion_id": None,
                "asked_criteria": {},
                "conversation_id": st.session_state.conversation_id,
                "model_name": config.MODEL_NAME,
                "config_id": exp_config,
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

            with st.spinner("系统初始化 & 生成首题..."):
                events = st.session_state.graph.invoke(initial_state)
                for key in initial_state.keys():
                    if key in events:
                        st.session_state[key] = events[key]
                st.rerun()

# --- 传统问卷模式 ---
elif st.session_state.step == "traditional":
    st.subheader("🧾 AILA 传统问卷版（4领域/22题）")

    with st.expander("查看 0–5 分值含义", expanded=False):
        for k in range(0, 6):
            st.markdown(f"**{k}**：{SCORE_SCALE[k]}")

    # Render questionnaire
    with st.form("traditional_survey"):
        answers = {}
        for dom in DOMAIN_ORDER:
            st.markdown(f"### {dom}")
            for cid in sorted([k for k, it in ITEMS.items() if it.domain == dom]):
                it = ITEMS[cid]
                st.markdown(f"**{it.id} {it.title}**")
                st.caption(it.statement)
                answers[cid] = st.slider(
                    label=f"{it.id} 得分（0–5）",
                    min_value=0,
                    max_value=5,
                    value=int(st.session_state.scores.get(cid, 0)),
                    step=1,
                    key=f"traditional_{cid}",
                )

        if st.form_submit_button("提交问卷并计算得分"):
            st.session_state.scores = {cid: int(v) for cid, v in answers.items()}
            st.session_state.rationales = {}
            st.session_state.is_evaluated = True
            st.session_state.step = "finished"
            st.rerun()

# --- 阶段 2: 对话 ---
elif st.session_state.step == "chatting":
    for msg in st.session_state.messages:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(msg.content)

    prompt = st.chat_input("请输入回答...")

    if prompt:
        with st.chat_message("user"):
            st.write(prompt)

        current_msgs = st.session_state.messages
        current_msgs.append(HumanMessage(content=prompt))

        input_state = {
            "messages": current_msgs,
            "current_criterion_id": st.session_state.current_criterion_id,
            "current_question": st.session_state.current_question,
            "user_info": st.session_state.user_info,
            "scores": st.session_state.scores,
            "rationales": st.session_state.rationales,
            "asked_criteria": st.session_state.asked_criteria,
            "config_id": st.session_state.config_id,
            "conversation_id": st.session_state.conversation_id,
            "model_name": config.MODEL_NAME,
            "timestamps": st.session_state.timestamps,
            "version": st.session_state.version,
            "diagnosis_tag": st.session_state.diagnosis_tag,
            "diagnosis_payload": st.session_state.diagnosis_payload,
            "pending_followup_type": st.session_state.pending_followup_type,
            "vague_followup_used": st.session_state.vague_followup_used,
            "conflict_followup_used": st.session_state.conflict_followup_used,
            "next_agent": "controller",
            "is_evaluated": False,
            "criterion_plan": st.session_state.criterion_plan,
            "criterion_plan_created_at": st.session_state.criterion_plan_created_at,
            "criterion_plan_updated_at": st.session_state.criterion_plan_updated_at,
            "criterion_plan_notes": st.session_state.criterion_plan_notes,
            "candidate_questions": st.session_state.candidate_questions,
            "examiner_selected_question": st.session_state.examiner_selected_question,
            "examiner_scoring_standard": st.session_state.examiner_scoring_standard,
            "examiner_scoring_frozen": st.session_state.examiner_scoring_frozen,
            "examiner_scoring_for_criterion_id": st.session_state.examiner_scoring_for_criterion_id,
            "examiner_scoring_for_question": st.session_state.examiner_scoring_for_question,
            "current_turn_answer_versions": st.session_state.current_turn_answer_versions,
            "current_turn_answer_active": st.session_state.current_turn_answer_active,
            "question_history": st.session_state.question_history,
            "current_question_start_index": st.session_state.current_question_start_index,
            "evidence_log": st.session_state.evidence_log,
        }

        with st.spinner("AILA 正在思考与评估..."):
            events = st.session_state.graph.invoke(input_state, {"recursion_limit": 50})

            keys_to_sync = [
                "messages",
                "scores",
                "rationales",
                "current_criterion_id",
                "current_question",
                "asked_criteria",
                "diagnosis_tag",
                "diagnosis_payload",
                "pending_followup_type",
                "vague_followup_used",
                "conflict_followup_used",
                "is_evaluated",
                "timestamps",
                "criterion_plan",
                "criterion_plan_created_at",
                "criterion_plan_updated_at",
                "criterion_plan_notes",
                "candidate_questions",
                "examiner_selected_question",
                "examiner_scoring_standard",
                "examiner_scoring_frozen",
                "examiner_scoring_for_criterion_id",
                "examiner_scoring_for_question",
                "current_turn_answer_versions",
                "current_turn_answer_active",
                "question_history",
                "current_question_start_index",
                "evidence_log",
            ]

            for key in keys_to_sync:
                if key in events:
                    st.session_state[key] = events[key]

            if events.get("next_agent") == "end":
                st.session_state.step = "finished"

            st.rerun()

# --- 阶段 3: 结束 ---
elif st.session_state.step == "finished":
    st.success("评估结束！")

    # --- Domain breakdown ---
    if st.session_state.scores:
        stats = domain_stats_from_scores(st.session_state.scores)
        total, max_total = total_score(st.session_state.scores)

        st.subheader("📌 四个领域得分")
        cols = st.columns(4)
        for idx, dom in enumerate(DOMAIN_ORDER):
            with cols[idx]:
                st.metric(
                    label=f"{dom} 平均分",
                    value=round(float(stats[dom]["avg"]), 2),
                )
                st.caption(f"总分：{int(stats[dom]['total'])} / {int(stats[dom]['max_total'])}")

        st.metric("总分（22题）", f"{total} / {max_total}")

        with st.expander("查看 22 细则明细（题干 + 得分）", expanded=False):
            rows = []
            for dom in DOMAIN_ORDER:
                for cid in sorted([k for k, it in ITEMS.items() if it.domain == dom]):
                    it = ITEMS[cid]
                    rows.append(
                        {
                            "领域": dom,
                            "细则ID": cid,
                            "细则": it.title,
                            "得分": st.session_state.scores.get(cid, -1),
                            "题干": it.statement,
                        }
                    )
            st.dataframe(rows, use_container_width=True)

    st.json(
        {
            "meta": {
                "version": st.session_state.version,
                "conversation_id": st.session_state.conversation_id,
                "user_info": st.session_state.user_info,
                "config_id": st.session_state.config_id,
                "model_name": config.MODEL_NAME,
            },
            "scores": st.session_state.scores,
            "rationales": st.session_state.rationales,
            "asked_criteria": st.session_state.asked_criteria,
            "timestamps": st.session_state.timestamps,
        }
    )

    if st.button("重置系统 (开始新实验)"):
        st.session_state.clear()
        st.rerun()
