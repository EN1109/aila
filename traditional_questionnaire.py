# traditional_questionnaire.py
"""Traditional (self-report) questionnaire for AILA.

This module keeps the *exact* 4-domain / 22-item statements from
`AILA_传统问卷_4领域22细则.docx` so they can be:

1) rendered in Streamlit (traditional survey mode)
2) used in batch benchmarking (LLM-simulated personas)

The item ids are aligned with the multi-agent system criteria ids:
    1.1–1.7, 2.1–2.5, 3.1–3.5, 4.1–4.5
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class SurveyItem:
    id: str
    domain: str
    title: str
    statement: str


# 0–5 rubric (from the questionnaire docx)
SCORE_SCALE: Dict[int, str] = {
    0: "完全不会 / 完全不了解",
    1: "听说过或有模糊印象，但说不清、做不出来",
    2: "在示例或提示下能做出基本做法",
    3: "能独立完成基本做法",
    4: "能给出清晰步骤或理由，并能举例说明",
    5: "在 4 的基础上还能补充边界、风险、权衡，或提出改进方案（更全面、更可执行）",
}


DOMAIN_ORDER: List[str] = [
    "参与 AI",
    "利用 AI 创造",
    "管理 AI",
    "设计 AI",
]


ITEMS: Dict[str, SurveyItem] = {
    # --- 领域一：参与 AI (Engaging with AI) ---
    "1.1": SurveyItem(
        id="1.1",
        domain="参与 AI",
        title="识别 AI 的角色与影响",
        statement="我能识别日常工具或应用中哪些功能在使用 AI，并说明它如何影响我的选择或行为。",
    ),
    "1.2": SurveyItem(
        id="1.2",
        domain="参与 AI",
        title="评估 AI 输出",
        statement="面对 AI 给出的答案或结论，我会保持质疑，并能提出可操作的方法验证其准确性或公平性。",
    ),
    "1.3": SurveyItem(
        id="1.3",
        domain="参与 AI",
        title="检查预测性 AI 的推荐",
        statement="我理解推荐算法可能带来信息茧房或视角局限，并能解释推荐并非“绝对客观”，且能提出避免被推荐左右的做法。",
    ),
    "1.4": SurveyItem(
        id="1.4",
        domain="参与 AI",
        title="解释 AI 如何放大社会偏见",
        statement="我能举例说明 AI 偏见可能来自数据或算法设计，并解释它如何对特定群体造成不利后果。",
    ),
    "1.5": SurveyItem(
        id="1.5",
        domain="参与 AI",
        title="描述 AI 的能源消耗",
        statement="我了解 AI 训练或运行依赖算力与数据中心，会带来能耗与环境成本，并能说明这种代价大致来自哪里。",
    ),
    "1.6": SurveyItem(
        id="1.6",
        domain="参与 AI",
        title="分析 AI 使用是否符合伦理",
        statement="在监控、内容审核等场景下，我能从隐私、人权、道德等角度评估使用 AI 是否恰当，并说明理由与风险点。",
    ),
    "1.7": SurveyItem(
        id="1.7",
        domain="参与 AI",
        title="连接 AI 的社会影响与其技术能力",
        statement="我能把 AI 的技术特性（如优化目标、训练数据、可预测性/可解释性）与现实社会现象之间建立逻辑联系（例如：为何会这样影响行为或资源分配）。",
    ),

    # --- 领域二：利用 AI 创造 (Creating with AI) ---
    "2.1": SurveyItem(
        id="2.1",
        domain="利用 AI 创造",
        title="利用 AI 探索新视角",
        statement="我会用 AI 主动生成不同立场、反方观点或新想法来拓展思路，而不是只让它给“标准答案”。",
    ),
    "2.2": SurveyItem(
        id="2.2",
        domain="利用 AI 创造",
        title="多模态可视化与原型设计",
        statement="我能结合文本、图像、音频等不同类型的 AI 工具进行表达、可视化或原型设计（如配图、演示结构、概念草图等）。",
    ),
    "2.3": SurveyItem(
        id="2.3",
        domain="利用 AI 创造",
        title="协作迭代与反馈",
        statement="我理解并会与生成式 AI 多轮迭代：根据输出结果调整指令、给反馈、逐步优化，直到满足目标。",
    ),
    "2.4": SurveyItem(
        id="2.4",
        domain="利用 AI 创造",
        title="内容真实性与知识产权",
        statement="我能区分 AI 生成与人类原创的边界，并对版权归属、学术诚信、引用标注等问题有清晰判断与做法。",
    ),
    "2.5": SurveyItem(
        id="2.5",
        domain="利用 AI 创造",
        title="非拟人化地解释 AI",
        statement="我能用“统计学习、预测、模式匹配”等更准确的方式解释 AI 运作，避免把它说成“有情感、有意识、它想要什么”。",
    ),

    # --- 领域三：管理 AI (Managing AI) ---
    "3.1": SurveyItem(
        id="3.1",
        domain="管理 AI",
        title="决定是否使用 AI",
        statement="面对具体任务，我能根据任务性质（是否高风险高准确性要求、是否涉及隐私、是否需要情感共鸣等）判断是否应使用 AI。",
    ),
    "3.2": SurveyItem(
        id="3.2",
        domain="管理 AI",
        title="问题分解",
        statement="我能把复杂任务分解，并明确哪些部分适合交给 AI 提效，哪些部分必须由人完成或把关，而不是全盘交给 AI。",
    ),
    "3.3": SurveyItem(
        id="3.3",
        domain="管理 AI",
        title="提示工程（Prompt Engineering）",
        statement="我能写出结构清晰的提示词：包含目标、背景、约束条件、输出格式与评价标准，使 AI 更稳定地产出想要的结果。",
    ),
    "3.4": SurveyItem(
        id="3.4",
        domain="管理 AI",
        title="任务委派与自动化",
        statement="我能识别工作流中的重复性、低价值但耗时的任务，设计让 AI 处理或自动化的方式（如整理、分类、批处理等）。",
    ),
    "3.5": SurveyItem(
        id="3.5",
        domain="管理 AI",
        title="制定 AI 使用准则",
        statement="在团队、班级或组织场景中，我能提出并落实 AI 使用规范（如透明标注、数据与隐私边界、责任归属、复核流程等）。",
    ),

    # --- 领域四：设计 AI (Designing AI) ---
    "4.1": SurveyItem(
        id="4.1",
        domain="设计 AI",
        title="设计 AI 解决方案",
        statement="我能识别一个现实或社区问题，提出一个逻辑自洽的 AI 解决方案（目标人群、使用场景、输入输出、价值与风险）。",
    ),
    "4.2": SurveyItem(
        id="4.2",
        domain="设计 AI",
        title="规则 vs 机器学习",
        statement="我能区分“写死规则的传统算法”和“从数据中学习的机器学习”，并解释两者差异及适用情境。",
    ),
    "4.3": SurveyItem(
        id="4.3",
        domain="设计 AI",
        title="数据处理",
        statement="我理解“Garbage in, Garbage out”，会关注训练数据的质量、代表性与标注方式对模型效果的影响。",
    ),
    "4.4": SurveyItem(
        id="4.4",
        domain="设计 AI",
        title="系统评估与测试",
        statement="我能为 AI 系统提出明确的评估指标与测试方法（如准确率、召回率、用户满意度、错误案例分析等），并据此改进系统。",
    ),
    "4.5": SurveyItem(
        id="4.5",
        domain="设计 AI",
        title="模型说明（Model Cards）",
        statement="我能描述一个模型的目的、适用边界、局限性与潜在风险，并做到对用户透明（类似“模型卡片”）。",
    ),
}


def items_in_domain(domain: str) -> List[str]:
    """Return item ids in a given domain, ordered by id."""
    return sorted([iid for iid, it in ITEMS.items() if it.domain == domain])


def domain_stats_from_scores(
    scores: Dict[str, int],
    *,
    allow_negative: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Compute per-domain total/avg.

    By default we treat any negative score as "missing" (useful when the
    dialogue-based system stores unasked items as -1). For diff tables, you can
    set `allow_negative=True`.

    Input:
        scores: {"1.1": 0-5, ...}

    Returns:
        {
          "参与 AI": {"total": 12, "avg": 1.71, "n": 7, "max_total": 35},
          ...
        }
    """
    out: Dict[str, Dict[str, float]] = {}

    for dom in DOMAIN_ORDER:
        ids = items_in_domain(dom)

        vals: List[int] = []
        for iid in ids:
            if iid not in scores or scores[iid] is None:
                continue
            v = int(scores[iid])
            if allow_negative or v >= 0:
                vals.append(v)
        n = len(vals)
        total = float(sum(vals)) if n else 0.0
        max_total = float(len(ids) * 5)
        avg = float(total / n) if n else 0.0
        out[dom] = {
            "total": total,
            "avg": avg,
            "n": float(len(ids)),
            "answered": float(n),
            "max_total": max_total,
        }

    return out


def total_score(scores: Dict[str, int]) -> Tuple[int, int]:
    """Return (total, max_total) using all 22 items."""
    ids = sorted(ITEMS.keys())
    vals = [int(scores[i]) for i in ids if i in scores and scores[i] is not None and int(scores[i]) >= 0]
    return int(sum(vals)), int(len(ids) * 5)
