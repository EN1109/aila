# knowledge.py
"""Definition-only knowledge base for AILA.

Per the latest multi-agent design:
  - Keep only: id, domain, name, description (and optional weight)
  - Remove: level / scoring_rubric / examples

Scoring standards are produced by the examiner and frozen per question.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Criterion:
    id: str
    domain: str
    name: str
    description: str
    weight: float = 1.0


# Source: AILA 传统问卷_4领域22细则.docx (titles/definitions aligned with questionnaire ids)
CRITERIA_DB: Dict[str, Criterion] = {
    # --- 领域一：参与 AI ---
    "1.1": Criterion(
        id="1.1",
        domain="参与 AI",
        name="识别 AI 的角色与影响",
        description="识别日常工具中的AI，并反思其如何影响人类的选择。",
    ),
    "1.2": Criterion(
        id="1.2",
        domain="参与 AI",
        name="评估 AI 输出",
        description="对AI的输出结果进行批判性评估，判断其准确性和公平性，决定接受、修改或拒绝。",
    ),
    "1.3": Criterion(
        id="1.3",
        domain="参与 AI",
        name="检查预测性 AI 的推荐",
        description="了解推荐算法的机制，以及它们如何形成信息茧房或导致视角的局限性。",
    ),
    "1.4": Criterion(
        id="1.4",
        domain="参与 AI",
        name="解释 AI 如何放大社会偏见",
        description="调查和理解训练数据或算法设计中的偏见是如何导致社会不公的（例如在面部识别中）。",
    ),
    "1.5": Criterion(
        id="1.5",
        domain="参与 AI",
        name="描述 AI 的能源消耗",
        description="了解 AI 基础设施（如数据中心训练模型）对环境和能源的具体影响。",
    ),
    "1.6": Criterion(
        id="1.6",
        domain="参与 AI",
        name="分析 AI 使用是否符合伦理",
        description="在监控、内容审核等具体场景下，评估使用 AI 是否恰当且符合伦理。",
    ),
    "1.7": Criterion(
        id="1.7",
        domain="参与 AI",
        name="连接 AI 的社会影响与其技术能力",
        description="将 AI 的底层设计原理与其对现实宏观世界的影响联系起来。",
    ),

    # --- 领域二：利用 AI 创造 ---
    "2.1": Criterion(
        id="2.1",
        domain="利用 AI 创造",
        name="利用 AI 探索新视角",
        description="利用 AI 拓展思维边界，生成新的想法，或专门生成反方观点以丰富思考。",
    ),
    "2.2": Criterion(
        id="2.2",
        domain="利用 AI 创造",
        name="多模态可视化与原型设计",
        description="结合文本、图像、音乐等不同类型的 AI 工具进行可视化表达和原型设计。",
    ),
    "2.3": Criterion(
        id="2.3",
        domain="利用 AI 创造",
        name="协作迭代与反馈",
        description="与生成式 AI 进行多轮协作，通过测试提示词、获取反馈来不断完善结果。",
    ),
    "2.4": Criterion(
        id="2.4",
        domain="利用 AI 创造",
        name="内容真实性与知识产权",
        description="分析 AI 生成内容的真实性问题，探讨模仿、抄袭与人类原创之间的界限。",
    ),
    "2.5": Criterion(
        id="2.5",
        domain="利用 AI 创造",
        name="非拟人化地解释 AI",
        description="使用精准的技术语言描述 AI 运作，避免赋予其人类的情感或意识。",
    ),

    # --- 领域三：管理 AI ---
    "3.1": Criterion(
        id="3.1",
        domain="管理 AI",
        name="决定是否使用 AI",
        description="根据任务的复杂度、对人类判断力的需求，决定是否在当前任务中使用 AI。",
    ),
    "3.2": Criterion(
        id="3.2",
        domain="管理 AI",
        name="问题分解",
        description="将复杂问题分解，明确界定哪些部分由 AI 处理效率更高，哪些由人处理更好。",
    ),
    "3.3": Criterion(
        id="3.3",
        domain="管理 AI",
        name="提示工程 (Prompt Engineering)",
        description="能够为生成式 AI 提供明确的指令、背景信息和评估标准。",
    ),
    "3.4": Criterion(
        id="3.4",
        domain="管理 AI",
        name="任务委派与自动化",
        description="识别工作流中的重复性任务并将其委派给 AI，从而专注于创造性工作。",
    ),
    "3.5": Criterion(
        id="3.5",
        domain="管理 AI",
        name="制定 AI 使用准则",
        description="建立符合人类价值观、透明度要求的 AI 使用规则和交流规范。",
    ),

    # --- 领域四：设计 AI ---
    "4.1": Criterion(
        id="4.1",
        domain="设计 AI",
        name="设计 AI 解决方案",
        description="识别社区或现实问题，并构思如何利用 AI 系统来解决这些问题。",
    ),
    "4.2": Criterion(
        id="4.2",
        domain="设计 AI",
        name="规则 vs 机器学习",
        description="理解并比较基于硬编码规则的传统算法与基于数据的机器学习的区别。",
    ),
    "4.3": Criterion(
        id="4.3",
        domain="设计 AI",
        name="数据处理",
        description="收集和整理训练数据，了解数据质量、代表性和标签如何影响模型效果。",
    ),
    "4.4": Criterion(
        id="4.4",
        domain="设计 AI",
        name="系统评估与测试",
        description="为 AI 系统设定评估标准，进行测试，并根据反馈进行改进。",
    ),
    "4.5": Criterion(
        id="4.5",
        domain="设计 AI",
        name="模型说明 (Model Cards)",
        description="描述 AI 模型的目的、适用人群及局限性，类似于制作'模型卡片'。",
    ),
}


CRITERIA_IDS = list(CRITERIA_DB.keys())
