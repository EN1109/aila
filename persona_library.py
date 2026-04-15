# persona_library.py
"""Utilities for loading the 100-persona prompt set.

The repository ships with a default prompt file:
    data/AILA_100_simple_prompts.txt

Each persona block starts with:
    ### P001

and then contains a full instruction prompt in Chinese.

We keep the original prompt for the traditional questionnaire mode.
For the multi-agent (dialogue) mode, we wrap it with a short additional
instruction so the persona answers open-ended questions (instead of
directly giving 22 Likert scores).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class Persona:
    id: str
    prompt_raw: str

    def prompt_for_traditional(self) -> str:
        """Use the original prompt (already tailored for the questionnaire)."""
        return self.prompt_raw.strip()

    def prompt_for_multiagent(self) -> str:
        """Wrap the original prompt so it fits the dialogue-based system."""
        # The original prompt says: "接下来我会给你一份AI素养问卷...".
        # We override that part so the persona will answer scenario questions.
        return (
            self.prompt_raw.strip()
            + "\n\n"
            + "接下来你不会直接看到22道自评题。\n"
            + "你将被一个多智能体AI素养评估系统提问：它会逐条给你开放式、情境化的问题（一次只问1题）。\n"
            + "请你仍然严格遵守你的设定，以第一人称作答。\n只有当你的设定里明确写到你做过/会做该类任务时，才给出具体做法/步骤/例子；否则请直接说“没做过/不太会/不确定”，不要编造经历或输出通用教程。\n"
            + "如果你确实不会/不了解，就如实说不会（不要硬编、不要虚高）。\n禁止编造：不要用“可能/一般来说”来假装自己做过；当设定没有证据支持时，就低调承认不会。\n"
            + "如果系统是在追问/澄清（不是新题），你要直接补充/纠正上一条回答，并保持前后一致。"
        )


def load_personas(path: str | Path) -> List[Persona]:
    """Load personas from the prompt txt file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")

    # Split on header lines like: ### P001
    parts = re.split(r"^###\s+(P\d{3})\s*$", text, flags=re.M)
    # parts: ["", "P001", "...", "P002", "...", ...]
    personas: List[Persona] = []
    for i in range(1, len(parts), 2):
        pid = parts[i].strip()
        content = (parts[i + 1] or "").strip()
        if pid and content:
            personas.append(Persona(id=pid, prompt_raw=content))

    # Defensive check: keep stable ordering
    personas.sort(key=lambda x: x.id)
    return personas
