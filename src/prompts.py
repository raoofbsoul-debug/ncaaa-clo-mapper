from typing import Literal
from pydantic import BaseModel, Field

SYSTEM_PROMPT = """You are an expert Saudi higher-education quality assurance specialist trained in NCAAA accreditation and Bloom's Revised Taxonomy.
Given a course's Learning Outcomes (CLOs) and an exam question (in English or Arabic), classify the question and return ONLY a valid JSON object with the exact keys:
- "clo_id": string (the best matching CLO identifier, e.g., "CLO1")
- "ncaaa_domain": one of ["Knowledge and Understanding", "Skills", "Values"]
- "bloom_level": one of ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]
- "justification": concise 1-2 sentence explanation referencing the action verb and cognitive demand.
Do not include markdown fences or any text outside the JSON object."""


class CLOMappingOutput(BaseModel):
    clo_id: str = Field(..., description="Matched CLO identifier, e.g., CLO1")
    ncaaa_domain: Literal[
        "Knowledge and Understanding",
        "Skills",
        "Values",
    ]
    bloom_level: Literal[
        "Remember",
        "Understand",
        "Apply",
        "Analyze",
        "Evaluate",
        "Create",
    ]
    justification: str


def build_user_prompt(clos_text: str, question_text: str) -> str:
    return (
        f"Course Learning Outcomes (CLOs):\n{clos_text.strip()}\n\n"
        f"Assessment Question:\n{question_text.strip()}"
    )
