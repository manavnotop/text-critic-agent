from typing import List

from pydantic import BaseModel, Field


class RewriteSuggestion(BaseModel):
    original: str
    suggestion: str
    reason: str


class TextAnalysisReport(BaseModel):
    tone: str
    grammar_score: int = Field(..., description="Score out of 100")
    clarity: str
    issues: List[str]
    rewrite_suggestions: List[RewriteSuggestion]
    overall_summary: str
