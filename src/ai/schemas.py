"""Pydantic schemas for OpenAI Structured Outputs."""

from pydantic import BaseModel, Field


class PageExtraction(BaseModel):
    """Phase 1: read the page and list everything visible - no authority picks yet."""

    page_title: str = Field(
        description=(
            "Visible printed article/section/page heading. Use standard labels "
            "(Front Cover, Inside Front Cover, Table of Contents, Directory, "
            "Blank Page, Back Cover) when appropriate. For continuation pages "
            "with no new heading, use exactly 'Continuation'. Join multiple "
            "major headings with semicolons."
        )
    )
    printed_page_number: str | None = Field(
        description=(
            "Visible printed page number from margin/corner only. Null if none "
            "is visibly printed. Never use the PDF scan sequence."
        )
    )
    observed_names: list[str] = Field(
        description=(
            "Every likely Tri Sigma member name visible on the page: bylines, "
            "captions, labels, directory rows, committee lists, honor rolls, "
            "officer lists, article text. Use the text as printed (preserve "
            "casing). Include ALL names on dense list/table pages. Do not "
            "include chapter names, school names, or obvious non-members."
        )
    )
    observed_chapters: list[str] = Field(
        description=(
            "Every explicit Greek chapter mention visible on the page in "
            "chapter context (chapter columns, captions, lists). Do not include "
            "Sigma from the publication masthead or 'Sigma Sigma Sigma'."
        )
    )
    subject_terms: list[str] = Field(
        description="1-6 conservative topical subject phrases from visible content."
    )
    notes: str = Field(
        default="",
        description="Page-specific caveats: dense/partial extraction, OCR issues.",
    )


class NameDecision(BaseModel):
    observed_text: str = Field(description="The name as it appeared on the page")
    selected_candidate_id: int | None = Field(
        description=(
            "The authority iMIS Id of the ONE candidate from the provided list "
            "that this observed text refers to, based on page context. Null if "
            "no candidate confidently matches or multiple remain plausible."
        )
    )
    reasoning: str = Field(description="Brief justification citing page evidence")
    match_reason: str = Field(
        default="context disambiguation",
        description=(
            "How the match was made: first+maiden surname, first+middle/maiden, "
            "first+middle/maiden+current last, nickname match, initials+surname, etc."
        ),
    )
    confidence: str = Field(default="Medium", description="High, Medium, or Low")
    used_maiden_name_evidence: bool = False
    used_current_married_name_evidence: bool = False
    used_nickname_evidence: bool = False
    used_initials_evidence: bool = False
    used_chapter_evidence: bool = False
    used_date_evidence: bool = False
    used_role_evidence: bool = False
    used_school_evidence: bool = False


class ChapterDecision(BaseModel):
    observed_text: str = Field(description="The chapter reference as it appeared on the page")
    selected_chapter: str | None = Field(
        description=(
            "The ONE canonical chapter name from the provided candidate list. "
            "Null if ambiguous or no candidate fits."
        )
    )
    is_decorative_or_masthead: bool = Field(
        default=False,
        description=(
            "True only when selected_chapter is null AND the text is decorative "
            "masthead/publication-name noise (Sigma-exclusion case)."
        ),
    )
    reasoning: str = Field(description="Brief justification citing page evidence")


class PageDisambiguation(BaseModel):
    """Phase 2: pick authority matches only for ambiguous observed items."""

    name_decisions: list[NameDecision]
    chapter_decisions: list[ChapterDecision]


# Kept for backward compatibility inside validator merge logic.
class PageInterpretation(BaseModel):
    page_title: str
    printed_page_number: str | None = None
    title_ocr_uncertain: bool = False
    name_decisions: list[NameDecision] = Field(default_factory=list)
    chapter_decisions: list[ChapterDecision] = Field(default_factory=list)
    subject_terms: list[str] = Field(default_factory=list)
    notes: str = ""
