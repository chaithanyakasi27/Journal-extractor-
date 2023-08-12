"""Pydantic models for request/response validation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ArticleRequest(BaseModel):
    """Incoming request containing raw article text."""

    article_text: str = Field(
        ...,
        min_length=50,
        description="Raw text of a scientific journal article (minimum 50 characters).",
    )


class ArticleExtraction(BaseModel):
    """Structured fields extracted from a scientific article by the LLM."""

    title: str | None = None
    authors: list[str] | None = None
    study_question: str | None = None
    population: str | None = None
    intervention: str | None = None
    comparator: str | None = None
    outcomes: str | None = None
    results: str | None = None
    conclusion: str | None = None


class ExtractionResponse(BaseModel):
    """Wrapper returned by the API."""

    success: bool
    data: ArticleExtraction | None = None
    error: str | None = None
