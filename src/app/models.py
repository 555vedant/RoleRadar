"""Typed API, graph, and market-brief models."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints


NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Confidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: NonEmpty | None = None
    role: NonEmpty | None = None
    location: NonEmpty | None = None
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)] = (
        "local-user"
    )
    seniority: str | None = None
    work_mode: str | None = None
    employment_type: str | None = None
    currency: str | None = Field(default=None, pattern=r"^[A-Za-z]{3}$")
    target_postings: int = Field(default=100, ge=1, le=500)


class SearchPlan(BaseModel):
    role: NonEmpty
    location: NonEmpty
    title_variants: list[NonEmpty] = Field(min_length=1, max_length=12)
    target_postings: int = Field(default=100, ge=1, le=500)
    posted_within_days: int | None = Field(default=30, ge=1, le=365)
    broadened: bool = False
    work_mode: str | None = None
    seniority: str | None = None
    employment_type: str | None = None


class JobPosting(BaseModel):
    id: NonEmpty
    title: str
    company: str | None = None
    location: str | None = None
    employment_type: str | None = None
    seniority: str | None = None
    url: HttpUrl
    description: str = ""
    posted_at: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: Literal["hour", "day", "week", "month", "year"] | None = None
    salary_raw: str | None = None
    source: str


class JobSearchResult(BaseModel):
    postings: list[JobPosting] = Field(default_factory=list)
    sources_queried: list[str] = Field(default_factory=list)
    provider_totals: dict[str, int] = Field(default_factory=dict)
    source_caveats: list[str] = Field(default_factory=list)


class SkillSignal(BaseModel):
    canonical_skill: NonEmpty
    evidence_posting_ids: list[str] = Field(min_length=1)


class BatchSignal(BaseModel):
    batch_index: int
    skills: list[SkillSignal] = Field(default_factory=list)
    extraction_method: Literal["llm", "deterministic"] = "deterministic"
    warning: str | None = None


class Insight(BaseModel):
    label: NonEmpty
    finding: NonEmpty
    confidence: Confidence
    supporting_postings: int = Field(ge=0)
    evidence_posting_ids: list[str] = Field(default_factory=list)


class SalarySummary(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    disclosed_postings: int = Field(ge=0)
    disclosure_count: int = Field(ge=0)
    disclosure_rate: float = Field(ge=0, le=1)
    disclosure_evidence_posting_ids: list[str] = Field(default_factory=list)
    disclosed_salary_posting_ids: list[str] = Field(default_factory=list)
    q1: float | None = None
    median: float | None = None
    q3: float | None = None
    iqr: float | None = None
    evidence_posting_ids: list[str] = Field(default_factory=list)
    unavailable_reason: str | None = None


class SkillSummary(BaseModel):
    skill: NonEmpty
    posting_count: int = Field(ge=1)
    share: float = Field(ge=0, le=1)
    evidence_posting_ids: list[str] = Field(min_length=1)


class EmployerSummary(BaseModel):
    employer: NonEmpty
    posting_count: int = Field(ge=1)
    share: float = Field(ge=0, le=1)
    evidence_posting_ids: list[str] = Field(min_length=1)


class DemandSummary(BaseModel):
    observed_postings: int = Field(ge=0)
    dated_postings: int = Field(ge=0)
    recency_window_days: int = Field(default=30, ge=1)
    recent_postings: int = Field(ge=0)
    recent_posting_rate: float | None = Field(default=None, ge=0, le=1)
    dated_posting_ids: list[str] = Field(default_factory=list)
    recent_posting_ids: list[str] = Field(default_factory=list)
    top_employers: list[EmployerSummary] = Field(default_factory=list)


class Recommendation(BaseModel):
    suggested_job_title: str
    salary_band: str
    skills_to_highlight: list[str]
    salary_band_evidence_posting_ids: list[str] = Field(default_factory=list)
    skills_evidence_posting_ids: list[str] = Field(default_factory=list)


class RunNotes(BaseModel):
    initial_request: str | None = None
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: dict[str, str] = Field(default_factory=dict)
    postings_analyzed: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    provider_totals: dict[str, int] = Field(default_factory=dict)
    provider: str
    fx_source: str = "Frankfurter public FX API when currency conversion is required"


class MarketBrief(BaseModel):
    role: str
    location: str
    seniority: str | None = None
    work_mode: str | None = None
    generated_at: str
    summary: NonEmpty
    summary_evidence_posting_ids: list[str] = Field(default_factory=list)
    observed_postings: int = Field(ge=0)
    observed_posting_ids: list[str] = Field(default_factory=list)
    salary: SalarySummary
    demand: DemandSummary
    top_skills: list[SkillSummary] = Field(default_factory=list)
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendation
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: NonEmpty
    hiring_outlook_evidence_posting_ids: list[str] = Field(default_factory=list)
    run_notes: RunNotes
    evidence: list[JobPosting] = Field(default_factory=list)


class RunStatus(BaseModel):
    thread_id: str
    status: Literal["running", "paused", "completed", "cancelled", "failed"]
    pause: dict | None = None
    brief: MarketBrief | None = None
    error: str | None = None


class TelemetryEvent(BaseModel):
    sequence: int
    timestamp: str
    node: str
    status: Literal["started", "completed", "paused", "error"]
    message: str
    data: dict = Field(default_factory=dict)
