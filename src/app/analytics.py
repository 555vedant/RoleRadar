"""Deterministic, evidence-linked market calculations."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from math import isfinite
from typing import Iterable

import httpx
import numpy as np

from src.app.models import (
    BatchSignal,
    Confidence,
    DemandSummary,
    EmployerSummary,
    Insight,
    JobPosting,
    SalarySummary,
    SkillSummary,
)

SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "SQL": ("sql",),
    "Python": ("python",),
    "Excel": ("excel", "microsoft excel"),
    "Tableau": ("tableau",),
    "Power BI": ("power bi", "powerbi"),
    "Looker": ("looker",),
    "R": ("r programming", "r language"),
    "PostgreSQL": ("postgresql", "postgres"),
    "MySQL": ("mysql",),
    "Snowflake": ("snowflake",),
    "Databricks": ("databricks",),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure", "microsoft azure"),
    "Google Cloud": ("google cloud", "gcp"),
    "Spark": ("apache spark", "pyspark", "spark"),
    "Machine Learning": ("machine learning", "ml models"),
    "Statistics": ("statistics", "statistical analysis"),
    "Communication": ("communication skills", "communicate effectively"),
    "Java": ("java",),
    "JavaScript": ("javascript",),
    "TypeScript": ("typescript",),
    "React": ("react", "react.js", "reactjs"),
    "Node.js": ("node.js", "nodejs"),
    "Kubernetes": ("kubernetes", "k8s"),
    "Docker": ("docker",),
    "Git": ("git", "version control"),
    "Agile": ("agile", "scrum"),
    "Project Management": ("project management",),
    "Financial Modeling": ("financial modeling", "financial modelling"),
    "Salesforce": ("salesforce",),
}

_NORMALIZATION_FACTORS = {
    "hour": 2080.0,
    "day": 260.0,
    "week": 52.0,
    "month": 12.0,
    "year": 1.0,
}


class FxRateError(RuntimeError):
    """Raised when an external FX rate cannot be safely obtained."""


def confidence_for_count(count: int) -> Confidence:
    """Confidence is based only on the count of distinct supporting postings."""
    if count >= 20:
        return Confidence.HIGH
    if count >= 8:
        return Confidence.MEDIUM
    return Confidence.LOW


def _contains_term(text: str, term: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text, re.IGNORECASE) is not None


def deterministic_skills(posting: JobPosting) -> list[str]:
    """Extract skills from text using a fixed alias dictionary, never generated math."""
    text = f"{posting.title}\n{posting.description}"
    return [
        canonical
        for canonical, aliases in SKILL_ALIASES.items()
        if any(_contains_term(text, alias) for alias in aliases)
    ]


def _unique_ids(values: Iterable[str]) -> list[str]:
    return sorted(set(values))


def aggregate_skills(
    batch_results: list[BatchSignal], postings: list[JobPosting]
) -> list[SkillSummary]:
    known_ids = {posting.id for posting in postings}
    by_skill: dict[str, set[str]] = defaultdict(set)
    for batch in batch_results:
        for signal in batch.skills:
            by_skill[signal.canonical_skill].update(
                posting_id
                for posting_id in signal.evidence_posting_ids
                if posting_id in known_ids
            )
    count = len(postings)
    summaries = [
        SkillSummary(
            skill=skill,
            posting_count=len(posting_ids),
            share=(len(posting_ids) / count) if count else 0.0,
            evidence_posting_ids=_unique_ids(posting_ids),
        )
        for skill, posting_ids in by_skill.items()
        if posting_ids
    ]
    return sorted(summaries, key=lambda item: (-item.posting_count, item.skill.casefold()))


def _parse_posted_at(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        if value.isdigit():
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None


def summarize_demand(
    postings: list[JobPosting],
    *,
    now: datetime | None = None,
    recency_window_days: int = 30,
) -> tuple[DemandSummary, list[str]]:
    """Count known employers and recent, parseable posting dates deterministically."""
    reference = now or datetime.now(timezone.utc)
    if reference.tzinfo is None:
        reference = reference.replace(tzinfo=timezone.utc)
    reference = reference.astimezone(timezone.utc)
    recent_ids: list[str] = []
    dated_ids: list[str] = []
    employer_postings: dict[str, tuple[str, set[str]]] = {}
    future_dates = 0
    for posting in postings:
        posted_at = _parse_posted_at(posting.posted_at)
        if posted_at is not None:
            age_days = (reference - posted_at).total_seconds() / 86400
            if age_days < 0:
                future_dates += 1
            else:
                dated_ids.append(posting.id)
                if age_days <= recency_window_days:
                    recent_ids.append(posting.id)
        if posting.company:
            key = posting.company.strip().casefold()
            display_name, evidence_ids = employer_postings.setdefault(
                key, (posting.company.strip(), set())
            )
            evidence_ids.add(posting.id)

    total = len(postings)
    dated_ids = sorted(set(dated_ids))
    recent_ids = sorted(set(recent_ids))
    employers = [
        EmployerSummary(
            employer=display_name,
            posting_count=len(evidence_ids),
            share=(len(evidence_ids) / total) if total else 0.0,
            evidence_posting_ids=sorted(evidence_ids),
        )
        for display_name, evidence_ids in employer_postings.values()
        if evidence_ids
    ]
    employers.sort(key=lambda item: (-item.posting_count, item.employer.casefold()))
    limitations: list[str] = []
    if total and len(dated_ids) < total:
        limitations.append(
            f"Valid posting dates were available for {len(dated_ids)} of {total} postings; recency uses dated postings only."
        )
    if future_dates:
        limitations.append(
            f"{future_dates} future-dated posting timestamps were excluded from recency calculations."
        )
    if total and len(employer_postings) < total:
        limitations.append(
            "Employer counts cover named employers only; some source postings did not include an employer."
        )
    return (
        DemandSummary(
            observed_postings=total,
            dated_postings=len(dated_ids),
            recency_window_days=recency_window_days,
            recent_postings=len(recent_ids),
            recent_posting_rate=(len(recent_ids) / len(dated_ids)) if dated_ids else None,
            dated_posting_ids=dated_ids,
            recent_posting_ids=recent_ids,
            top_employers=employers[:10],
        ),
        limitations,
    )


@lru_cache(maxsize=128)
def _fx_rate(source: str, target: str) -> float:
    if source == target:
        return 1.0
    url = "https://api.frankfurter.dev/v1/latest"
    try:
        response = httpx.get(
            url,
            params={"base": source, "symbols": target},
            timeout=httpx.Timeout(8.0, connect=3.0),
        )
        response.raise_for_status()
        rate = response.json().get("rates", {}).get(target)
    except (httpx.HTTPError, ValueError) as exc:
        raise FxRateError(f"FX lookup {source}->{target} failed: {exc}") from exc
    if not isinstance(rate, (int, float)) or not isfinite(rate) or rate <= 0:
        raise FxRateError(f"FX lookup returned no valid {source}->{target} rate.")
    return float(rate)


def _annual_midpoint(posting: JobPosting, target_currency: str) -> float | None:
    low, high = posting.salary_min, posting.salary_max
    if low is None and high is None:
        return None
    if low is None:
        low = high
    if high is None:
        high = low
    if (
        low is None
        or high is None
        or not isfinite(low)
        or not isfinite(high)
        or low <= 0
        or high <= 0
        or low > high
    ):
        return None
    if not posting.salary_currency or not posting.salary_period:
        return None
    factor = _NORMALIZATION_FACTORS[posting.salary_period]
    rate = _fx_rate(posting.salary_currency.upper(), target_currency.upper())
    annualized = ((low + high) / 2.0) * factor * rate
    return annualized if isfinite(annualized) else None


def summarize_salary(
    postings: list[JobPosting], currency: str
) -> tuple[SalarySummary, list[str]]:
    """Normalize each disclosed posting to annual pay and compute exact NumPy quantiles."""
    observations: list[tuple[str, float]] = []
    limitations: list[str] = []
    fx_failures: set[str] = set()
    disclosed_ids = {
        posting.id
        for posting in postings
        if posting.salary_min is not None
        or posting.salary_max is not None
        or posting.salary_raw
    }
    for posting in postings:
        if posting.salary_min is None and posting.salary_max is None:
            if posting.salary_raw:
                limitations.append(
                    f"Salary disclosure for posting {posting.id} could not be normalized and was excluded."
                )
            continue
        if not posting.salary_currency or not posting.salary_period:
            limitations.append(
                f"Salary for posting {posting.id} omitted currency or pay period and was excluded."
            )
            continue
        try:
            value = _annual_midpoint(posting, currency)
        except FxRateError as exc:
            fx_failures.add(str(exc))
            continue
        if value is not None:
            observations.append((posting.id, value))
        else:
            limitations.append(f"Invalid salary range for posting {posting.id} was excluded.")

    evidence_ids = _unique_ids(posting_id for posting_id, _ in observations)
    if not observations:
        if disclosed_ids:
            reason = (
                "Salary information was present, but no posting included both a usable "
                "currency and pay period."
            )
        else:
            reason = "No salary data was disclosed in the matched postings."
        if fx_failures:
            reason = "Salary observations were withheld because live FX rates were unavailable."
            limitations.append(
                "Some disclosed salary ranges were excluded because the FX service did not return a usable rate."
            )
        summary = SalarySummary(
            currency=currency.upper(),
            disclosed_postings=len(disclosed_ids),
            disclosure_count=0,
            disclosure_rate=(len(disclosed_ids) / len(postings)) if postings else 0.0,
            disclosure_evidence_posting_ids=sorted(posting.id for posting in postings),
            disclosed_salary_posting_ids=sorted(disclosed_ids),
            evidence_posting_ids=[],
            unavailable_reason=reason,
        )
        return summary, limitations

    values = np.asarray([value for _, value in observations], dtype=np.float64)
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
    return (
        SalarySummary(
            currency=currency.upper(),
            disclosed_postings=len(disclosed_ids),
            disclosure_count=len(observations),
            disclosure_rate=(len(disclosed_ids) / len(postings)) if postings else 0.0,
            disclosure_evidence_posting_ids=sorted(posting.id for posting in postings),
            disclosed_salary_posting_ids=sorted(disclosed_ids),
            q1=float(q1),
            median=float(median),
            q3=float(q3),
            iqr=float(q3 - q1),
            evidence_posting_ids=evidence_ids,
        ),
        limitations,
    )


def make_insights(
    skills: list[SkillSummary], salary: SalarySummary, demand: DemandSummary
) -> list[Insight]:
    insights: list[Insight] = []
    if demand.dated_postings:
        insights.append(
            Insight(
                label=f"Posting recency ({demand.recency_window_days} days)",
                finding=(
                    f"{demand.recent_postings} of {demand.dated_postings} postings with valid "
                    f"dates ({(demand.recent_posting_rate or 0.0):.1%}) were posted within "
                    f"{demand.recency_window_days} days."
                ),
                confidence=confidence_for_count(demand.dated_postings),
                supporting_postings=demand.dated_postings,
                evidence_posting_ids=demand.dated_posting_ids,
            )
        )
    for employer in demand.top_employers[:5]:
        insights.append(
            Insight(
                label=f"Top hiring employer: {employer.employer}",
                finding=(
                    f"{employer.employer} has {employer.posting_count} of "
                    f"{demand.observed_postings} observed postings."
                ),
                confidence=confidence_for_count(employer.posting_count),
                supporting_postings=employer.posting_count,
                evidence_posting_ids=employer.evidence_posting_ids,
            )
        )
    total_postings = len(salary.disclosure_evidence_posting_ids)
    if total_postings:
        insights.append(
            Insight(
                label="Salary disclosure",
                finding=(
                    f"{salary.disclosed_postings} of {total_postings} observed postings "
                    f"disclosed pay ({salary.disclosure_rate:.1%})."
                ),
                confidence=confidence_for_count(total_postings),
                supporting_postings=total_postings,
                evidence_posting_ids=salary.disclosure_evidence_posting_ids,
            )
        )
    if salary.median is not None:
        iqr_finding = (
            f"{salary.currency} {salary.iqr:,.2f}"
            if salary.iqr is not None
            else "unavailable"
        )
        insights.append(
            Insight(
                label="Annual compensation",
                finding=(
                    f"Median disclosed annualized pay is {salary.currency} "
                    f"{salary.median:,.2f}; the middle 50% is "
                    f"{salary.currency} {salary.q1:,.2f}–{salary.q3:,.2f} "
                    f"(IQR width {iqr_finding})."
                ),
                confidence=confidence_for_count(salary.disclosure_count),
                supporting_postings=salary.disclosure_count,
                evidence_posting_ids=salary.evidence_posting_ids,
            )
        )
    for skill in skills[:5]:
        insights.append(
            Insight(
                label=f"Demanded skill: {skill.skill}",
                finding=(
                    f"{skill.skill} appears in {skill.posting_count} of "
                    f"{skill.share:.0%} of observed postings."
                ),
                confidence=confidence_for_count(skill.posting_count),
                supporting_postings=skill.posting_count,
                evidence_posting_ids=skill.evidence_posting_ids,
            )
        )
    return insights


