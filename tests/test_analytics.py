from datetime import datetime, timedelta, timezone

import src.app.analytics as analytics
from src.app.analytics import (
    aggregate_skills,
    confidence_for_count,
    deterministic_skills,
    make_insights,
    summarize_demand,
    summarize_salary,
)
from src.app.models import BatchSignal, JobPosting, SkillSignal


def posting(
    posting_id: str,
    *,
    description: str = "",
    salary_min: float | None = None,
    salary_max: float | None = None,
    period: str | None = None,
) -> JobPosting:
    return JobPosting(
        id=posting_id,
        title="Data Analyst",
        location="Bangalore",
        url=f"https://jobs.example.com/{posting_id}",
        description=description,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency="USD" if period else None,
        salary_period=period,
        source="test",
    )


def test_salary_annualization_quantiles_and_disclosure_are_deterministic():
    postings = [
        posting("hourly", salary_min=20, salary_max=30, period="hour"),
        posting("monthly", salary_min=3000, salary_max=5000, period="month"),
        posting("undisclosed"),
    ]

    summary, limitations = summarize_salary(postings, "USD")

    assert summary.disclosed_postings == 2
    assert summary.disclosure_count == 2
    assert summary.disclosure_rate == 2 / 3
    assert summary.q1 == 49000
    assert summary.median == 50000
    assert summary.q3 == 51000
    assert summary.iqr == 2000
    assert summary.evidence_posting_ids == ["hourly", "monthly"]
    assert summary.disclosed_salary_posting_ids == ["hourly", "monthly"]
    assert summary.disclosure_evidence_posting_ids == ["hourly", "monthly", "undisclosed"]
    assert limitations == []
    demand, _ = summarize_demand(postings)
    disclosure = next(
        insight for insight in make_insights([], summary, demand)
        if insight.label == "Salary disclosure"
    )
    assert disclosure.evidence_posting_ids == ["hourly", "monthly", "undisclosed"]
    assert disclosure.supporting_postings == 3
    compensation = next(
        insight for insight in make_insights([], summary, demand)
        if insight.label == "Annual compensation"
    )
    assert "IQR width USD 2,000.00" in compensation.finding


def test_skill_aliases_count_once_per_posting_and_ignore_unknown_evidence():
    first = posting("a", description="Postgres and PostgreSQL. SQL, SQL.")
    second = posting("b", description="Postgres")
    signals = [
        BatchSignal(
            batch_index=0,
            skills=[
                SkillSignal(canonical_skill="PostgreSQL", evidence_posting_ids=["a", "a", "fake"]),
                SkillSignal(canonical_skill="SQL", evidence_posting_ids=["a"]),
            ],
        ),
        BatchSignal(
            batch_index=1,
            skills=[SkillSignal(canonical_skill="PostgreSQL", evidence_posting_ids=["b"])],
        ),
    ]

    assert deterministic_skills(first).count("PostgreSQL") == 1
    summary = aggregate_skills(signals, [first, second])
    by_name = {item.skill: item for item in summary}
    assert by_name["PostgreSQL"].posting_count == 2
    assert by_name["PostgreSQL"].evidence_posting_ids == ["a", "b"]
    assert by_name["SQL"].posting_count == 1


def test_confidence_thresholds_are_explicit():
    assert confidence_for_count(1).value == "Low"
    assert confidence_for_count(7).value == "Low"
    assert confidence_for_count(8).value == "Medium"
    assert confidence_for_count(19).value == "Medium"
    assert confidence_for_count(20).value == "High"


def test_invalid_or_incomplete_salary_is_excluded_but_disclosure_is_counted():
    disclosed = posting("missing-currency", salary_min=50000)
    invalid = posting("reversed", salary_min=80000, salary_max=60000, period="year")

    summary, limitations = summarize_salary([disclosed, invalid], "USD")

    assert summary.disclosed_postings == 2
    assert summary.disclosure_rate == 1
    assert summary.disclosure_count == 0
    assert summary.median is None
    assert len(limitations) == 2


def test_missing_salary_is_reported_as_unavailable_not_estimated():
    summary, limitations = summarize_salary([posting("undisclosed")], "INR")

    assert summary.disclosed_postings == 0
    assert summary.median is None
    assert summary.unavailable_reason == "No salary data was disclosed in the matched postings."
    assert limitations == []


def test_unparsed_salary_text_counts_as_disclosed_but_not_as_an_observation():
    posting_with_raw_salary = JobPosting(
        id="raw-salary",
        title="Analyst",
        url="https://jobs.example.com/raw-salary",
        salary_raw="Competitive salary, details on application",
        source="test",
    )

    summary, limitations = summarize_salary([posting_with_raw_salary], "USD")

    assert summary.disclosed_postings == 1
    assert summary.disclosure_count == 0
    assert summary.disclosure_rate == 1
    assert summary.disclosed_salary_posting_ids == ["raw-salary"]
    assert any("could not be normalized" in item for item in limitations)


def test_fx_conversion_is_applied_before_annual_salary_quantiles(monkeypatch):
    monkeypatch.setattr(analytics, "_fx_rate", lambda source, target: 1.25)
    posting = JobPosting(
        id="fx-hourly",
        title="Analyst",
        url="https://jobs.example.com/fx",
        salary_min=20,
        salary_max=30,
        salary_currency="GBP",
        salary_period="hour",
        source="test",
    )

    summary, limitations = summarize_salary([posting], "USD")

    assert summary.median == 65000
    assert summary.evidence_posting_ids == ["fx-hourly"]
    assert limitations == []


def test_demand_recency_and_employer_counts_are_source_linked():
    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    postings = [
        JobPosting(
            id="recent",
            title="Analyst",
            company="Northstar",
            location="Austin",
            url="https://jobs.example.com/recent",
            posted_at=(now - timedelta(days=2)).isoformat(),
            source="test",
        ),
        JobPosting(
            id="older",
            title="Analyst",
            company="NORTHSTAR",
            location="Austin",
            url="https://jobs.example.com/older",
            posted_at=(now - timedelta(days=40)).isoformat(),
            source="test",
        ),
        JobPosting(
            id="missing-date",
            title="Analyst",
            url="https://jobs.example.com/missing",
            posted_at="not-a-date",
            source="test",
        ),
    ]

    demand, limitations = summarize_demand(postings, now=now)

    assert demand.observed_postings == 3
    assert demand.dated_postings == 2
    assert demand.recent_postings == 1
    assert demand.recent_posting_rate == 0.5
    assert demand.top_employers[0].employer == "Northstar"
    assert demand.top_employers[0].posting_count == 2
    assert demand.top_employers[0].evidence_posting_ids == ["older", "recent"]
    assert demand.top_employers[0].share == 2 / 3
    assert len(limitations) == 2
