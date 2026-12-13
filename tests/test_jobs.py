import httpx

import src.app.analytics as analytics
from src.app.analytics import summarize_salary
from src.app.jobs import JobProvider, deduplicate_postings
from src.app.models import JobPosting, SearchPlan


class Response:
    status_code = 200
    headers = {}

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_himalayas_remote_normalization_and_optional_bearer_auth(monkeypatch):
    monkeypatch.delenv("JOOBLE_API_KEY", raising=False)
    monkeypatch.setenv("HIMALAYAS_API_KEY", "test-himalayas-key")
    requests = []

    def fake_get(url, **kwargs):
        requests.append((url, kwargs))
        return Response(
            {
                "jobs": [
                    {
                        "id": "remote-123",
                        "title": "Senior Data Analyst",
                        "companyName": "Example Co",
                        "locationRestrictions": ["United States", "Canada"],
                        "minSalary": 90000,
                        "maxSalary": 120000,
                        "currency": "USD",
                        "excerpt": "Build data pipelines.",
                        "pubDate": "2026-12-01T10:00:00Z",
                        "applicationLink": "https://jobs.example.com/remote-123",
                    }
                ]
            }
        )

    monkeypatch.setattr("src.app.jobs.httpx.get", fake_get)
    result = JobProvider().search(
        SearchPlan(
            role="Data Analyst",
            location="Austin, Texas",
            title_variants=["Data Analyst"],
            target_postings=5,
            seniority="Senior",
            employment_type="Full-time",
        )
    )

    assert len(result.postings) == 1
    posting = result.postings[0]
    assert posting.source == "Himalayas"
    assert posting.location == "Remote: United States, Canada"
    assert posting.salary_min == 90000
    assert posting.salary_period is None
    assert posting.salary_raw == "90000-120000 USD"
    assert result.provider_totals["Himalayas"] == 1
    assert any("Jooble was skipped" in caveat for caveat in result.source_caveats)
    assert any("excluded from annual salary statistics" in caveat for caveat in result.source_caveats)
    assert requests[0][0] == "https://himalayas.app/jobs/api/search"
    assert requests[0][1]["params"] == {
        "q": "Data Analyst",
        "limit": 10,
        "seniority": "Senior",
        "employment_type": "Full-time",
        "offset": 0,
    }
    assert requests[0][1]["headers"]["Authorization"] == "Bearer test-himalayas-key"
    assert "json" not in requests[0][1]


def test_jooble_regional_payload_and_salary_normalization(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-key")
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return Response(
            {
                "totalCount": 1,
                "jobs": [
                    {
                        "id": "job-456",
                        "title": "Data Analyst",
                        "location": "Richmond, VA",
                        "snippet": "SQL and Python required.",
                        "salary": "INR 500,000 - 700,000 per year",
                        "company": "Example Co",
                        "type": "Full-time",
                        "link": "https://jooble.org/jdp/456",
                        "updated": "2026-12-01",
                    }
                ],
            }
        )

    def empty_himalayas(url, **kwargs):
        return Response({"jobs": []})

    monkeypatch.setattr("src.app.jobs.httpx.post", fake_post)
    monkeypatch.setattr("src.app.jobs.httpx.get", empty_himalayas)
    result = JobProvider().search(
        SearchPlan(
            role="Data Analyst",
            location="Richmond, VA",
            title_variants=["Data Analyst"],
            target_postings=1,
        )
    )

    assert len(result.postings) == 1
    posting = result.postings[0]
    assert posting.id == "jooble:job-456"
    assert posting.source == "Jooble"
    assert posting.salary_min == 500000
    assert posting.salary_max == 700000
    assert posting.salary_currency == "INR"
    assert posting.salary_period == "year"
    assert posting.employment_type == "Full-time"
    assert str(posting.url) == "https://jooble.org/jdp/456"
    assert result.sources_queried == ["Jooble", "Himalayas"]
    assert result.provider_totals["Jooble"] == 1
    assert calls[0][0] == "https://jooble.org/api/test-jooble-key"
    assert calls[0][1]["json"] == {
        "keywords": "Data Analyst",
        "location": "Richmond, VA",
        "page": 1,
        "ResultOnPage": 1,
    }


def test_jooble_salary_without_explicit_currency_is_not_assumed_usd(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-key")
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)

    def unexpected_fx(source, target):
        raise AssertionError("FX must not run without an explicit source currency.")

    monkeypatch.setattr(
        "src.app.jobs.httpx.post",
        lambda url, **kwargs: Response(
            {
                "totalCount": 2,
                "jobs": [
                    {
                        "id": "bare-amount",
                        "title": "Data Analyst",
                        "salary": "100000 - 120000 per year",
                        "link": "https://jooble.org/jdp/bare-amount",
                    },
                    {
                        "id": "ambiguous-dollar",
                        "title": "Data Analyst",
                        "salary": "$120,000 - $140,000 per year",
                        "link": "https://jooble.org/jdp/ambiguous-dollar",
                    },
                ],
            }
        ),
    )
    monkeypatch.setattr("src.app.analytics._fx_rate", unexpected_fx)

    result = JobProvider().search(
        SearchPlan(
            role="Data Analyst",
            location="Austin, Texas",
            title_variants=["Data Analyst"],
            target_postings=5,
            work_mode="On-site",
        )
    )
    salary, limitations = summarize_salary(result.postings, "INR")

    assert len(result.postings) == 2
    assert all(posting.salary_currency is None for posting in result.postings)
    assert salary.disclosed_postings == 2
    assert salary.disclosure_count == 0
    assert salary.median is None
    assert salary.unavailable_reason == (
        "Salary information was present, but no posting included both a usable "
        "currency and pay period."
    )
    assert all("omitted currency" in limitation for limitation in limitations)


def test_jooble_country_mismatch_skips_only_jooble(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-key")
    monkeypatch.setenv("JOOBLE_COUNTRY", "gb")
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    jooble_calls = []

    def fake_post(url, **kwargs):
        jooble_calls.append(url)
        return Response({"totalCount": 0, "jobs": []})

    monkeypatch.setattr("src.app.jobs.httpx.post", fake_post)
    monkeypatch.setattr(
        "src.app.jobs.httpx.get", lambda url, **kwargs: Response({"jobs": []})
    )
    result = JobProvider().search(
        SearchPlan(role="Engineer", location="Texas", title_variants=["Engineer"])
    )

    assert jooble_calls == []
    assert any("does not match" in caveat for caveat in result.source_caveats)
    assert "Himalayas" in result.provider_totals


def test_non_us_location_skips_jooble_and_keeps_himalayas_global(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-key")
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    jooble_calls = []
    himalayas_calls = []

    def fake_post(url, **kwargs):
        jooble_calls.append(url)
        return Response({"totalCount": 0, "jobs": []})

    def fake_get(url, **kwargs):
        himalayas_calls.append((url, kwargs))
        return Response({"jobs": []})

    monkeypatch.setattr("src.app.jobs.httpx.post", fake_post)
    monkeypatch.setattr("src.app.jobs.httpx.get", fake_get)

    result = JobProvider().search(
        SearchPlan(
            role="Data Analyst",
            location="Bangalore",
            title_variants=["Data Analyst"],
        )
    )

    assert jooble_calls == []
    assert himalayas_calls[0][1]["params"] == {
        "q": "Data Analyst",
        "limit": 100,
        "offset": 0,
    }
    assert any("only searches U.S. locations" in note for note in result.source_caveats)


def test_onsite_search_uses_us_jooble_and_excludes_explicit_remote_jobs(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-key")
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    jooble_calls = []
    himalayas_calls = []

    def fake_post(url, **kwargs):
        jooble_calls.append(url)
        return Response(
            {
                "totalCount": 2,
                "jobs": [
                    {
                        "id": "local",
                        "title": "Engineer",
                        "location": "Austin, Texas",
                        "snippet": "Office-based position.",
                        "company": "Local Co",
                        "link": "https://jobs.example.com/local",
                    },
                    {
                        "id": "remote",
                        "title": "Engineer",
                        "location": "Austin, Texas",
                        "snippet": "Fully remote position.",
                        "company": "Remote Co",
                        "link": "https://jobs.example.com/remote",
                    },
                ],
            }
        )

    def fake_get(url, **kwargs):
        himalayas_calls.append(url)
        return Response({"jobs": []})

    monkeypatch.setattr("src.app.jobs.httpx.post", fake_post)
    monkeypatch.setattr("src.app.jobs.httpx.get", fake_get)

    result = JobProvider().search(
        SearchPlan(
            role="Engineer",
            location="Austin, Texas",
            title_variants=["Engineer"],
            target_postings=5,
            work_mode="On-site",
        )
    )

    assert len(jooble_calls) == 1
    assert himalayas_calls == []
    assert [posting.id for posting in result.postings] == ["jooble:local"]
    assert any("Himalayas was not queried" in note for note in result.source_caveats)


def test_onsite_search_outside_us_skips_both_sources(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-key")
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    requests = []

    def fake_post(url, **kwargs):
        requests.append(url)
        return Response({"totalCount": 0, "jobs": []})

    def fake_get(url, **kwargs):
        requests.append(url)
        return Response({"jobs": []})

    monkeypatch.setattr("src.app.jobs.httpx.post", fake_post)
    monkeypatch.setattr("src.app.jobs.httpx.get", fake_get)

    result = JobProvider().search(
        SearchPlan(
            role="Engineer",
            location="Bangalore",
            title_variants=["Engineer"],
            work_mode="On-site",
        )
    )

    assert requests == []
    assert result.postings == []
    assert any("only searches U.S. locations" in note for note in result.source_caveats)


def test_remote_search_uses_worldwide_himalayas_without_jooble(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-key")
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    jooble_calls = []
    himalayas_calls = []

    def fake_post(url, **kwargs):
        jooble_calls.append(url)
        return Response({"totalCount": 0, "jobs": []})

    def fake_get(url, **kwargs):
        himalayas_calls.append(kwargs)
        return Response(
            {
                "jobs": [
                    {
                        "id": "worldwide-remote",
                        "title": "Engineer",
                        "companyName": "Remote Co",
                        "applicationLink": "https://jobs.example.com/worldwide-remote",
                    }
                ]
            }
        )

    monkeypatch.setattr("src.app.jobs.httpx.post", fake_post)
    monkeypatch.setattr("src.app.jobs.httpx.get", fake_get)

    result = JobProvider().search(
        SearchPlan(
            role="Engineer",
            location="Austin, Texas",
            title_variants=["Engineer"],
            work_mode="Remote",
        )
    )

    assert jooble_calls == []
    assert "country" not in himalayas_calls[0]["params"]
    assert [posting.source for posting in result.postings] == ["Himalayas"]
    assert result.sources_queried == ["Himalayas"]
    assert any("worldwide remote coverage" in note for note in result.source_caveats)


def test_entry_level_filter_excludes_senior_and_unverified_jooble_postings(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-key")
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)

    def fake_post(url, **kwargs):
        return Response(
            {
                "totalCount": 5,
                "jobs": [
                    {
                        "id": "entry",
                        "title": "Entry-Level Data Analyst",
                        "company": "Entry Co",
                        "link": "https://jooble.org/jdp/entry",
                    },
                    {
                        "id": "senior",
                        "title": "Senior Data Analyst",
                        "company": "Senior Co",
                        "link": "https://jooble.org/jdp/senior",
                    },
                    {
                        "id": "sr",
                        "title": "Sr. Data Analyst",
                        "link": "https://jooble.org/jdp/sr",
                    },
                    {
                        "id": "unknown",
                        "title": "Data Analyst",
                        "snippet": "Work alongside senior analysts.",
                        "company": "Unknown Co",
                        "link": "https://jooble.org/jdp/unknown",
                    },
                    {
                        "id": "experience-senior",
                        "title": "Data Analyst",
                        "snippet": "Requires 6+ years of experience.",
                        "link": "https://jooble.org/jdp/experience-senior",
                    },
                    {
                        "id": "bad-link",
                        "title": "Entry-Level Data Analyst",
                        "link": "http://jooble.org/jdp/bad-link",
                    },
                ],
            }
        )

    monkeypatch.setattr("src.app.jobs.httpx.post", fake_post)
    monkeypatch.setattr(
        "src.app.jobs.httpx.get", lambda url, **kwargs: Response({"jobs": []})
    )
    result = JobProvider().search(
        SearchPlan(
            role="Data Analyst",
            location="Austin, Texas",
            title_variants=["Entry level Data Analyst"],
            target_postings=10,
            work_mode="On-site",
            seniority="Entry level",
        )
    )

    assert [posting.id for posting in result.postings] == ["jooble:entry"]
    assert all(
        not any(marker in posting.title.casefold() for marker in ("senior", "principal", "lead"))
        for posting in result.postings
    )
    assert any("explicit title or experience seniority" in note for note in result.source_caveats)
    assert any("without explicit seniority evidence" in note for note in result.source_caveats)
    assert any("omitted because the source did not provide a safe HTTPS" in note for note in result.source_caveats)


def test_entry_level_filter_is_applied_to_himalayas_and_uses_supported_filter_value(monkeypatch):
    monkeypatch.delenv("JOOBLE_API_KEY", raising=False)
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    requests = []

    def fake_get(url, **kwargs):
        requests.append(kwargs)
        return Response(
            {
                "jobs": [
                    {
                        "id": "junior",
                        "title": "Junior Data Analyst",
                        "applicationLink": "http://invalid.example/job",
                        "guid": "https://himalayas.app/jobs/junior",
                    },
                    {
                        "id": "senior",
                        "title": "Senior Data Analyst",
                        "applicationLink": "https://himalayas.app/jobs/senior",
                    },
                    {
                        "id": "source-entry",
                        "title": "Data Analyst",
                        "seniority": "Entry-level",
                        "applicationLink": "https://himalayas.app/jobs/source-entry",
                    },
                    {
                        "id": "source-senior",
                        "title": "Data Analyst",
                        "seniority": "Senior",
                        "applicationLink": "https://himalayas.app/jobs/source-senior",
                    },
                ]
            }
        )

    monkeypatch.setattr("src.app.jobs.httpx.get", fake_get)
    result = JobProvider().search(
        SearchPlan(
            role="Data Analyst",
            location="United States",
            title_variants=["Entry level Data Analyst"],
            target_postings=5,
            work_mode="Remote",
            seniority="Entry level",
        )
    )

    assert [posting.id for posting in result.postings] == [
        "himalayas:junior",
        "himalayas:source-entry",
    ]
    assert str(result.postings[0].url) == "https://himalayas.app/jobs/junior"
    assert requests[0]["params"]["seniority"] == "Entry-level"
    assert any("explicit title or experience seniority" in note for note in result.source_caveats)


def test_posting_date_window_excludes_old_records_and_notes_undated_records(monkeypatch):
    monkeypatch.delenv("JOOBLE_API_KEY", raising=False)
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    monkeypatch.setattr(
        "src.app.jobs.httpx.get",
        lambda url, **kwargs: Response(
            {
                "jobs": [
                    {
                        "id": "old",
                        "title": "Engineer",
                        "pubDate": "2000-01-01",
                        "applicationLink": "https://jobs.example.com/old",
                    },
                    {
                        "id": "undated",
                        "title": "Engineer",
                        "applicationLink": "https://jobs.example.com/undated",
                    },
                ]
            }
        ),
    )

    result = JobProvider().search(
        SearchPlan(
            role="Engineer",
            location="Bangalore",
            title_variants=["Engineer"],
            posted_within_days=30,
        )
    )

    assert [posting.id for posting in result.postings] == ["himalayas:undated"]
    assert any("outside the 30-day search window were excluded" in note for note in result.source_caveats)
    assert any("could not be verified against the 30-day search window" in note for note in result.source_caveats)


def test_jooble_retries_are_bounded_and_himalayas_failure_isolated(monkeypatch):
    monkeypatch.setenv("JOOBLE_API_KEY", "test-jooble-secret")
    monkeypatch.delenv("JOOBLE_COUNTRY", raising=False)
    monkeypatch.delenv("HIMALAYAS_API_KEY", raising=False)
    calls = []

    def failing_post(url, **kwargs):
        calls.append(url)
        raise httpx.ConnectTimeout("connection timed out")

    def available_himalayas(url, **kwargs):
        return Response(
            {
                "jobs": [
                    {
                        "id": "remote-engineer",
                        "title": "Engineer",
                        "companyName": "Remote Co",
                        "applicationLink": "https://jobs.example.com/remote-engineer",
                    }
                ]
            }
        )

    monkeypatch.setattr("src.app.jobs.httpx.post", failing_post)
    monkeypatch.setattr("src.app.jobs.httpx.get", available_himalayas)
    monkeypatch.setattr("src.app.jobs.time.sleep", lambda _seconds: None)
    result = JobProvider().search(
        SearchPlan(role="Engineer", location="Texas", title_variants=["Engineer"])
    )

    assert len(calls) == 3
    assert [posting.source for posting in result.postings] == ["Himalayas"]
    assert any("failed after 3 attempts" in caveat for caveat in result.source_caveats)
    assert all("test-jooble-secret" not in caveat for caveat in result.source_caveats)


def test_deduplication_uses_canonical_urls_and_employer_title_location():
    postings = [
        JobPosting(
            id="first",
            title="Data Analyst",
            company="Example Co",
            location="Bangalore",
            url="https://www.jobs.example.com/123?utm_source=jooble",
            source="Jooble",
        ),
        JobPosting(
            id="same-url",
            title="Different title",
            company="Different Co",
            location="Austin",
            url="https://jobs.example.com/123#details",
            source="Himalayas",
        ),
        JobPosting(
            id="same-details",
            title="Data Analyst",
            company="Example Co",
            location="Bangalore",
            url="https://other.example.com/456",
            source="Himalayas",
        ),
        JobPosting(
            id="unique",
            title="Software Engineer",
            company="Example Co",
            location="Bangalore",
            url="https://jobs.example.com/789",
            source="Himalayas",
        ),
    ]

    result = deduplicate_postings(postings)

    assert [posting.id for posting in result] == ["first", "unique"]
