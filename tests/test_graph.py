from __future__ import annotations

import uuid

import pytest
from langgraph.types import Command

from src.app import graph as graph_module
from src.app.analytics import summarize_demand, summarize_salary
from src.app.graph import compose_brief, dispatch_analysis, graph
from src.app.models import JobPosting
from src.app.telemetry import get_events


@pytest.fixture(autouse=True)
def disable_external_llm(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def _pause_value(result: dict) -> dict:
    return result["__interrupt__"][0].value


def _approved_empty_run(role: str, location: str, monkeypatch):
    calls = []

    def empty_search(self, plan):
        calls.append(plan)
        return []

    monkeypatch.setattr(graph_module.JobProvider, "search", empty_search)
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {
            "thread_id": thread_id,
            "user_id": "test-user",
            "role": role,
            "location": location,
            "target_postings": 20,
        },
        config=config,
    )
    return thread_id, config, result, calls


def test_clear_request_skips_clarification_and_completes_after_plan_approval(monkeypatch):
    thread_id, config, result, calls = _approved_empty_run("Data Analyst", "Bangalore", monkeypatch)

    assert _pause_value(result)["kind"] == "plan_approval"
    result = graph.invoke(
        Command(resume={"approved": True}),
        config=config,
    )

    assert "brief" in result
    assert result["brief"]["observed_postings"] == 0
    assert result["brief"]["run_notes"]["questions_asked"] == []
    assert result["brief"]["salary"]["median"] is None
    assert len(calls) == 3
    assert result["thread_id"] == thread_id


@pytest.mark.parametrize("location", ["United States", "USA"])
def test_country_wide_us_location_uses_existing_scope_selector_without_clarification(
    location, monkeypatch
):
    _thread_id, config, result, _calls = _approved_empty_run(
        "Data Analyst", location, monkeypatch
    )

    assert _pause_value(result)["kind"] == "plan_approval"
    result = graph.invoke(Command(resume={"approved": True}), config=config)

    assert result["brief"]["location"] == location
    assert result["brief"]["run_notes"]["questions_asked"] == []


def test_ambiguous_request_clarifies_then_requires_plan_approval(monkeypatch):
    calls = []

    def empty_search(self, plan):
        calls.append(plan)
        return []

    monkeypatch.setattr(graph_module.JobProvider, "search", empty_search)
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {
            "thread_id": thread_id,
            "user_id": "test-user-ambiguous",
            "role": "Engineer",
            "location": "Texas",
            "target_postings": 20,
        },
        config=config,
    )
    assert _pause_value(result)["kind"] == "clarification"
    result = graph.invoke(
        Command(
            resume={
                "answers": {"specialty": "Software", "scope": "Austin"},
                "role": "Software Engineer",
                "location": "Austin",
            }
        ),
        config=config,
    )
    assert _pause_value(result)["kind"] == "plan_approval"
    result = graph.invoke(Command(resume={"approved": True}), config=config)

    assert result["brief"]["role"] == "Software Engineer"
    assert result["brief"]["location"] == "Austin"
    assert result["brief"]["run_notes"]["initial_request"] == "Engineer, Texas"
    assert result["brief"]["run_notes"]["answers_given"] == {
        "specialty": "Software",
        "scope": "Austin",
        "role": "Software Engineer",
        "location": "Austin",
    }
    assert len(calls) == 3


def test_parallel_dispatch_splits_more_than_200_postings_into_bounded_batches():
    postings = [
        JobPosting(
            id=f"job-{index}",
            title="Engineer",
            url=f"https://jobs.example.com/{index}",
            source="test",
        ).model_dump(mode="json")
        for index in range(205)
    ]

    sends = dispatch_analysis({"thread_id": "batch-test", "postings": postings})

    assert len(sends) == 5
    assert [len(send.arg["batch"]) for send in sends] == [50, 50, 50, 50, 5]


def test_full_graph_reduces_over_200_source_linked_postings(monkeypatch):
    postings = [
        JobPosting(
            id=f"job-{index}",
            title="Data Analyst",
            location="Bangalore",
            url=f"https://jobs.example.com/{index}",
            description="SQL and Python experience required.",
            source="test",
        )
        for index in range(205)
    ]
    monkeypatch.setattr(
        graph_module.JobProvider,
        "search",
        lambda self, plan: postings[: plan.target_postings],
    )
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "max_concurrency": 8}
    result = graph.invoke(
        {
            "thread_id": thread_id,
            "user_id": "test-over-200",
            "role": "Data Analyst",
            "location": "Bangalore",
            "target_postings": 250,
        },
        config=config,
    )
    result = graph.invoke(Command(resume={"approved": True}), config=config)

    brief = result["brief"]
    assert brief["observed_postings"] == 205
    assert len(brief["evidence"]) == 205
    assert brief["top_skills"][0]["posting_count"] == 205
    batches = [
        event
        for event in get_events(thread_id)
        if event["node"] == "extract_batch" and event["status"] == "completed"
    ]
    assert len(batches) == 5


def test_brief_does_not_claim_salary_calculations_without_currency():
    posting = JobPosting(
        id="missing-currency",
        title="Data Analyst",
        location="Austin, Texas",
        url="https://jooble.org/jdp/missing-currency",
        salary_min=100000,
        salary_max=120000,
        salary_period="year",
        salary_raw="100000-120000 per year",
        source="Jooble",
    )
    salary, salary_limitations = summarize_salary([posting], "INR")
    demand, demand_limitations = summarize_demand([posting])
    state = {
        "role": "Data Analyst",
        "location": "Austin, Texas",
        "currency": "INR",
        "target_postings": 1,
        "postings": [posting.model_dump(mode="json")],
        "analysis": {
            "skills": [],
            "salary": salary.model_dump(mode="json"),
            "demand": demand.model_dump(mode="json"),
            "insights": [],
            "salary_limitations": salary_limitations,
            "demand_limitations": demand_limitations,
            "extraction_warnings": [],
        },
    }

    brief = compose_brief(state)["brief"]

    assert brief["salary"]["median"] is None
    assert brief["recommendations"]["salary_band"] == (
        "Insufficient evidence to recommend a salary band"
    )
    assert not any("midpoint" in item for item in brief["run_notes"]["assumptions"])
    assert any("omitted currency" in item for item in brief["run_notes"]["limitations"])


def test_edited_approved_plan_drives_retrieval_and_final_brief(monkeypatch):
    observed_plans = []

    def empty_search(self, plan):
        observed_plans.append(plan)
        return []

    monkeypatch.setattr(graph_module.JobProvider, "search", empty_search)
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(
        {
            "thread_id": thread_id,
            "user_id": "test-edited-plan",
            "role": "Data Analyst",
            "location": "Bangalore",
            "target_postings": 100,
        },
        config=config,
    )
    plan = _pause_value(result)["plan"]
    plan.update(
        {
            "role": "Senior Data Analyst",
            "location": "Hyderabad",
            "title_variants": ["Senior Data Analyst"],
            "target_postings": 2,
        }
    )

    result = graph.invoke(
        Command(resume={"approved": True, "plan": plan}),
        config=config,
    )

    assert result["brief"]["role"] == "Senior Data Analyst"
    assert result["brief"]["location"] == "Hyderabad"
    assert result["brief"]["run_notes"]["limitations"][0].startswith(
        "Only 0 matched postings were returned against a target of 2"
    )
    assert observed_plans[0].role == "Senior Data Analyst"
    assert observed_plans[0].location == "Hyderabad"
    assert observed_plans[0].target_postings == 2


def test_user_currency_preference_persists_across_graph_threads():
    user_id = f"test-preference-{uuid.uuid4()}"
    first_thread = str(uuid.uuid4())
    first_config = {"configurable": {"thread_id": first_thread}}
    graph.invoke(
        {
            "thread_id": first_thread,
            "user_id": user_id,
            "role": "Data Analyst",
            "location": "Bangalore",
            "currency": "EUR",
        },
        config=first_config,
    )

    second_thread = str(uuid.uuid4())
    second_config = {"configurable": {"thread_id": second_thread}}
    graph.invoke(
        {
            "thread_id": second_thread,
            "user_id": user_id,
            "role": "Data Analyst",
            "location": "Bangalore",
        },
        config=second_config,
    )

    assert graph.get_state(second_config).values["currency"] == "EUR"
