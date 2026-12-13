import time

from fastapi.testclient import TestClient

from src.app import main as main_module


def _wait_for_status(client: TestClient, thread_id: str, expected: str) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/runs/{thread_id}")
        assert response.status_code == 200
        run = response.json()
        if run["status"] == expected:
            return run
        time.sleep(0.03)
    raise AssertionError(f"Run did not reach {expected} before timeout.")


def test_root_serves_command_center_and_api_run_resumes(monkeypatch):
    from src.app import graph as graph_module

    monkeypatch.setattr(graph_module.JobProvider, "search", lambda self, plan: [])
    with TestClient(main_module.app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "Joveo" in page.text
        assert client.get("/api/health").json()["status"] == "ok"

        started = client.post(
            "/api/runs",
            json={
                "role": "Data Analyst",
                "location": "Bangalore",
                "target_postings": 20,
            },
        )
        assert started.status_code == 200
        run = _wait_for_status(client, started.json()["thread_id"], "paused")
        assert run["pause"]["kind"] == "plan_approval"

        resumed = client.post(
            f"/api/runs/{run['thread_id']}/resume",
            json={"approved": True},
        )
        assert resumed.status_code == 200
        completed = _wait_for_status(client, run["thread_id"], "completed")
        assert completed["brief"]["observed_postings"] == 0
        events = client.get(f"/api/runs/{run['thread_id']}/events").json()["events"]
        assert any(event["node"] == "fetch_postings" for event in events)
