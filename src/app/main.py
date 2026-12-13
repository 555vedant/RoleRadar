"""Root-deployed FastAPI service for the LangGraph API and bundled Command Center."""

from __future__ import annotations

import asyncio
import os
import re
import uuid
from pathlib import Path
from threading import Lock
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from langgraph.types import Command

from src.app.graph import graph
from src.app.models import RunRequest, RunStatus
from src.app.telemetry import get_events, record_event

load_dotenv()

app = FastAPI(
    title="Talent Market Scout",
    description="Source-linked talent market intelligence with human approval gates.",
    version="1.0.0",
)
_static_index = Path(__file__).parent / "static" / "index.html"
_runs: dict[str, dict[str, Any]] = {}
_runs_lock = Lock()
_background_tasks: set[asyncio.Task[Any]] = set()


def _input_state(request: RunRequest, thread_id: str) -> dict[str, Any]:
    role, location = request.role, request.location
    if request.query:
        parts = re.split(r"\s*,\s*", request.query, maxsplit=1)
        if (not role or not location) and len(parts) != 2:
            raise HTTPException(
                status_code=422,
                detail="Provide role and location separately, or use a query like 'Data Analyst, Bangalore'.",
            )
        if not role:
            role = parts[0].strip()
        if not location and len(parts) == 2:
            location = parts[1].strip()
    if not role or not location:
        raise HTTPException(status_code=422, detail="Both role and location are required.")
    return {
        "thread_id": thread_id,
        "user_id": request.user_id,
        "role": role,
        "location": location,
        "seniority": request.seniority,
        "work_mode": request.work_mode,
        "employment_type": request.employment_type,
        "currency": request.currency,
        "target_postings": request.target_postings,
    }


def _run_graph(thread_id: str, inputs: dict[str, Any]) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}, "max_concurrency": 8}
    try:
        result = graph.invoke(inputs, config=config)
    except Exception as exc:
        message = _safe_error(exc)
        record_event(thread_id, "graph", "error", message)
        payload = {"thread_id": thread_id, "status": "failed", "error": message}
        with _runs_lock:
            _runs[thread_id] = payload
        return payload

    interruptions = result.get("__interrupt__", [])
    if interruptions:
        value = getattr(interruptions[0], "value", None)
        pause = value if isinstance(value, dict) else {"message": str(value)}
        record_event(
            thread_id,
            str(pause.get("kind", "human_review")),
            "paused",
            "Run paused for human input.",
            pause,
        )
        payload = {"thread_id": thread_id, "status": "paused", "pause": pause}
    elif result.get("cancelled"):
        payload = {"thread_id": thread_id, "status": "cancelled"}
    else:
        brief = result.get("brief")
        payload = {"thread_id": thread_id, "status": "completed", "brief": brief}
        record_event(thread_id, "graph", "completed", "Market brief is ready.")
    with _runs_lock:
        _runs[thread_id] = payload
    return payload


def _run_resume(thread_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}, "max_concurrency": 8}
    try:
        result = graph.invoke(Command(resume=payload), config=config)
    except Exception as exc:
        message = _safe_error(exc)
        record_event(thread_id, "graph", "error", message)
        failed = {"thread_id": thread_id, "status": "failed", "error": message}
        with _runs_lock:
            _runs[thread_id] = failed
        return failed
    interruptions = result.get("__interrupt__", [])
    if interruptions:
        value = getattr(interruptions[0], "value", None)
        pause = value if isinstance(value, dict) else {"message": str(value)}
        record_event(
            thread_id,
            str(pause.get("kind", "human_review")),
            "paused",
            "Run paused for human input.",
            pause,
        )
        resumed = {"thread_id": thread_id, "status": "paused", "pause": pause}
    elif result.get("cancelled"):
        resumed = {"thread_id": thread_id, "status": "cancelled"}
    else:
        resumed = {
            "thread_id": thread_id,
            "status": "completed",
            "brief": result.get("brief"),
        }
        record_event(thread_id, "graph", "completed", "Market brief is ready.")
    with _runs_lock:
        _runs[thread_id] = resumed
    return resumed


def _schedule(function: Any, *args: Any) -> None:
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _safe_error(exc: Exception) -> str:
    message = str(exc)
    for name in (
        "GEMINI_API_KEY",
        "JOOBLE_API_KEY",
        "HIMALAYAS_API_KEY",
    ):
        secret = os.getenv(name)
        if secret:
            message = message.replace(secret, "[redacted]")
    return f"{type(exc).__name__}: {message}"


@app.get("/", include_in_schema=False)
async def command_center() -> FileResponse:
    return FileResponse(_static_index, media_type="text/html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "talent-market-scout"}


@app.post("/api/runs", response_model=RunStatus)
async def start_run(request: RunRequest) -> RunStatus:
    thread_id = str(uuid.uuid4())
    inputs = _input_state(request, thread_id)
    with _runs_lock:
        _runs[thread_id] = {"thread_id": thread_id, "status": "running"}
    _schedule(_run_graph, thread_id, inputs)
    return RunStatus(thread_id=thread_id, status="running")


@app.post("/api/runs/{thread_id}/resume", response_model=RunStatus)
async def resume_run(thread_id: str, payload: dict[str, Any]) -> RunStatus:
    with _runs_lock:
        current = _runs.get(thread_id)
    if not current or current.get("status") != "paused":
        raise HTTPException(status_code=409, detail="This run is not waiting for human input.")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Resume payload must be a JSON object.")

    with _runs_lock:
        _runs[thread_id] = {"thread_id": thread_id, "status": "running"}
    _schedule(_run_resume, thread_id, payload)
    return RunStatus(thread_id=thread_id, status="running")


@app.get("/api/runs/{thread_id}", response_model=RunStatus)
async def get_run(thread_id: str) -> RunStatus:
    with _runs_lock:
        result = _runs.get(thread_id)
    if not result:
        raise HTTPException(status_code=404, detail="Run not found in this service process.")
    return RunStatus.model_validate(result)


@app.get("/api/runs/{thread_id}/events")
async def run_events(
    thread_id: str, after: int = Query(default=0, ge=0)
) -> dict[str, Any]:
    with _runs_lock:
        if thread_id not in _runs:
            raise HTTPException(status_code=404, detail="Run not found in this service process.")
    return {"events": get_events(thread_id, after)}
