"""Small process-local event journal for live UI updates."""

from __future__ import annotations

from datetime import datetime, timezone
from threading import Lock
from typing import Any

_lock = Lock()
_events: dict[str, list[dict[str, Any]]] = {}


def record_event(
    thread_id: str,
    node: str,
    status: str,
    message: str,
    data: dict[str, Any] | None = None,
) -> None:
    with _lock:
        stream = _events.setdefault(thread_id, [])
        stream.append(
            {
                "sequence": len(stream) + 1,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": node,
                "status": status,
                "message": message,
                "data": data or {},
            }
        )


def get_events(thread_id: str, after: int = 0) -> list[dict[str, Any]]:
    with _lock:
        return [event.copy() for event in _events.get(thread_id, []) if event["sequence"] > after]
