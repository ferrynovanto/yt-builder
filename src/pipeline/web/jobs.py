"""Thread-safe background job runner with live progress and cooperative cancellation."""

from __future__ import annotations

import inspect
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from ..progress import JobCancelled, RunContext


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._contexts: dict[str, RunContext] = {}

    def submit(
        self,
        kind: str,
        slug: str | None,
        fn: Callable[..., Any],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]

        def _on_progress(pct: int, msg: str) -> None:
            with self._lock:
                job_ref = self._jobs.get(job_id)
                if job_ref and job_ref["status"] not in {"cancelled", "done", "failed"}:
                    job_ref["progress"] = pct
                    job_ref["message"] = msg
                    logs = job_ref.setdefault("logs", [])
                    if not logs or logs[-1] != f"[{pct}%] {msg}":
                        logs.append(f"[{pct}%] {msg}")
                        if len(logs) > 200:
                            del logs[:-200]

        ctx = RunContext(on_progress=_on_progress)
        job = {
            "id": job_id,
            "kind": kind,
            "slug": slug,
            "status": "queued",
            "progress": 0,
            "message": f"Queued {kind}...",
            "logs": [f"[0%] Queued {kind}..."],
            "created_at": _utc_now(),
            "started_at": None,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._contexts[job_id] = ctx

        def _runner() -> None:
            with self._lock:
                if self._jobs[job_id]["status"] == "cancelling" or ctx.is_cancelled():
                    self._jobs[job_id]["status"] = "cancelled"
                    self._jobs[job_id]["message"] = "Stopped by user"
                    self._jobs[job_id]["finished_at"] = _utc_now()
                    return
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["started_at"] = _utc_now()
                self._jobs[job_id]["progress"] = max(1, self._jobs[job_id]["progress"])

            try:
                call_kwargs = dict(kwargs)
                if "ctx" in inspect.signature(fn).parameters and "ctx" not in call_kwargs:
                    call_kwargs["ctx"] = ctx
                res = fn(*args, **call_kwargs)
                with self._lock:
                    if ctx.is_cancelled():
                        self._jobs[job_id]["status"] = "cancelled"
                        self._jobs[job_id]["message"] = "Stopped by user"
                    else:
                        self._jobs[job_id]["status"] = "done"
                        self._jobs[job_id]["progress"] = 100
                        self._jobs[job_id]["result"] = _make_json_safe(res)
                    self._jobs[job_id]["finished_at"] = _utc_now()
            except JobCancelled:
                with self._lock:
                    self._jobs[job_id]["status"] = "cancelled"
                    self._jobs[job_id]["message"] = "Stopped by user"
                    self._jobs[job_id]["finished_at"] = _utc_now()
            except Exception as exc:
                with self._lock:
                    if ctx.is_cancelled():
                        self._jobs[job_id]["status"] = "cancelled"
                        self._jobs[job_id]["message"] = "Stopped by user"
                    else:
                        self._jobs[job_id]["status"] = "failed"
                        self._jobs[job_id]["error"] = str(exc)
                        self._jobs[job_id]["message"] = f"Failed: {exc}"
                    self._jobs[job_id]["finished_at"] = _utc_now()

        thread = threading.Thread(target=_runner, daemon=True)
        thread.start()
        return dict(job)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            ctx = self._contexts.get(job_id)
            if not job:
                return None
            if job["status"] in {"queued", "running"}:
                job["status"] = "cancelling"
                job["message"] = "Stopping..."
        if ctx:
            ctx.cancel()
        with self._lock:
            return dict(self._jobs[job_id])

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())
        items.sort(key=lambda j: j["created_at"], reverse=True)
        return [dict(j) for j in items[:limit]]


def _make_json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, dict):
        return {str(k): _make_json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_make_json_safe(v) for v in val]
    if hasattr(val, "model_dump"):
        return val.model_dump()
    return str(val)


job_manager = JobManager()
