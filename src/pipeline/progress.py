"""Cooperative cancellation and progress reporting primitives for pipeline jobs."""

from __future__ import annotations

import subprocess
import threading
from typing import Callable


class JobCancelled(Exception):
    """Raised when a running pipeline job is stopped by the user."""


class RunContext:
    """Thread-safe cancellation token, subprocess tracker, and progress reporter."""

    def __init__(
        self,
        on_progress: Callable[[int, str], None] | None = None,
    ) -> None:
        self.cancel_event = threading.Event()
        self._on_progress = on_progress
        self._proc_lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()

    def progress(self, pct: float, message: str) -> None:
        clamped = max(0, min(100, int(round(pct))))
        if self._on_progress is not None:
            self._on_progress(clamped, message)

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled("Stopped by user")

    def sleep(self, seconds: float) -> None:
        """Interruptible sleep in 0.25s slices."""
        remaining = max(0.0, float(seconds))
        while remaining > 0.0:
            self.check_cancelled()
            step = min(0.25, remaining)
            if self.cancel_event.wait(step):
                raise JobCancelled("Stopped by user")
            remaining -= step

    def register_process(self, proc: subprocess.Popen) -> None:
        with self._proc_lock:
            self._procs.add(proc)
        if self.cancel_event.is_set():
            self._terminate_proc(proc)

    def unregister_process(self, proc: subprocess.Popen) -> None:
        with self._proc_lock:
            self._procs.discard(proc)

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._proc_lock:
            procs = list(self._procs)
        for proc in procs:
            self._terminate_proc(proc)

    def sub_context(
        self,
        start_pct: float,
        end_pct: float,
        prefix: str = "",
    ) -> "RunContext":
        """Create a child RunContext sharing cancellation/processes and mapping progress into [start_pct, end_pct]."""
        lo = float(start_pct)
        hi = float(end_pct)

        def _mapped_progress(child_pct: int, msg: str) -> None:
            ratio = max(0.0, min(1.0, float(child_pct) / 100.0))
            mapped = lo + (hi - lo) * ratio
            self.progress(mapped, f"{prefix}{msg}" if prefix else msg)

        child = RunContext(on_progress=_mapped_progress if self._on_progress is not None else None)
        child.cancel_event = self.cancel_event
        child._proc_lock = self._proc_lock
        child._procs = self._procs
        return child

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
        except Exception:
            pass


NOOP_CTX = RunContext()
