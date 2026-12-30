"""A tiny in-process background job queue (one worker) for training runs.

Jobs live in memory: they survive while the server runs and are listed by `/api/jobs`. Trained
models themselves are written to disk, so nothing important is lost on restart."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    id: str
    kind: str
    params: dict
    status: str = "queued"          # queued | running | done | failed
    progress: float = 0.0
    message: str = "Waiting in queue"
    log: list[str] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None

    def public(self) -> dict:
        d = asdict(self)
        d["log"] = d["log"][-50:]
        return d


class JobManager:
    def __init__(self, workers: int = 1):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, params: dict, fn: Callable[[Callable[[float, str], None]], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, params=params)
        with self._lock:
            self._jobs[job.id] = job

        def progress(frac: float, msg: str) -> None:
            job.progress = max(0.0, min(1.0, float(frac)))
            job.message = msg
            if not job.log or job.log[-1] != msg:
                job.log.append(f"{time.strftime('%H:%M:%S')}  {msg}")

        def run():
            job.status, job.started_at, job.message = "running", time.time(), "Starting"
            try:
                job.result = fn(progress)
                job.status, job.progress, job.message = "done", 1.0, "Finished"
            except Exception as e:  # report the failure to the client instead of crashing the worker
                job.status, job.error = "failed", f"{type(e).__name__}: {e}"
                job.log.append(traceback.format_exc(limit=3))
            finally:
                job.finished_at = time.time()

        self._pool.submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def busy(self) -> bool:
        return any(j.status in ("queued", "running") for j in self._jobs.values())


jobs = JobManager()
