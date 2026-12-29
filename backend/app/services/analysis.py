"""Single-worker, bounded in-memory job store for the local CPU demo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Any, Literal
from uuid import uuid4

from starlette.concurrency import run_in_threadpool

from ml.config import MLConfig
from ml.results import AnalysisResult

from .sifta import SiftaWorker

CONFIG = MLConfig()


def prepare_model() -> Any:
    from ml.model import load_session
    return load_session(CONFIG)


def analyze(path: Path, session: Any, explain: bool) -> AnalysisResult:
    from ml import analyze_image, analyze_video
    if path.suffix == ".mp4":
        return analyze_video(path, config=CONFIG, model_session=session)
    return analyze_image(path, config=CONFIG, model_session=session, explain=explain)


@dataclass
class Job:
    status: str = "queued"
    result: dict[str, Any] | None = None
    error: str | None = None
    finished: float | None = None


class AnalysisJobs:
    """State transitions run on the event loop. Only inference runs in a thread."""

    def __init__(self) -> None:
        self.items: dict[str, Job] = {}
        self.sifta = SiftaWorker()
        self.busy = False
        self.model_status: Literal["loaded", "not_loaded"] = "not_loaded"

    def prune(self) -> None:
        cutoff = monotonic() - 900
        for key, job in list(self.items.items()):
            if job.finished is not None and job.finished < cutoff:
                del self.items[key]

    def enqueue(self) -> str:
        self.prune()
        while len(self.items) >= 32:
            del self.items[next(iter(self.items))]
        key = uuid4().hex
        self.items[key] = Job()
        return key

    async def run(self, key: str, path: Path, session: Any, explain: bool,
                  engine: Literal["baseline", "ensemble"] = "baseline") -> None:
        job = self.items[key]
        job.status = "running"
        try:
            if engine == "ensemble":
                from ml.ensemble import analyze_ensemble
                result = await run_in_threadpool(
                    analyze_ensemble, path, session, CONFIG, explain, sifta_features=self.sifta
                )
            else:
                result = await run_in_threadpool(analyze, path, session, explain)
            if result.processing_status == "completed":
                job.result = result.to_dict()
                job.status = "completed"
            else:
                job.status = "failed"
                job.error = result.reason or "analysis_failed"
        except Exception:
            # Never include local paths or exceptions in the browser response.
            job.status = "failed"
            job.error = "analysis_failed"
        finally:
            try:
                path.unlink(missing_ok=True)
            finally:
                job.finished = monotonic()
                self.busy = False