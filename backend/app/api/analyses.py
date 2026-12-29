"""One multipart upload per job, with a private temporary file."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import Any, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from ..config import get_settings
from ..services import analysis

router = APIRouter(prefix="/analyses", tags=["analyses"])


def save_upload(upload: UploadFile, ext: str) -> Path:
    with NamedTemporaryFile(prefix="facecheck-", suffix=ext, delete=False) as dest:
        path = Path(dest.name)
        try:
            copyfileobj(upload.file, dest, length=1024 * 1024)
            dest.flush()
        except Exception:
            dest.close()
            path.unlink(missing_ok=True)
            raise
    return path


async def validate(upload: UploadFile) -> str:
    ext = Path(upload.filename or "").suffix.lower()
    header = await upload.read(12)
    await upload.seek(0)
    if not header:
        raise HTTPException(400, "empty_file")
    valid = (
        (ext in {".jpg", ".jpeg"} and header.startswith(b"\xff\xd8\xff"))
        or (ext == ".png" and header.startswith(b"\x89PNG\r\n\x1a\n"))
        or (ext == ".mp4" and header[4:8] == b"ftyp")
    )
    if not valid:
        raise HTTPException(415, "unsupported_format")
    cfg = analysis.CONFIG
    limit = cfg.max_video_bytes if ext == ".mp4" else cfg.max_image_bytes
    if upload.size is None or upload.size > limit:
        raise HTTPException(413, "file_too_large")
    return ext


@router.post("", status_code=202)
async def submit(
    request: Request, background: BackgroundTasks, explain: bool = False,
    engine: Literal["baseline", "ensemble"] = "baseline",
) -> dict[str, str]:
    origin = request.headers.get("origin")
    if origin and origin not in get_settings().frontend_origins:
        raise HTTPException(403, "origin_not_allowed")
    size = request.headers.get("content-length", "")
    if not size.isdecimal():
        raise HTTPException(411, "length_required")
    if int(size) > analysis.CONFIG.max_video_bytes + 65536:
        raise HTTPException(413, "file_too_large")
    jobs: analysis.AnalysisJobs = request.app.state.jobs
    if jobs.busy:
        raise HTTPException(429, "analysis_busy")
    jobs.busy = True
    path = None
    queued = False
    try:
        async with request.form(max_files=1, max_fields=0) as form:
            upload = form.get("file")
            if not isinstance(upload, UploadFile) or len(form) != 1:
                raise HTTPException(400, "one_file_required")
            ext = await validate(upload)
            if engine == "ensemble" and ext != ".mp4":
                raise HTTPException(400, "ensemble_requires_video")
            try:
                session = await run_in_threadpool(analysis.prepare_model)
                jobs.model_status = "loaded"
            except Exception:
                jobs.model_status = "not_loaded"
                raise HTTPException(503, "model_unavailable") from None
            path = await run_in_threadpool(save_upload, upload, ext)
        key = jobs.enqueue()
        background.add_task(jobs.run, key, path, session, explain, engine)
        queued = True
        return {"analysis_id": key, "status": "queued"}
    except OSError:
        raise HTTPException(503, "storage_unavailable") from None
    finally:
        if not queued:
            jobs.busy = False
            if path:
                path.unlink(missing_ok=True)


@router.get("/{analysis_id}")
async def get_analysis(
    analysis_id: str, request: Request, response: Response
) -> dict[str, Any]:
    jobs: analysis.AnalysisJobs = request.app.state.jobs
    jobs.prune()
    job = jobs.items.get(analysis_id)
    if job is None:
        raise HTTPException(404, "analysis_not_found")
    response.headers["Cache-Control"] = "no-store"
    return {
        "analysis_id": analysis_id, "status": job.status,
        "result": job.result, "error": job.error,
    }