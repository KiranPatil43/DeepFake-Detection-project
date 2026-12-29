"""Local health and single-file analysis API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from .api.analyses import router as analyses_router
from .services.analysis import AnalysisJobs
from .api.health import router as health_router
from .config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        await run_in_threadpool(app.state.jobs.sifta.close)


def create_app() -> FastAPI:
    """Build the application with CORS limited to configured origins."""
    settings = get_settings()
    app = FastAPI(
        title="Deepfake Detection API",
        lifespan=lifespan,
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.frontend_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=[],
    )
    app.state.jobs = AnalysisJobs()
    app.include_router(analyses_router, prefix="/api/v1")
    app.include_router(health_router, prefix="/api/v1")
    return app


app = create_app()