"""Health without initiating model loading."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from ..config import Settings, get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """The exact four-field health contract. No prediction fields."""

    status: Literal["ok"] = "ok"
    api_version: Literal["v1"] = "v1"
    device: Literal["cpu"]
    model_status: Literal["not_loaded", "loaded"] = "not_loaded"


@router.get("/health", response_model=HealthResponse)
def get_health(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> HealthResponse:
    """Return service status, configured device, and model state."""
    return HealthResponse(device=settings.DEVICE, model_status=request.app.state.jobs.model_status)