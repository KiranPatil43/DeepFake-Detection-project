"""Contract, origin, and configuration tests for Part 01.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m pytest backend/tests -q
"""

import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import app

client = TestClient(app)

EXPECTED_HEALTH = {
    "status": "ok",
    "api_version": "v1",
    "device": "cpu",
    "model_status": "not_loaded",
}

ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_health_returns_exact_contract() -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == EXPECTED_HEALTH


def test_health_has_no_prediction_fields() -> None:
    response = client.get("/api/v1/health")

    prediction_fields = {"score", "verdict", "label", "confidence", "result"}
    assert prediction_fields.isdisjoint(response.json().keys())


@pytest.mark.parametrize("origin", ALLOWED_ORIGINS)
def test_allowed_origin_receives_cors_header(origin: str) -> None:
    response = client.get("/api/v1/health", headers={"Origin": origin})

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_unlisted_origin_receives_no_cors_header() -> None:
    response = client.get(
        "/api/v1/health", headers={"Origin": "https://example.com"}
    )

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_cors_preflight_for_allowed_origin() -> None:
    response = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://127.0.0.1:5173",
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert (
        response.headers["access-control-allow-origin"]
        == "http://127.0.0.1:5173"
    )
    assert "GET" in response.headers["access-control-allow-methods"]


def test_frontend_origins_parsing_trims_and_drops_empty() -> None:
    settings = Settings(
        _env_file=None,
        FRONTEND_ORIGINS=" http://localhost:5173 , ,http://127.0.0.1:5173 ",
    )

    assert settings.frontend_origins == ALLOWED_ORIGINS


def test_settings_defaults_need_no_env_file() -> None:
    settings = Settings(_env_file=None)

    assert settings.APP_ENV == "development"
    assert settings.DEVICE == "cpu"
    assert settings.frontend_origins == ALLOWED_ORIGINS


def test_analyses_require_a_file_and_known_id() -> None:
    assert client.post("/api/v1/analyses").status_code == 400
    assert client.get("/api/v1/analyses/some-id").status_code == 404