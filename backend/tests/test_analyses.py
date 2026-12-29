"""Part 03 API tests use isolated job stores and never require personal media."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services import analysis
from ml.config import MLConfig
from ml.results import AnalysisResult

URL = "/api/v1/analyses"
JPEG = b"\xff\xd8\xfftest"
MP4 = b"\x00\x00\x00\x18ftypisom"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(analysis, "prepare_model", lambda: object())
    return TestClient(create_app())


@pytest.mark.parametrize("name,data,media", [
    ("चित्र.JPEG", JPEG, "image"), ("sample.mp4", MP4, "video"),
    ("test.png", b"\x89PNG\r\n\x1a\n", "image"),
])
def test_single_media(client: TestClient, monkeypatch: pytest.MonkeyPatch,
                      name: str, data: bytes, media: str) -> None:
    seen = []

    def process(path: Path, session: Any, explain: bool) -> AnalysisResult:
        seen.append((path, path.read_bytes(), explain))
        return AnalysisResult(media, reason="no_usable_face")

    monkeypatch.setattr(analysis, "analyze", process)
    reply = client.post(URL + "?explain=true", files={"file": (name, data)})
    assert reply.status_code == 202 and reply.json()["status"] == "queued"
    response = client.get(URL + "/" + reply.json()["analysis_id"])
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert body["status"] == "completed"
    assert body["result"]["media_type"] == media
    assert body["result"]["fake_score"] is None
    assert seen[0][1:] == (data, True)
    assert seen[0][0].name != name and not seen[0][0].exists()
    assert client.get("/api/v1/health").json()["model_status"] == "loaded"


@pytest.mark.parametrize("name,data,status", [
    ("a.jpg", b"", 400), ("a.mp4", JPEG, 415), ("a.png", JPEG, 415),
    ("a.jpg", MP4, 415), ("test.gif", b"GIF89a", 415),
])
def test_invalid(client: TestClient, name: str, data: bytes, status: int) -> None:
    assert client.post(URL, files={"file": (name, data)}).status_code == status


def test_one_file_and_limits(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    file = ("file", ("a.jpg", JPEG))
    assert client.post(URL, files=[file, file]).status_code == 400
    assert client.post(URL, files={"other": file[1]}).status_code == 400
    monkeypatch.setattr(analysis, "CONFIG", MLConfig(max_image_bytes=2))
    assert client.post(URL, files=[file]).status_code == 413


def test_origin(client: TestClient) -> None:
    origin = "http://127.0.0.1:5173"
    reply = client.options(URL, headers={
        "Origin": origin, "Access-Control-Request-Method": "POST",
    })
    assert reply.headers["access-control-allow-origin"] == origin
    assert "POST" in reply.headers["access-control-allow-methods"]
    assert client.post(URL, headers={"Origin": "https://example.com"}).status_code == 403


def test_unavailable(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> None:
        raise RuntimeError("private location")

    monkeypatch.setattr(analysis, "prepare_model", missing)
    reply = client.post(URL, files={"file": ("a.jpg", JPEG)})
    assert reply.status_code == 503 and "private" not in reply.text


@pytest.mark.parametrize("raises", [False, True])
def test_failure_cleanup(client: TestClient, monkeypatch: pytest.MonkeyPatch,
                         raises: bool) -> None:
    paths = []

    def fail(path: Path, session: Any, explain: bool) -> AnalysisResult:
        paths.append(path)
        if raises:
            raise RuntimeError("private location")
        return AnalysisResult("video", processing_status="failed", reason="video_decode_failed")

    monkeypatch.setattr(analysis, "analyze", fail)
    for _ in range(2):
        reply = client.post(URL, files={"file": ("test.mp4", MP4)})
        response = client.get(URL + "/" + reply.json()["analysis_id"])
        assert "private" not in response.text
        body = response.json()
        assert body["status"] == "failed" and body["result"] is None
        assert body["error"] == ("analysis_failed" if raises else "video_decode_failed")
        assert not paths[-1].exists()


def test_job_expiry_and_busy() -> None:
    app = create_app()
    jobs = app.state.jobs
    jobs.busy = True
    key = jobs.enqueue()
    client = TestClient(app)
    assert client.get(URL + "/" + key).json()["status"] == "queued"
    assert client.post(URL, files={"file": ("a.jpg", JPEG)}).status_code == 429
    jobs.items[key].finished = -901.0
    assert client.get(URL + "/" + key).status_code == 404