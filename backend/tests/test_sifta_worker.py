"""Exercise real pipes with a tiny test child. No video, weights or network."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import time

from fastapi.testclient import TestClient
import pytest

from backend.app.main import create_app
from backend.app.services.sifta import SiftaWorker
from ml.standalone import Stop


def test_detector_reuses_weights_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from ml import sifta_service as service
    calls: list[str] = []
    detector = SimpleNamespace(device="cpu", model=SimpleNamespace(training=False))

    def load() -> SimpleNamespace:
        calls.append("load")
        return detector

    def extract(model: SimpleNamespace, path: Path) -> dict:
        assert model is detector
        calls.append(str(path))
        return {"seen": str(path)}

    monkeypatch.setattr(service, "check_video", lambda path, cfg: calls.append("check"))
    monkeypatch.setattr(service.sifta, "load_detector", load)
    monkeypatch.setattr(service.sifta, "verify_assets", lambda: calls.append("verify"))
    monkeypatch.setattr(service, "extract", extract)
    model = service.Detector()
    assert calls == []
    assert model.analyze(Path("a")) == {"seen": "a"}
    assert model.analyze(Path("b")) == {"seen": "b"}
    assert calls == ["check", "load", "a", "check", "verify", "b"]
    detector.model.training = True
    assert model.analyze(Path("c")) == {"error": "sifta_device_error"}
    assert calls[-2:] == ["check", "verify"]


CHILD = """
import json, sys, time
for raw in sys.stdin.buffer:
    token, path = json.loads(raw)
    if path == "hang":
        time.sleep(10)
    if path == "crash":
        sys.exit(1)
    if path == "malformed":
        print("bad", flush=True)
        continue
    if path == "stale":
        token = "previous"
    result = {"seen": path}
    if path == "failure":
        result = {"error": "sifta_load_failed"}
    if path == "private":
        result = {"error": "do not leak private path"}
    if path == "missing":
        result = {"reason": "insufficient_sifta_faces", "count": 2}
    print(json.dumps([token, result]), flush=True)
"""


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch) -> SiftaWorker:
    def start(self: SiftaWorker) -> subprocess.Popen[bytes]:
        return subprocess.Popen([sys.executable, "-u", "-c", CHILD],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    monkeypatch.setattr(SiftaWorker, "_start", start)
    return SiftaWorker(idle=10, timeout=5)


def test_reuse_and_shutdown(worker: SiftaWorker) -> None:
    app = create_app()
    app.state.jobs.sifta = worker
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert worker._proc is None
        assert worker(Path("a b.mp4")) == {"seen": "a b.mp4"}
        proc = worker._proc
        assert proc is not None
        assert worker(Path("missing"))["reason"] == "insufficient_sifta_faces"
        assert worker(Path("second.mp4")) == {"seen": "second.mp4"}
        assert worker._proc is proc
    assert proc.poll() is not None and worker._proc is None
    worker.close()


@pytest.mark.parametrize("case,reason", [
    ("failure", "sifta_load_failed"), ("private", "sifta_worker_failed"),
    ("crash", "sifta_worker_failed"), ("stale", "sifta_worker_failed"),
    ("malformed", "sifta_worker_failed"), ("hang", "sifta_timeout")
])
def test_failure_discards_process(worker: SiftaWorker, case: str, reason: str) -> None:
    try:
        worker(Path("first"))
        proc = worker._proc
        if case == "hang":
            worker.timeout = .15
        with pytest.raises(Stop) as exc:
            worker(Path(case))
        assert exc.value.reason == reason and exc.value.failed
        assert proc is not None and proc.poll() is not None and worker._proc is None
        worker.timeout = 5
        assert worker(Path("next")) == {"seen": "next"}
    finally:
        worker.close()


def test_idle_release_and_dead_process_restart(worker: SiftaWorker) -> None:
    try:
        worker(Path("first"))
        proc = worker._proc
        assert proc is not None
        proc.kill()
        proc.wait(timeout=5)
        worker.idle = .1
        assert worker(Path("second"))["seen"] == "second"
        new = worker._proc
        assert new is not None and new is not proc
        deadline = time.monotonic() + 5
        while new.poll() is None and time.monotonic() < deadline:
            time.sleep(.03)
        assert new.poll() is not None and worker._proc is None
    finally:
        worker.close()