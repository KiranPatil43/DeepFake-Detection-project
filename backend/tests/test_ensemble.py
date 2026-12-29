"""Phase 13. Offline tests without weights, Torch or personal files."""
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services import analysis
from ml import ensemble as e
from ml.results import AnalysisResult

URL = "/api/v1/analyses"
MP4 = b"\x00\x00\x00\x18ftypisom"


def test_engine_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    app = create_app()
    client = TestClient(app)
    monkeypatch.setattr(analysis,"prepare_model",lambda:pytest.fail("unexpected load"))
    reply = client.post(URL+"?engine=ensemble",files={"file":("pic.jpg",b"\xff\xd8\xfftest")})
    assert reply.status_code==400 and reply.json()["detail"]=="ensemble_requires_video"
    assert not app.state.jobs.busy
    assert client.post(URL+"?engine=other",files={"file":("v.mp4",MP4)}).status_code==422


@pytest.mark.parametrize("failure",[True,False])
def test_job_contract(monkeypatch: pytest.MonkeyPatch, failure: bool) -> None:
    app = create_app()
    client = TestClient(app)
    paths: list[Path] = []
    monkeypatch.setattr(analysis,"prepare_model",lambda: object())
    def fake(path: Path, session: Any, cfg: Any, explain: bool, *, sifta_features: Any) -> e.EnsembleResult:
        assert sifta_features is app.state.jobs.sifta
        paths.append(path)
        assert explain and path.read_bytes()==MP4
        if failure:
            raise RuntimeError("private-path")
        return e.EnsembleResult("video",reason="ambiguous_tracking",ensemble={"experimental_label":None})
    monkeypatch.setattr(e,"analyze_ensemble",fake)
    post = client.post(URL+"?engine=ensemble&explain=true",files={"file":("file name.MP4",MP4)})
    assert post.status_code==202
    get = client.get(URL+"/"+post.json()["analysis_id"])
    assert get.headers["cache-control"]=="no-store" and "private-path" not in get.text
    assert not paths[0].exists() and not app.state.jobs.busy
    if failure:
        assert get.json()["error"]=="analysis_failed" and get.json()["result"] is None
    else:
        assert get.json()["result"]["ensemble"]["experimental_label"] is None


def test_boundary_and_detections() -> None:
    assert e.label(.04999)=="REAL" and e.label(.05)=="FAKE"
    with pytest.raises(e.p.Stop):
        e.label(float("nan"))
    assert e.mapped(np.array([-1,2,32,56]+[0]*10+[.9]),128,100,64,50)==(0,4,62,96)
    assert e.mapped(np.zeros(15),128,100,64,50) is None
    assert e.passes(3,.4) and not e.passes(4,.3999) and not e.passes(2,1.0)


@pytest.fixture
def setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple:
    session = SimpleNamespace(providers=["CPUExecutionProvider"])
    path = tmp_path/"video.mp4"
    path.write_bytes(MP4)
    monkeypatch.setattr(e.p.base,"check_video",lambda *_: None)
    monkeypatch.setattr(e.p.base,"sha256_of",lambda *_:e.p.base.DG_HASH)
    monkeypatch.setattr(e.p.base,"WORKER",path)
    monkeypatch.setattr(e.p,"candidate",lambda *_:{})
    monkeypatch.setattr(e.p,"gc_scores",lambda _: (.65,.35))
    monkeypatch.setattr(e,"_features",lambda *_: (None,None))
    monkeypatch.setattr(e.p.base,"sifta_features",lambda _:dict(count=4))
    monkeypatch.setattr(e.p,"fuse",lambda *_:dict(margin=.0376,experimental_label="FAKE",sifta_score=.9))
    return path,session,e.MLConfig()


@pytest.mark.parametrize("reason,coverage,expected",[
    ("insufficient_coverage",1.0,"REAL"),("no_usable_face_samples",.3,None),
    ("ambiguous_tracking",.8,None),("threshold_not_validated",1.0,"REAL")
])
def test_routes(setup: tuple, monkeypatch: pytest.MonkeyPatch, reason: str,
                coverage: float, expected: str | None) -> None:
    calls = []
    def scan(path: Path, session: Any, cfg: Any, fallback: bool) -> tuple:
        calls.append(fallback)
        result = AnalysisResult("video",reason="threshold_not_validated" if fallback else reason,
                                fake_score=.2,quality={"primary_coverage":coverage})
        return result,SimpleNamespace(selected=lambda _: [0]*4),[]
    def primary(result: AnalysisResult, inputs: list) -> list:
        if result.reason!="threshold_not_validated":
            raise e.p.Stop(result.reason,False)
        return [0]*4
    monkeypatch.setattr(e,"_scan",scan)
    monkeypatch.setattr(e.p.base,"primary",primary)
    result = e.analyze_ensemble(*setup)
    assert calls==([False,True] if reason in ("insufficient_coverage","no_usable_face_samples") else [False])
    assert result.verdict=="inconclusive" and result.fake_score==.2
    assert result.ensemble["experimental_label"]==expected
    assert result.ensemble["margin"]==(.0376 if expected else None)
    if coverage==.3:
        assert result.reason=="insufficient_primary_support"


def test_failure_has_no_prediction(setup: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any) -> None:
        raise e.p.Stop("candidate_hash_mismatch")
    monkeypatch.setattr(e.p,"candidate",fail)
    result = e.analyze_ensemble(*setup)
    assert result.processing_status=="failed" and result.reason=="candidate_hash_mismatch"
    assert not result.ensemble