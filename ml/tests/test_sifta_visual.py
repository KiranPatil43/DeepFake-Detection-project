import json

import numpy as np
import pytest

from ml import visual
from ml.sifta_visual import blocks, design, evaluate, fit, score_one


def fixture() -> tuple:
    x = np.random.default_rng(92).uniform(.01,.99,(20,3586))
    y = np.tile([False,True],10)
    return x,y,[list(range(i,i+4)) for i in range(0,20,4)]


def test_same_earlier_scores() -> None:
    x,y,groups = fixture()
    _,earlier = visual.evaluate(x[:,:2562],y,groups)
    _,current = evaluate(x,y,groups)
    np.testing.assert_allclose(earlier["combined"],current["prior"],atol=1e-10)


def test_clip_weight_and_normalization() -> None:
    x,_,_ = fixture()
    b,p = blocks(x[:-4])
    for k in ("clip_mean","clip_sd"):
        np.testing.assert_allclose(b[k].mean(0),0.,atol=1e-10)
        assert np.sum(b[k]**2)/16 == pytest.approx(1.)
    hold,_ = blocks(x[-4:],p)
    base,full = design(hold,"prior"),design(hold,"combined")
    delta = full@full.T - base@base.T
    expected = sum(hold[k]@hold[k].T/2 for k in ("clip_mean","clip_sd"))
    np.testing.assert_allclose(delta,expected,atol=1e-9)


def test_no_leakage() -> None:
    x,y,groups = fixture()
    _,a = evaluate(x,y,groups)
    y[:4] = ~y[:4]
    x[1:4] *= .1
    _,b = evaluate(x,y,groups)
    for k in a:
        assert a[k][0]==pytest.approx(b[k][0])
    groups[0][0],groups[1][0] = groups[1][0],groups[0][0]
    with pytest.raises(ValueError,match="Split source"):
        evaluate(x,y,groups)


def test_single_video_and_zero_variation() -> None:
    x,y,_ = fixture()
    x[:,3074:] = 0.
    model = json.loads(json.dumps(fit(x[1:],y[1:])))
    r = x[0]
    args = [r[0],r[1],r[2:1282],r[1282:2562],r[2562:3074],r[3074:]]
    out = score_one(model,*args)
    assert out["verdict"]=="inconclusive" and not out["validated"] and np.isfinite(out["margin"])
    model["columns"] = []
    with pytest.raises(ValueError):
        score_one(model,*args)


@pytest.mark.parametrize("idx,value",[(0,1.1),(1282,-1.),(2562,np.nan),(3074,-1.)])
def test_invalid(idx: int,value: float) -> None:
    x,_,_ = fixture()
    x[0,idx] = value
    with pytest.raises(ValueError):
        blocks(x)