import json

import numpy as np
import pytest

from ml.visual import blocks, design, evaluate, fit, ridge, score_one
from ml.nonlinear import fit_model, margin


def fixture() -> tuple:
    x = np.random.default_rng(347).uniform(.05,.95,(20,2562))
    return x, np.tile([False,True],10), [list(range(i,i+4)) for i in range(0,20,4)]


def test_reproduce_quadratic() -> None:
    x,y,_ = fixture()
    previous = np.full((len(x),9),.5)
    previous[:,[0,2]] = x[:,:2]
    model = fit_model(previous,y,"quadratic_dg_sifta")
    b,_ = blocks(x)
    w,bias = ridge(b["scores"],y)
    np.testing.assert_allclose(b["scores"]@w+bias,margin(model,x[:,:2]),atol=1e-10)


def test_train_fold_scaling() -> None:
    x,_,_ = fixture()
    b,p = blocks(x[4:])
    for k in ("mean","sd"):
        np.testing.assert_allclose(b[k].mean(0),0.,atol=1e-10)
        assert np.sum(b[k]**2)/16 == pytest.approx(1.)
    t,_ = blocks(x[:4],p)
    combined = design(t,"combined")
    other = t["scores"] @ t["scores"].T
    for k in ("mean","sd"):
        other += (t[k] @ t[k].T)/2
    np.testing.assert_allclose(combined @ combined.T,other,atol=1e-10)


def test_source_split_and_no_leakage() -> None:
    x,y,b = fixture()
    _,a = evaluate(x,y,b)
    y[:4] = ~y[:4]
    x[1:4] *= .5
    _,c = evaluate(x,y,b)
    for k in a:
        assert a[k][0] == pytest.approx(c[k][0])
    b[0][0],b[1][0] = b[1][0],b[0][0]
    with pytest.raises(ValueError,match="Split source"):
        evaluate(x,y,b)


def test_roundtrip_one_video() -> None:
    x,y,_ = fixture()
    x[:,1282:] = 0.
    m = json.loads(json.dumps(fit(x[1:],y[1:])))
    r = score_one(m,x[0,0],x[0,1],x[0,2:1282],x[0,1282:])
    assert not r["validated"] and r["verdict"]=="inconclusive" and np.isfinite(r["margin"])
    with pytest.raises(ValueError):
        score_one(m,.1,.1,x[0,2:1200],x[0,1282:])


@pytest.mark.parametrize("col,value", [(0,2.),(2,np.nan),(1282,-.1)])
def test_invalid(col: int,value: float) -> None:
    x,_,_ = fixture()
    x[0,col] = value
    with pytest.raises(ValueError):
        blocks(x)