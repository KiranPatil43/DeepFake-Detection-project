"""Synthetic tests for the offline, grouped classifier experiment."""
import json

import numpy as np
import pytest

from ml.nonlinear import NAMES, OPTIONS, SETS, SPECS, choose, evaluate, fit_model, margin, score_one


def fixture() -> tuple:
    rng = np.random.default_rng(722)
    return rng.uniform(.01,.99,(40,9)), np.tile([False,True],20), [list(range(i,i+8)) for i in range(0,40,8)]


@pytest.mark.parametrize("name", list(SPECS))
def test_single_video(name: str) -> None:
    x,y,_ = fixture()
    model = json.loads(json.dumps(fit_model(x,y,name)))
    cols = SETS[SPECS[name][1]]
    batch = margin(model, x[:,cols])
    result = score_one(model, {NAMES[j]:x[0,j] for j in cols})
    assert result["margin"] == pytest.approx(batch[0])
    assert result["verdict"]=="inconclusive" and not result["validated"]
    assert result["experimental_flag"] == (batch[0] >= 0)


@pytest.mark.parametrize("name", ["rbf_three", "quadratic_three"])
def test_nonlinear_xor_and_constant_column(name: str) -> None:
    x = np.full((16,9), .5)
    x[:,:2] = np.tile([[.1,.1],[.1,.9],[.9,.1],[.9,.9]],(4,1))
    y = x[:,0]!=x[:,1]
    model = fit_model(x,y,name)
    assert np.array_equal(margin(model,x[:,:3])>=0,y)
    assert sum(model["coef"]) == pytest.approx(0,abs=1e-9)
    x[1,0] = np.nan
    with pytest.raises(ValueError):
        margin(model,x[:,:3])


def test_no_outer_label_leakage() -> None:
    x,y,b = fixture()
    _,scores,selected = evaluate(x,y,b)
    y[:8] = ~y[:8]
    _,other,changed = evaluate(x,y,b)
    assert selected[0] == changed[0]
    for k in scores:
        np.testing.assert_array_equal(scores[k][:8],other[k][:8])
    assert choose({k:np.zeros(len(y)) for k in OPTIONS},y)=="stack"


def test_split_pair_rejected() -> None:
    x,y,b = fixture()
    b[0][0],b[1][0] = b[1][0],b[0][0]
    with pytest.raises(ValueError,match="Split source"):
        evaluate(x,y,b)