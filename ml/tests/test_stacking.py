"""Checks for single-video stacking, including fold isolation."""
import json

import numpy as np
import pytest

from ml.stacking import EPS, FEATURES, features, heldout, train, score_video
from ml.train_stack import partition


def test_analytic_solution():
    x = np.array([[.2], [.8]])
    model = train(x, np.array([0, 1]))
    b = model.weight[0]
    # The scaled inputs are -1,+1. At the optimum b = 2/(1+exp(b)).
    assert b == pytest.approx(2/(1+np.exp(b)))
    assert abs(model.intercept)<1e-9


def test_constant_and_saturated():
    x = np.array([[0., 1., .5]]*4)
    np.testing.assert_allclose(train(x,np.array([1,0,0,1])).predict(x), .5)


@pytest.mark.parametrize("s", [np.nan, np.inf, -.1, 1.01])
def test_bad_scores(s):
    with pytest.raises(ValueError):
        features(np.array([[0., s, .5]]))


def test_heldout_excludes_own_labels_and_features():
    x = np.random.default_rng(42).random((20,3))
    y = np.arange(20)%2
    groups = [list(range(i,i+4)) for i in range(0,20,4)]
    old = heldout(x,y,groups)
    y[:4]=1-y[:4]
    x[0]=1
    new = heldout(x,y,groups)
    np.testing.assert_allclose(old[1:4],new[1:4])
    with pytest.raises(ValueError):
        heldout(x,y,groups+[groups[0]])


def test_one_video_and_serialization():
    x = np.array([[.1,.3,.2],[.5,.6,.98]])
    model = dict(format="video-stack-v1",features=list(FEATURES),epsilon=EPS,cutoff=.5,
                 params=train(x,np.array([0,1])).to_dict())
    result=score_video(json.loads(json.dumps(model)),deepfakeguard=.5,genconvit=.6,sifta=.98)
    assert result["experimental_flag"] and result["verdict"]=="inconclusive"
    model["features"].reverse()
    with pytest.raises(ValueError):
        score_video(model,deepfakeguard=.5,genconvit=.6,sifta=.98)


def test_pair_partition():
    table={str(i):(str(i%2),[],[]) for i in range(100)}
    keys=[(p,c) for p in table for c in ("original","manipulated")]
    parts=partition(table,keys,42)
    for group in parts:
        assert len(group)==40 and all((i^1) in group for i in group)
        assert sum(int(keys[i][0])%2 for i in group)==20