import numpy as np
import pytest

from ml.temporal import EPS, NAMES, describe, score_one, train, video_features


def test_chronological_changes():
    a = describe([(1,0.),(3,.5),(8,1.)])
    b = describe([(1,0.),(3,1.),(8,.5)])
    assert a == pytest.approx([1,np.sqrt(1/6),.5])
    assert b[:2] == pytest.approx(a[:2])
    assert b[2] == .75


@pytest.mark.parametrize("seq",[[], [(1,.4)], [(2,.4),(1,.8)], [(1,.3),(1,.2)],
                                [(1,.3),(2,1.01)], [(1,.3),(2,np.nan)]])
def test_bad_series(seq):
    with pytest.raises(ValueError):
        describe(seq)


def test_consistent_inputs_and_precision():
    d = [(0,.3),(5,.3),(10,.6)]
    s = [(0,.1),(10,.2),(20,.3),(30,.4)]
    a = video_features([.3,.8,.25004],d,s)
    assert len(a)==9 and a[3]==.6 and a[6]==.4
    for scores in [[.4,.8,.25],[.3,.8,.251]]:
        with pytest.raises(ValueError):
            video_features(scores,d,s)


def test_temporal_one_video():
    model = dict(format="temporal-v1",features=NAMES.copy(),epsilon=EPS,cutoff=.5,
                 params=train(np.array([[.1]*9,[.9]*9]),np.array([0,1])).to_dict())
    seq=[(0,.4),(2,.6)]
    r=score_one(model,[.5]*3,seq,seq)
    assert r["verdict"]=="inconclusive" and not r["validated"] and 0<r["score"]<1
    model["features"].reverse()
    with pytest.raises(ValueError):
        score_one(model,[.5]*3,seq,seq)