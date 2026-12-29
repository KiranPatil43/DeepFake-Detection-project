import numpy as np
import pytest

from ml import error_analysis as ea
from ml import sifta_visual as sv


def sample() -> tuple:
    x = np.random.default_rng(123).uniform(.01,.99,(20,3586))
    y = np.tile([False,True],10)
    return x,y,[list(range(i,i+4)) for i in range(0,20,4)]


def test_replay_and_label_isolation() -> None:
    x,y,groups = sample()
    ids = ea.buckets(groups,len(x))
    _,old = sv.evaluate(x,y,groups)
    a,flags,settings = ea.evaluate(x,y,ids)
    np.testing.assert_allclose(a[:,0],old["combined"],atol=1e-10)
    y[:4] = ~y[:4]
    x[1:4] *= .1
    b,other,changed = ea.evaluate(x,y,ids)
    assert settings["0"]==changed["0"]
    np.testing.assert_allclose(a[0],b[0],atol=1e-10)
    assert flags["threshold"][0]==other["threshold"][0]


def test_split_source() -> None:
    x,_,b = sample()
    b[0][0],b[1][0]=b[1][0],b[0][0]
    with pytest.raises(ValueError,match="leakage"):
        ea.buckets(b,len(x))


def test_cutoff_ties_and_flag_none() -> None:
    y = np.array([False,True]*3)
    assert ea.choose(np.zeros((6,3)),y)==(0,None)
    pred = np.tile([1.,1.,-1.],(6,1))
    assert ea.choose(pred,y)[0]==2
    pred[0,1] = np.nan
    with pytest.raises(ValueError):
        ea.choose(pred,y)


def test_review_matches_actual_crop() -> None:
    frame = dict(pair_id="p",clip="original",frame_index="1")
    primary = dict(frame,baseline_category="primary",baseline_box="[0,0,10,10]")
    a = dict(frame,box="[0, 0, 10, 10]",label="partial_face")
    b = dict(frame,box="[4,5,9,9]",label="full_face")
    assert ea.review_map([primary],[a,b])=={("p","original"):["partial_face"]}
    with pytest.raises(ValueError):
        ea.review_map([primary],[a,a])


def test_outer_generator_isolation() -> None:
    x,y,groups = sample()
    f = ea.buckets(groups,len(x))
    g = np.tile([0,0,1,1],5)
    a,_,p = ea.evaluate(x,y,f,g)
    y[g==0] = ~y[g==0]
    b,_,q = ea.evaluate(x,y,f,g)
    assert p["0"]==q["0"]
    np.testing.assert_array_equal(a[g==0],b[g==0])