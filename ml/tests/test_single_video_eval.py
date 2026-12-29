import pytest

from ml.single_video_eval import combine, crossfit, fit, folds, load_scores, report


def fixture_table():
    return {str(i): (str(i % 2), combine(.1, .3), combine(.9, .7)) for i in range(20)}


def test_single_score_fusion_and_range():
    assert combine(.2, .6) == [.2, .6, .4]
    for invalid in (float("nan"), float("inf"), -.1, 1.1):
        with pytest.raises(ValueError):
            combine(invalid, .5)


def test_fold_coverage_and_repeatability():
    data = fixture_table()
    buckets = folds(data, 42)
    assert buckets == folds(dict(reversed(list(data.items()))), 42)
    assert sorted(sum(buckets, [])) == sorted(data)
    for group in buckets:
        assert len(group) == 4
        assert sum(data[key][0] == "0" for key in group) == 2


def test_holdout_does_not_set_own_cutoff():
    data = fixture_table()
    original = crossfit(data, 0, "balanced", 42)
    for key in folds(data, 42)[0]:
        data[key] = data[key][0], combine(.99, .3), combine(.01, .7)
    changed = crossfit(data, 0, "balanced", 42)
    assert changed["fold_cutoffs"][0] == original["fold_cutoffs"][0]
    assert changed["fp"] == changed["fn"] == 4


def test_ties_fpr_and_no_signal():
    tied = [(.8, False), (.8, True)] * 20
    assert fit(tied, "balanced") is None
    assert fit(tied, "max_fpr_05") is None
    rows = [(.9, True)] * 20 + [(.9, False)] + [(.2, False)] * 19
    assert fit(rows, "max_fpr_05") == .9
    assert fit(rows[:-1] + [(.9, False)], "max_fpr_05") is None


def test_full_report():
    result = report(fixture_table())
    assert result["equal_mean"]["auc"] == 1
    assert result["deepfakeguard"]["balanced"]["tp"] == 20
    assert result["genconvit"]["max_fpr_05"]["fp"] == 0


def test_alignment_rejects_duplicates_and_missing(tmp_path):
    paths = [tmp_path / name for name in ("a.csv", "b.csv", "manifest.csv")]
    paths[2].write_text("pair_id,generator,source_video_id,source_photo\ngroupa_001,g,s,d\n")
    for path in paths[:2]:
        path.write_text("pair_id,clip\n")
    with pytest.raises(ValueError, match="Missing"):
        load_scores(paths)
    paths[0].write_text("pair_id,clip\ngroupa_001,original\ngroupa_001,original\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_scores(paths)