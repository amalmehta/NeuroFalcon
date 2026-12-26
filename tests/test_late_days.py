import numpy as np

from neurofalcon import late_days as ld
from neurofalcon.sessions import Run


def fake(T=4000, seed=0, gain=1.0, W=None):
    rng = np.random.default_rng(seed)
    v = np.convolve(rng.normal(size=T + 50), np.ones(20) / 20, "same")[:T]
    v = np.stack([v, np.roll(v, 300)], 1)
    W = np.random.default_rng(9).normal(size=(96, 2)) if W is None else W
    drive = np.vstack([v[5:], np.zeros((5, 2))]) @ W.T * 8 * gain
    s = rng.poisson(np.clip(1 + drive, 0.05, 6)).astype(np.uint8)
    return Run(None, "Run1_20201030", s, v.astype(np.float32), np.zeros(T, bool), np.ones(T, bool)), W


def test_r2_matches_the_harness_metric():
    from sklearn.metrics import r2_score
    rng = np.random.default_rng(1)
    t = rng.normal(size=(500, 2)) * [1, 3]
    p = t + rng.normal(size=t.shape)
    assert np.isclose(ld.r2(p, t), r2_score(t, p, multioutput="variance_weighted"))


def test_lost_needs_a_channel_that_used_to_fire():
    week, day = np.array([10, 10, 0.2, 1.0]), np.array([1.0, 9.0, 0.0, 0.3])
    assert ld.lost(week, day).tolist() == [0]


def test_same_tuning_is_similar_and_new_tuning_is_not():
    a, W = fake(seed=1)
    b, _ = fake(seed=2, W=W)
    c, _ = fake(seed=3, W=np.random.default_rng(5).normal(size=(96, 2)))
    assert ld.similarity(ld.tuning([a]), ld.tuning([b])) > 0.9
    assert abs(ld.similarity(ld.tuning([a]), ld.tuning([c]))) < 0.4


def test_within_day_sees_a_weaker_signal():
    strong, W = fake(seed=1)
    weak, _ = fake(seed=1, gain=0.01, W=W)
    assert ld.within_day([strong], 2000) > ld.within_day([weak], 2000) + 0.1


def test_verdicts_use_the_written_bars():
    e, l = ld.EARLY, ld.LATE
    d = {"r2": {e[0]: .5, e[1]: .5, l[0]: .3, l[1]: .3}, "r2_early_variance": {l[0]: .42, l[1]: .42},
         "silenced": {k: {x: .45 for x in e} for k in l}, "r2_retrained": {l[0]: .35, l[1]: .35},
         "tuning_similarity": {e[0]: .8, e[1]: .7, l[0]: .6, l[1]: .5}, "within_day": {e[0]: .3, e[1]: .3, l[0]: .25, l[1]: .25}}
    v = ld.verdicts(d)
    assert [v[k]["supported"] for k in "MCTLS"] == [True, False, True, False, False]
