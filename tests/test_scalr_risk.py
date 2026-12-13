import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_risk as m
from experiments.pamf_phase2_practical.milkr import scalr_shortlist as prior
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_null_outcomes_do_not_move_conditional_boundary():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(30, 9))
    gap = rng.normal(size=30)
    old = np.arange(len(gap)) < 15
    valid = np.arange(len(gap)) % 3 != 1
    fit = lambda: m.residual(x, gap, old, valid, 5, (1, 1, 1))
    expected = fit()
    x[~valid] *= -30
    gap[~valid] *= -1
    np.testing.assert_allclose(fit(), expected, atol=1e-10)
    np.testing.assert_array_equal(m.residual(x, gap, old, ~np.ones(30, bool), 5, (1, 1, 1)), 0.)


def test_old_budget_and_smallest_tie():
    old = np.arange(10) < 5
    gap = np.ones(10)
    step = lambda delta: m.budget(gap, delta, old, np.ones(10, bool), 5)
    assert step(-3.*np.ones(10)) == 0.
    assert step(-3.*(~old)) == pytest.approx(.4)


def test_boundary_only_and_streaming():
    f, q = example(271, 130), example(175, 93)
    y = np.repeat(np.arange(26), 5)
    ids = np.array([f'p{j}' for j in range(len(y))])
    last = anchor = baseline = template = None
    for lo, hi in ((0, 6), (6, 11), (11, 16), (16, 26)):
        s = slice(lo*5, hi*5)
        args = (take(f,s), None, f['teacher_probs'][s], y[s], ids[s], dict(fixed(),ridge=.001))
        last = m.fit(*args, last, anchor)
        baseline = prior.fit(*args, baseline, template)
        if lo == 0:
            anchor, template = last, baseline
            continue
        values = last.evaluate(q, None, None)
        expected = baseline.evaluate(q, None, None)['parallel']
        np.testing.assert_allclose(values['parallel'], expected, atol=1e-10)
        assert set(values) == set(m.arms(5, hi-6))
        one = last.evaluate(take(q, [31]), None, None)
        for name, v in values.items():
            np.testing.assert_allclose(v[31], one[name][0], atol=1e-10)
            for part in (slice(0,6),slice(6,None)):
                np.testing.assert_array_equal(v[:,part].argmax(1), expected[:,part].argmax(1))
        if hi == 11:
            np.testing.assert_allclose(values['joint'],values['conditional_stage'],atol=1e-9)
        assert not ((values['protect'].argmax(1)>=6) & (expected.argmax(1)<6)).any()
        assert not ((values['release'].argmax(1)<6) & (expected.argmax(1)>=6)).any()


def test_physical_support_and_missing_freeze(tmp_path):
    cfg = runner.read(runner.RISK)
    jobs = [runner.suite.expected(runner.local(cfg,p),r) for p,r in runner.units(cfg)]
    assert cfg['input_path']=='S0Q0' and len(set.union(*jobs))==387
    with pytest.raises(FileNotFoundError):
        runner.verify(cfg, tmp_path)
    with pytest.raises(ValueError, match='unique'):
        list(m.folds(np.repeat(np.arange(11),5), np.zeros(55)))
    with pytest.raises(ValueError, match='K=5'):
        m.arms(1, 5)


def test_switch_diagnosis_separates_cohorts_and_detects_rank_drift():
    from experiments.pamf_phase2_practical.scalr_stability_readout import boundary_rows
    y = np.array([0, 6, 11, 12])
    new = np.array([6, 6, 11, 11])
    old = np.zeros(4, int)
    rows = dict(parallel=np.array([6, 0, 11, 0]), full=np.array([0, 6, 0, 11]))
    def inspect():
        return boundary_rows('P01', '2-1', 10, y, rows, dict.fromkeys(rows, old), new)
    stats = {r['cohort']:r for r in inspect() if r['arm']=='full'}
    assert stats['old']['corrected'] == stats['past_new']['corrected'] == 1
    assert stats['added']['lost'] == stats['added']['null_switch'] == 1
    rows['full'][-1] = 12
    with pytest.raises(ValueError, match='Boundary changed identities'):
        inspect()
