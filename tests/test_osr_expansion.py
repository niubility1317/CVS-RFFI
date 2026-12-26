import numpy as np

from experiments.osr.expansion import ARMS, Expansion, advance, cycle


def test_conditional_expansion_cannot_open_without_new_winner_and_gain():
    prev,now,win,gain = np.meshgrid(*[[-1.,1.]]*4)
    result = advance(prev,now,win,gain,'conditional')
    assert np.array_equal(result>=0,(now>=0)&((prev>=0)|((win>=0)&(gain>=0))))
    assert np.all(advance(prev,now,win,gain,'additive')>=prev)


def test_cycle_resists_phase_and_amplitude():
    rng = np.random.default_rng(35)
    x = rng.normal(size=(5,2,256))
    np.testing.assert_allclose(cycle(x),cycle(3*np.stack([-x[:,1],x[:,0]],1)),atol=1e-11)


def test_rebuilt_history_is_per_record(tmp_path):
    rng = np.random.default_rng(35)
    x = rng.normal(size=(7,5,21,320))
    q = rng.normal(size=(4,21,320))
    base = Expansion.register(x[:4])
    current = Expansion.register(x[4:],base)
    current.save(tmp_path/'f.npz')
    restored = Expansion.load(tmp_path/'f.npz')
    s,trace = restored.scores(q)
    np.testing.assert_allclose(trace[:,0],base.scores(q)[0][:,ARMS.index('conditional')])
    assert np.all(s[:,ARMS.index('conditional')]<=s[:,ARMS.index('winner')])
    assert np.all(s[:,ARMS.index('conditional')]<=s[:,ARMS.index('refresh')])
    np.testing.assert_allclose(restored.verify_one(q[0],1)['margin'],s[0,-1])
