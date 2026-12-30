import numpy as np
import pytest
from experiments.osr import budget_fast as fast, budget_blocks as blocks
from experiments.osr import budget_quotient as physical
from experiments.osr import joint_history_verifier as history


def test_rolled_guard_equals_every_independently_registered_prior():
    rng=np.random.default_rng(923)
    x=rng.normal(size=(11,5,history.WIDTH))
    e=rng.uniform(.1,1.,size=(11,5,history.AUX))
    full=blocks.calibrate(x,e)
    q=x[:2,2]
    r=e[:2,2]
    packed=list(fast.guard_prefixes(full,q,r))
    for n,fast_score in zip((6,8,11),packed,strict=True):
        prefix=blocks.calibrate(x[:n],e[:n])
        slow=history.scores(prefix,q,r)[:,:,history.METHODS.index('paired')]
        assert np.allclose(fast_score,np.tanh(.5*slow),atol=1.e-10)


def test_partial_reuse_is_bitwise_independent_of_future_entries():
    rng=np.random.default_rng(804)
    obs=physical.measure(rng.normal(size=(162,2,256)))
    q=tuple(x[:2] for x in obs)
    full=tuple(x[2:] for x in obs)
    visible=tuple(x[:120] for x in full)
    table=rng.normal(size=(2,6,4,2))
    grams=physical.similarity(q,full).reshape(2,8,20,6)
    ref=physical.similarity(q,visible).reshape(2,6,20,6)
    assert np.array_equal(grams[:,:6],ref)
    training=physical.learn(visible,rng.normal(size=(120,6,3,2)))
    expected=physical.estimated(q,visible,table,training)
    assert np.allclose(fast.increment(grams[:,:6],table,training[:2]),expected[:,0])


def test_missing_registration_rejected():
    with pytest.raises(ValueError):
        fast.PackedVerifier.prepare(fast.base.Verifier())
