import numpy as np
import pytest

from experiments.osr import budget_blocks as blocks
from experiments.osr import joint_history_verifier as history
from experiments.pamf_phase2_practical.io import read


def test_disjoint_enrollment_quartets_and_two_day_binding(tmp_path):
    for n in blocks.STAGES:
        ix=[blocks.block_ids(n,b) for b in range(4)]
        assert np.array_equal(np.sort(np.concatenate(ix)),np.arange(n*20))
        for b in range(4):
            assert np.array_equal(ix[b]//20,np.repeat(np.arange(n),5))
            assert np.all((ix[b]%20)//5==b)
    bad=read('configs/osr_budget_251.json')
    bad['shared_blocks_from']='unrelated'
    with pytest.raises(ValueError):
        blocks.block_paths(bad,tmp_path)


def test_history_registers_two_then_three_new_devices():
    rng=np.random.default_rng(8)
    x=rng.normal(size=(11,5,history.WIDTH))
    e=rng.uniform(low=.1,high=.5,size=(11,5,history.AUX))
    base=blocks.calibrate(x[:8],e[:8])
    assert [a[0] for a in base[0]]==[6,8]
    scores=history.scores(base,x[:3,0],e[:3,0])
    assert scores.shape==(3,8,len(history.METHODS)) and np.isfinite(scores).all()
    expanded=blocks.calibrate(x,e)
    assert [a[0] for a in expanded[0]]==[6,8,11]
    assert np.allclose(history.scores(expanded,x[:3,0],e[:3,0])[:,:8,0],
                       np.minimum(scores[:,:,0],history.scores(expanded,x[:3,0],e[:3,0])[:,:8,0]))
    assert np.array_equal(scores,history.scores(base,x[:3,0],e[:3,0]))


def test_same_membership_decision_as_single_packet_and_no_name_replacement():
    x=np.random.default_rng(32).normal(size=(5,11,4,2))
    winner=np.array([0,1,6,9,10])
    extra=np.arange(5.)
    anchor=winner[::-1]
    z,_=blocks.mixture(x,winner,extra,anchor)
    assert np.allclose(z[:,0],x[np.arange(5),winner].sum(-1).mean(1)+np.tanh(extra*.5))
    assert np.allclose(z[:,-1],x[np.arange(5),anchor].sum(-1).mean(1)+np.tanh(extra*.5))
    assert np.allclose(z[:1],blocks.mixture(x[:1],winner[:1],extra[:1],anchor[:1])[0])
    with pytest.raises(ValueError):
        blocks.mixture(x,winner+1,extra,anchor)
