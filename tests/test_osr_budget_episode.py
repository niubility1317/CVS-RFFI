from pathlib import Path
import numpy as np
import pytest

from experiments.osr import budget_episode as ep
from experiments.osr.budget_density import packet


def test_trials_have_same_gallery_size_without_self_or_omitted_identity():
    n=6
    ids=np.arange(120)
    g=np.stack(np.broadcast_arrays(ids[:,None],ids[None]),axis=-1)
    for positive,negative in ep.trials(g,n):
        assert positive.shape==negative.shape==(24,n-1,16,2)
        assert not (positive[...,0]==positive[...,1]).any()
        assert ((positive[...,0]//20==positive[...,1]//20).sum((1,2))==16).all()
        assert not (negative[...,0]//20==negative[...,1]//20).any()


def test_dynamic_classifier_boundary_and_no_query_coupling(tmp_path):
    rng=np.random.default_rng(6)
    def unit(x):
        return x/np.linalg.norm(x,axis=-1,keepdims=True)
    v=(unit(rng.normal(size=(122,256))+1j*rng.normal(size=(122,256))),
       unit(rng.normal(size=(122,7,12))),unit(rng.normal(size=(122,7,12))))
    bank=tuple(x[:120] for x in v)
    d=ep.Detector.fit('abcdef',range(120),bank,'s')
    d.save(tmp_path/'model.npz')
    model=ep.Detector.load(tmp_path/'model.npz',d.names,d.ids,bank,'s')
    q=tuple(x[120:] for x in v)
    ref=rng.normal(size=(2,6,2))
    G=np.zeros((2,6))
    r=np.zeros(2)
    with pytest.raises(ValueError):
        d.score(q,G,r,space='s')
    scores=d.score(q,G,r,historical=ref,space='s')[0]
    assert np.array_equal(scores[:,ep.ARMS.index('stable_or_episode')],ref[:,0,0])
    single=model.score(tuple(x[:1] for x in q),G[:1],r[:1],historical=ref[:1],space='s')[0]
    assert np.allclose(single[0],scores[0])
    assert np.array_equal(scores[:,0],scores[:,-1])
