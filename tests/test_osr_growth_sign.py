import numpy as np
import pytest

from experiments.osr import growth_sign as m, band_growth as r73,band_span
from experiments.osr.score import methods


def test_monotone_both_axes_and_exact_positive_control():
    value,prob=np.meshgrid(np.linspace(-1.,1.,121),np.linspace(0.,1.,51))
    full=m.aggregate(value.ravel(),prob.ravel()).reshape(*value.shape,3)
    signed=full[:,:,2]
    assert np.all(np.diff(signed,axis=0)>=0) and np.all(np.diff(signed,axis=1)>=0)
    assert np.min(np.diff(full[:,:,0],axis=0))<0
    np.testing.assert_array_equal(signed[value>=0],full[:,:,0][value>=0])
    np.testing.assert_array_equal(signed[25],full[25,:,0])
    np.testing.assert_array_equal(full[:,:,1],value)


def test_blind_replay_without_previous_scores(tmp_path):
    rng=np.random.default_rng(745)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    new=old=None
    q=x[8]
    cfg=dict(branch_ref='previous',splits=['s6','s8'])
    dst=tmp_path/'previous/osr'
    dst.mkdir(parents=True)
    qids=np.arange(len(q))
    for start,n in [(0,6),(6,8)]:
        def register(module,previous):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n],previous,params if start==0 else None,space=m.SPACE)
        new=register(m,new)
        old=register(r73,old)
        before,h,w,z=old.gate.full(q)
        np.savez(dst/f'pred-{n}.npz',names=old.names,ids=qids,space=r73.SPACE,arms=r73.ARMS,
                 split=f's{n}',evidence=h,witness=w,predictive=z)
        file=tmp_path/f'{n}.npz'
        new.save(file)
        new=m.Membership.load(file)
        output=new.scores(q,space=m.SPACE)[0]
        np.testing.assert_allclose(output,m.cached_replay(tmp_path/'current',cfg,new,qids)[0],atol=1.e-10)
        np.testing.assert_allclose(output[:,5],before[:,7],atol=1.e-10)
        np.testing.assert_allclose(output[:,4],before[:,4],atol=1.e-10)
        assert new.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(output[0,7])
        with pytest.raises(ValueError):
            m.cached_replay(tmp_path/'current',cfg,new,qids[::-1])
        with pytest.raises(ValueError):
            r73.Membership.load(file)
    assert methods(dict(verifier='device_predictive',predictive_model='growth_sign'))==(m.ARMS,m.PRIMARY)
