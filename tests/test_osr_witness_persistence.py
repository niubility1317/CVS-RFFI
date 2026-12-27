import numpy as np
import pytest

from experiments.osr import witness_persistence as p, branch_correlation as b
from experiments.osr.score import methods


def test_intervals_reset_only_after_real_rejection():
    good=np.ones((1,2))
    bad=-good
    def apply(prev,base,gap):
        return p.screen(np.array([base]),gap,np.zeros(2),prev)
    s=apply(None,0.,bad)
    assert (s[0]>=0).tolist()==[True,False,False,False,False]
    s=apply(s,1.,good)
    assert (s[0]>=0).tolist()==[True,True,False,True,False]
    s=apply(s,-1.,good)
    assert (s<0).all()
    assert (apply(s,1.,good)>0).all()
    x=np.column_stack((np.arange(101),np.zeros(101)))
    np.testing.assert_array_equal(p.lower_bounds(x),[[2,0],[2,0],[2,2]])
    with pytest.raises(ValueError):
        p.lower_bounds(np.array([[np.nan,0.]]))


def test_cached_and_online_histories(tmp_path):
    rng=np.random.default_rng(60)
    x=rng.normal(size=(9,5,p.DEPTH,320)).astype('f')*.02
    for j,width in b.w.VIEWS:
        x[:,:,j,width:]=0.
    names=tuple('abcdefghi')
    ids=tuple(map(str,range(45)))
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=reference=None
    cfg=dict(branch_ref='r59',splits=['s6','s8'])
    folder=tmp_path/'r59/osr'
    folder.mkdir(parents=True)
    qids=np.arange(5)
    q=x[8]
    for start,n in ((0,6),(6,8)):
        def enroll(module,previous):
            return module.Membership.register(names[start:n],ids[5*start:5*n],
                    x[start:n],previous=previous,params=params if not start else None,space=p.SPACE)
        model=enroll(p,model)
        reference=enroll(b,reference)
        base,h,v=reference.gate.trace(q)
        np.savez(folder/f'pred-{n}.npz',ids=qids,space=b.SPACE,names=names[:n],arms=b.ARMS,
                 split=f's{n}',evidence=h,witness=v)
        path=tmp_path/f'{n}.npz'
        model.save(path)
        model=p.Membership.load(path)
        s=model.scores(q,space=p.SPACE)[0]
        np.testing.assert_allclose(s[:,:4],base[:,[0,1,2,6]],atol=1e-9)
        cached=p.cached_replay(tmp_path/'r60',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert ((s[:,[5,7]]<0)|(s[:,[4,6]]>=0)).all()
        assert ((s[:,4:]<0)|(s[:,3:4]>=0)).all()
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r60',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['screen_6'])
        first=model.gate.params['screen_6'].copy()
    assert methods({'verifier':'witness_persistence'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
