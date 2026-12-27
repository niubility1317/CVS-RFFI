import numpy as np
import pytest

from experiments.osr import template_density as m,partial_identity as ref,band_span
from experiments.osr.score import methods


def test_each_negative_is_a_completely_removed_tx_with_matching_index():
    rng=np.random.default_rng(771)
    x=rng.normal(size=(2,30,50))
    K=x@x.swapaxes(1,2)
    a,b,counts=m.observations(K)
    assert a.shape==(6,5,2) and b.shape==(6,5,5,2) and counts.sum()==30
    for i in (0,3,5):
        for j in (0,2,5):
            if i==j:
                continue
            f=2
            ix=np.arange(30).reshape(6,5)
            bank=np.delete(np.delete(ix,f,axis=1),j,axis=0).ravel()
            model=band_span.fit(K[:,bank][:,:,bank],4)
            q=ix[j,f]
            z=ref.responses(model,K[:,q:q+1][:,:,bank],K[:,q,q,None])
            np.testing.assert_allclose(b[i,j-int(j>i),f],z[0,:,i-int(i>j)])
    x[:,11:15]*=100.
    shifted=m.observations(x@x.swapaxes(1,2))[1]
    for i in [0,1,3,4,5]:
        np.testing.assert_allclose(b[i,2-int(i<2),0],shifted[i,2-int(i<2),0])


def test_mixture_and_singular_support():
    rng=np.random.default_rng(772)
    a=rng.normal(size=(6,5,2))+rng.normal(size=(6,1,2))
    b=rng.normal(size=(6,5,5,2))
    rule,alpha=m.fit(a,b)
    assert np.all((alpha>=0)&(alpha<=1))
    z=rng.normal(size=(7,2,6))
    scores=m.log_ratios(z,rule)
    x=np.zeros(len(z))
    out=m.adjust(x,z,np.zeros((2,3)),rule)
    ratio=np.exp(scores).mean(2)
    np.testing.assert_allclose(out[:,2:],(ratio-1)/(ratio+1),atol=1.e-12)
    assert np.array_equal(m.fit(a*0,b*0)[0],np.zeros((2,6,3)))
    with pytest.raises(ValueError):
        m.log_ratios(z[:,:,:4],rule)


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(773)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r76',splits=['s6','s8'])
    dst=tmp_path/'r76/osr'
    dst.mkdir(parents=True)
    ids=np.arange(len(q))
    for start,n in [(0,6),(6,8)]:
        def enroll(module,prior):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n],prior,params if not start else None,space=m.SPACE)
        model=enroll(m,model)
        previous=enroll(ref,previous)
        baseline,h,w,z=previous.gate.full(q)
        np.savez(dst/f'pred-{n}.npz',names=previous.names,ids=ids,space=ref.SPACE,arms=ref.ARMS,
                 split=f's{n}',evidence=h,witness=w,predictive=z)
        file=tmp_path/f'{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s=model.scores(q,space=m.SPACE)[0]
        np.testing.assert_allclose(s[:,5],baseline[:,7],atol=1.e-10)
        np.testing.assert_allclose(s,m.cached_replay(tmp_path/'r77',cfg,model,ids)[0],atol=1.e-10)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            m.cached_replay(tmp_path/'r77',cfg,model,ids[::-1])
    assert methods(dict(verifier='device_predictive',predictive_model='template_density'))==(m.ARMS,m.PRIMARY)
