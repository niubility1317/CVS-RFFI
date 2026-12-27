import numpy as np
import pytest
from experiments.osr import support_alignment as m,six_response as ref,band_span
from experiments.osr.score import methods


def test_off_diagonal_projection_eliminates_affine_row_bias():
    rng=np.random.default_rng(881)
    x=rng.normal(size=(6,20,8))
    K=x@x.transpose(0,2,1)
    bias=rng.normal(size=(6,20,1))
    shifted=K+bias+bias.transpose(0,2,1)+np.eye(20)*1000.
    np.testing.assert_allclose(m.pair_vectors(K),m.pair_vectors(shifted),atol=1.e-12)
    i,j=np.triu_indices(20,1)
    q=np.zeros_like(K)
    q[:,i,j]=m.pair_vectors(K).T
    np.testing.assert_allclose((q+q.transpose(0,2,1)).sum(2),0.,atol=1e-12)


def test_fold_weights_exclude_entire_tx_and_all_probes():
    rng=np.random.default_rng(882)
    base=np.repeat(rng.normal(size=(6,6,9)),5,axis=1)
    x=base+.2*rng.normal(size=base.shape)
    altered=x.copy()
    altered[:,:5]+=100.
    altered[:,::5]+=rng.normal(size=altered[:,::5].shape)*50.
    w=[]
    for a in (x,altered):
        i,wt,_=next(m.episodes(a@a.transpose(0,2,1)))
        assert i==0
        w.append(wt)
    np.testing.assert_allclose(w[0],w[1],atol=1.e-12)


def test_dual_redundancy_and_six_linked_control():
    rng=np.random.default_rng(883)
    x=rng.normal(size=(6,20,10))
    x[0]=np.repeat(rng.normal(size=(4,10)),5,axis=0)
    x[1]=x[0]
    w=m.weights(x@x.transpose(0,2,1),5)
    np.testing.assert_allclose(w[:,0],w[:,1],atol=1.e-12)
    np.testing.assert_allclose(w.sum(1),1.)
    z=rng.normal(size=(8,6,3))
    np.testing.assert_allclose(m.peaks(z,w)[:,0],ref.peaks(z)[:,2])
    with pytest.raises(ValueError):
        m.peaks(z,-w)


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(884)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    x+=rng.normal(size=(9,1,m.DEPTH,320)).astype('f')*.05
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r87',splits=['s6','s8'])
    dst=tmp_path/'r87/osr'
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
        np.testing.assert_allclose(s,m.cached_replay(tmp_path/'r88',cfg,model,ids)[0],atol=1.e-10)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            m.cached_replay(tmp_path/'r88',cfg,model,ids[::-1])
    assert methods(dict(verifier='device_predictive',predictive_model='support_alignment'))==(m.ARMS,m.PRIMARY)
