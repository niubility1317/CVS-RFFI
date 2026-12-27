import numpy as np
import pytest

from experiments.osr import named_radius as m,named_link as ref,band_span
from experiments.osr.score import methods


def solve(bank,queries,k=4):
    gram=lambda x,y:np.repeat(np.outer(x,y)[None],6,axis=0)
    model=m.Neighborhood(gram(bank,bank),k)
    return model,model.scores(gram(queries,bank),np.repeat((queries**2)[None],6,axis=0))


def test_new_arrivals_shrink_only_affected_supports_without_expanding_old_local_scores():
    bank=np.repeat([0.,10.,30.],4)
    queries=np.array([0.,1.,2.,4.,5.,10.,20.,30.])
    prev,old=solve(bank,queries)
    current,new=solve(np.r_[bank,np.repeat(2.,4)],queries)
    np.testing.assert_allclose(prev.local.reshape(3,4)[:,0],[25.,25.,100.])
    np.testing.assert_allclose(current.local.reshape(4,4)[:,0],[1.,16.,100.,1.])
    assert np.all(new[:,1,:3]<=old[:,1]+1.e-12)
    assert old[4,1,0]==pytest.approx(0.) and new[1,1,0]==pytest.approx(0.)
    assert new[2,1,3]==pytest.approx(1.)
    np.testing.assert_allclose(new[:,1,2],old[:,1,2])


def test_device_and_support_permutation_and_coincident_rivals():
    x=np.arange(15,dtype=float).reshape(3,5)
    x[1,0]=x[0,1]
    q=np.array([1.,2.5,7.])
    a,u=solve(x.ravel(),q,5)
    b,v=solve(x[[2,0,1],::-1].ravel(),q,5)
    np.testing.assert_allclose(v,u[:,:,[2,0,1]])
    assert a.local[1]==0. and b.local[8]==0. and np.isfinite(u).all()
    with pytest.raises(ValueError):
        solve(x.ravel()[:-1],q,5)


def test_packet_model_preserves_autonomous_and_named_controls(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r76',splits=['s6','s8'])
    ids=np.arange(len(q))
    target=tmp_path/'r119'
    out=target/'osr'
    out.mkdir(parents=True)
    head=tmp_path/'head/practical'
    head.mkdir(parents=True)
    cfg.update(classifier='R88',paths=['practical'],input_path='S0Q0',classifier_ref='head',stages=[6,8])
    (out/'complete.json').write_text('{"path":"osr"}',encoding='utf8')
    for start,n in [(0,6),(6,8)]:
        def enroll(module,prior):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n,:,:module.DEPTH],prior,params if not start else None,space=module.SPACE)
        model=enroll(m,model)
        previous=enroll(ref,previous)
        baseline,_,_,original=previous.gate.full(q[:,:ref.DEPTH])
        file=out/f'state-{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s,h,w,z=model.gate.full(q)
        np.testing.assert_allclose(z[:,:6],original,atol=1.e-10)
        np.testing.assert_allclose(s,baseline,atol=1e-10)
        table=model.table(s,z)
        direct=previous.table(baseline,original)
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        np.testing.assert_allclose(model.verify_all(q[0],space=m.SPACE),table[0],atol=1e-10)
        decision=model.verify_one(q[0],space=m.SPACE)
        assert decision['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            model.verify_claim(q[0],'absent',space=m.SPACE)
        np.savez(out/f'choices-{n}.npz',names=model.names,ids=ids,space=m.SPACE,arms=model.arms,
                 split=f's{n}',evidence=h,witness=w,predictive=z,score=s,claims=table)
        np.savez(head/f'pred-{n}.npz',names=model.names,ids=ids,arm='neighbor',split=f's{n}',y=ids)
    m.bind_run(target,cfg)
    with np.load(out/'pred-8.npz') as g:
        m.verify_bound(out,8,g,ids)
        for name in model.names:
            assert model.attach(decision,name)['accepted']==decision['accepted']
        for i in range(len(ids)):
            v=model.verify_claim(q[i],model.names[i],space=m.SPACE)
            assert v['margin']==pytest.approx(g['score'][i,7])
        np.testing.assert_allclose(g['score'][:,5:8],table[ids,ids])
        with pytest.raises(ValueError):
            m.verify_bound(out,8,g,ids[::-1])
    assert methods(dict(verifier='device_predictive',predictive_model='named_radius'))==(m.ARMS,m.PRIMARY)
