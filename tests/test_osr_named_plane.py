import numpy as np
import pytest

from experiments.osr import named_plane as m,named_link as ref,band_span
from experiments.osr.score import methods


def solve(x,q,k=4):
    gram=lambda a,b:np.repeat((a@b.T)[None],6,axis=0)
    model=m.Constraints(gram(x,x),k)
    return model.scores(gram(q,x),np.repeat((q*q).sum(1)[None],6,axis=0))


def test_directional_margin_and_open_space_decay():
    x=np.repeat([[0.,0.],[2.,0.]],4,axis=0)
    q=np.array([[0.,2.],[1.,2.],[2.,2.],[-1.e6,0.]])
    s=solve(x,q)
    np.testing.assert_allclose(s[0,:,0],[4./np.hypot(4.,12.),4./np.hypot(4.,8.)])
    np.testing.assert_allclose(s[1],0.,atol=1.e-12)
    assert (s[2,:,0]<0).all() and (s[2,:,1]>0).all()
    assert np.max(abs(s[3]))<5.e-6


def test_rival_update_nonexpansion_and_ratio_ordering():
    rng=np.random.default_rng(120)
    x=rng.normal(size=(20,7))
    q=rng.normal(size=(13,7))
    a=solve(x[:15],q,5)
    b=solve(x,q,5)
    assert np.all(b[:,:,:3]<=a+1.e-12)
    dist=np.linalg.norm(x[None]-q[:,None],axis=2).reshape(len(q),4,5).min(2)
    winner=dist.argmin(1)
    np.testing.assert_array_equal(b.argmax(2),np.repeat(winner[:,None],2,axis=1))
    first,second=np.sort(dist,axis=1)[:,:2].T
    ratio=first/second
    t=(1.-ratio**2)/(1.+ratio**2)
    np.testing.assert_allclose(b[:,0].max(1),t/np.sqrt(1.+t*t))
    order=[2,3,1,0]
    np.testing.assert_allclose(solve(x.reshape(4,5,-1)[order,::-1].reshape(20,7),q,5),b[:,:,order])
    np.testing.assert_allclose(solve(np.zeros((10,7)),np.zeros((1,7)),5),0.)
    with pytest.raises(ValueError):
        solve(x[:14],q,5)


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
    target=tmp_path/'r120'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_plane'))==(m.ARMS,m.PRIMARY)
