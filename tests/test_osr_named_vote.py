import numpy as np
import pytest

from experiments.osr import named_vote as m,named_link as ref,band_span
from experiments.osr.score import methods


def solve(x,q,k=5):
    gram=lambda a,b:np.repeat((a@b.T)[None],6,axis=0)
    model=m.Votes(gram(x,x),k)
    return model,gram(q,x),gram(q,q).diagonal(axis1=1,axis2=2)


def test_rank_win_count_and_cycle_without_forced_winner():
    # Non-transitive dice. The query is at zero, so a smaller face wins.
    x=np.array([[1.,1.,4.,4.,4.],[3.,3.,3.,3.,3.],[2.,2.,2.,5.,5.]])
    model,k,d=solve(x.reshape(-1,1),np.zeros((1,1)))
    pairs=model.pairwise(k,d)[0]
    expected=np.sign(x[None,None,:,:]-x[:,:,None,None]).mean((1,3))
    np.testing.assert_allclose(pairs[1],expected)
    np.testing.assert_allclose(pairs,-pairs.transpose(0,2,1),atol=1.e-12)
    assert (model.scores(k,d)[0,1]<0).all()
    model,k,d=solve(np.zeros((10,1)),np.zeros((1,1)))
    np.testing.assert_allclose(model.scores(k,d),0.)


def test_vote_sensitivity_and_old_name_constraints():
    rng=np.random.default_rng(122)
    x=rng.normal(size=(20,7))
    q=rng.normal(size=(12,7))
    def scores(x):
        model,k,d=solve(x,q)
        return model.scores(k,d)
    a,b=scores(x[:15]),scores(x)
    assert (b[:,:,:3]<=a+1.e-12).all()
    order=[1,3,2,0]
    np.testing.assert_allclose(scores(x.reshape(4,5,-1)[order,::-1].reshape(20,7)),b[:,:,order])
    x[0]+=500.
    assert np.max(np.abs(scores(x)-b))<=2./5+1.e-10
    with pytest.raises(ValueError):
        solve(x[:-1],q)


def test_calibration_does_not_reward_arbitrary_units():
    rng=np.random.default_rng(166)
    x,y=rng.normal(size=(80,14)),rng.normal(size=(20,14))
    a=m.fit_votes(x,y,6)
    factor=np.r_[np.ones(12),7.,7.]
    b=m.fit_votes(x*factor,y*factor,6)
    np.testing.assert_allclose(x@a[:-2]+a[-2],(x*factor)@b[:-2]+b[-2],atol=1.e-10)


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
    target=tmp_path/'r122'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_vote'))==(m.ARMS,m.PRIMARY)
