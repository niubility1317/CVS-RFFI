import numpy as np
import pytest

from experiments.osr import named_age as m,six_response as ref,band_span
from experiments.osr.score import methods


def test_shrunk_prior_counts_each_positive_probe_once_and_handles_empty_age():
    rng=np.random.default_rng(980)
    a=rng.normal(size=(80,19))
    b=rng.normal(size=(20,19))
    a[:,18]=np.arange(len(a))%2
    b[:,18]=0.
    cells=m.by_age(a,b,.1)
    np.testing.assert_allclose(cells[:,7],np.log([10.5/20.5,10.5/.5]))
    np.testing.assert_array_equal(cells[1,:7],np.zeros(7))
    np.testing.assert_allclose(m.by_age(np.tile(a,(5,1)),b,.1)[:,:8],cells[:,:8])


def test_old_and_arriving_claims_get_correct_density_and_prior():
    rng=np.random.default_rng(981)
    z=rng.normal(size=(8,12,7))
    base=np.zeros(8)
    joint=np.zeros(14)
    age=np.zeros((2,10))
    age[0,6:8]=[1.,-1.]
    age[1,6:8]=[-1.,2.]
    s=m.all_claims(base,z,(joint,age,4))
    np.testing.assert_allclose(s[:,:4,2],0.)
    np.testing.assert_allclose(s[:,4:,2],np.tanh(.5))
    assert (s[:,:4,1]>0).all() and (s[:,4:,1]<0).all()
    with pytest.raises(ValueError):
        m.all_claims(base,z,(joint,age,7))


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(933)
    x=rng.normal(size=(9,5,m.DEPTH,320)).astype('f')*.02
    for j,width in band_span.branch.w.VIEWS:
        x[:,:,j,width:]=0.
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=previous=None
    q=x[8]
    cfg=dict(branch_ref='r87',splits=['s6','s8'])
    dst=tmp_path/'r87/osr'
    dst.mkdir(parents=True)
    ids=np.arange(len(q))
    target=tmp_path/'r98'
    out=target/'osr'
    out.mkdir(parents=True)
    head=tmp_path/'head/practical'
    head.mkdir(parents=True)
    cfg.update(classifier='R88',paths=['practical'],input_path='S0Q0',classifier_ref='head',stages=[6,8])
    (out/'complete.json').write_text('{"path":"osr"}',encoding='utf8')
    for start,n in [(0,6),(6,8)]:
        def enroll(module,prior):
            return module.Membership.register(list(map(str,range(start,n))),
                list(map(str,range(5*start,5*n))),x[start:n],prior,params if not start else None,space=m.SPACE)
        model=enroll(m,model)
        previous=enroll(ref,previous)
        baseline,h,w,z=previous.gate.full(q)
        np.savez(dst/f'pred-{n}.npz',names=previous.names,ids=ids,space=ref.SPACE,arms=ref.ARMS,
                 split=f's{n}',evidence=h,witness=w,predictive=z)
        file=out/f'state-{n}.npz'
        model.save(file)
        model=m.Membership.load(file)
        s,h,w,z=m.cached_replay(target,cfg,model,ids)
        np.testing.assert_allclose(s[:,:5],baseline[:,:5],atol=1e-10)
        np.testing.assert_allclose(s[:,7],baseline[:,5],atol=1e-10)
        table=model.table(s,z)
        params=model.gate.params
        direct=m.views.all_claims(s[:,4],z[:,:6],m.views.rules(params,n))
        np.testing.assert_allclose(table[:,:,0],direct[:,:,2],atol=1.e-10)
        if not start:
            np.testing.assert_array_equal(table[:,:,0],table[:,:,2])
        else:
            cells=params[f'age_{n}']
            np.testing.assert_array_equal(cells[:,8:].sum(0),[5*n*(n-1),5*n])
            assert np.any(np.abs(table[:,:,0]-table[:,:,2])>.0001)
            np.testing.assert_allclose(z[:,6:,:start],z[:,:6,:start]-initial,atol=1.e-10)
        initial=z[:,:6]
        np.testing.assert_allclose(model.verify_all(q[0],space=m.SPACE),table[0],atol=1e-10)
        decision=model.verify_one(q[0],space=m.SPACE)
        assert decision['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            model.verify_claim(q[0],'absent',space=m.SPACE)
        with pytest.raises(ValueError):
            m.cached_replay(target,cfg,model,ids[::-1])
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_age'))==(m.ARMS,m.PRIMARY)
