from itertools import combinations,permutations

import numpy as np
import pytest

from experiments.osr import named_repeat as m,named_link as ref,band_span
from experiments.osr.score import methods


@pytest.mark.parametrize('n,k',[(3,2),(2,3),(2,4)])
def test_conditional_moments_against_all_balanced_assignments(n,k):
    rng=np.random.default_rng(113+n+k)
    size=n*k
    a,b=[m.center_unit(rng.normal(size=(4,size))) for _ in range(2)]
    value,mean,var=m.moments(a,b,k)
    i,j=np.triu_indices(size,1)
    product=a[:,i]*b[:,j]+b[:,i]*a[:,j]
    if n==2:
        labels=np.zeros((len(list(combinations(range(size),k))),size),int)
        for row,chosen in zip(labels,combinations(range(size),k)):
            row[list(chosen)]=1
    else:
        labels=np.array(list(permutations(range(size))))//k
    scores=product@(labels[:,i]==labels[:,j]).T
    np.testing.assert_allclose(scores[:,0],value,atol=1.e-12)
    np.testing.assert_allclose(scores.mean(1),mean,atol=1.e-12)
    np.testing.assert_allclose(scores.var(1),var,atol=1.e-12)


def test_no_signal_and_same_device_packet_reordering():
    rng=np.random.default_rng(1104)
    bank=rng.normal(size=(8,16,16))
    query=rng.normal(size=(8,3,16))
    ix=np.arange(16).reshape(4,4)[:,::-1].ravel()
    first=m.Repeat(bank,4).fields(query)
    np.testing.assert_allclose(first,m.Repeat(bank[:,ix][:,:,ix],4).fields(query[:,:,ix]),atol=1.e-10)
    np.testing.assert_allclose(first[:1],m.Repeat(bank,4).fields(query[:,:1]),atol=1.e-10)
    np.testing.assert_array_equal(m.Repeat(np.zeros_like(bank),4).fields(np.ones_like(query)),0.)
    with pytest.raises(ValueError):
        m.Repeat(bank,5)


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
    target=tmp_path/'r113'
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_repeat'))==(m.ARMS,m.PRIMARY)
