import numpy as np
import pytest
from experiments.osr import named_shuffle as m,named_library as ref,band_span
from experiments.osr.score import methods


@pytest.mark.parametrize('n,k',[(5,4),(6,5),(25,4),(26,5)])
def test_balanced_mixed_library_each_packet_once(n,k):
    draws=list(m.assignments(n,k))
    assert len(set(tuple(x) for x in draws))==m.DRAWS
    for ix in draws:
        np.testing.assert_array_equal(np.sort(ix),np.arange(n*k))
        assert all(len(np.unique(row))==k for row in ix.reshape(n,k)//k)
    np.testing.assert_array_equal(draws,list(m.assignments(n,k)))


def test_group_fit_is_independent_of_other_probes_and_reorders_both_gram_axes():
    rng=np.random.default_rng(112)
    a=rng.normal(size=(7,33,24))
    a/=np.linalg.norm(a,axis=2,keepdims=True)
    gram=a@a.transpose(0,2,1)
    model=m.Shuffled(gram[:,:30,:30],5)
    result=model.fields(gram[:,30:,:30])
    values=[]
    for ix in m.assignments(6,5):
        v=a[:,ix]
        l=ref.Library(v@v.transpose(0,2,1),5)
        values.append(l.fields(a[:,30:]@v.transpose(0,2,1))[:,1,0])
    np.testing.assert_allclose(result[:,4,0],np.mean(values,axis=0),atol=1.e-10)
    np.testing.assert_allclose(result[:1],model.fields(gram[:,30:31,:30]),atol=1.e-10)
    with pytest.raises(ValueError):
        list(m.assignments(3,4))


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
    target=tmp_path/'r112'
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
        np.testing.assert_allclose(z[:,:10],original,atol=1.e-10)
        np.testing.assert_allclose(s,baseline,atol=1e-10)
        table=model.table(s,z)
        direct=previous.table(baseline,original)
        np.testing.assert_allclose(table[:,:,:2],direct[:,:,[0,2]],atol=1.e-10)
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
    assert methods(dict(verifier='device_predictive',predictive_model='named_shuffle'))==(m.ARMS,m.PRIMARY)
