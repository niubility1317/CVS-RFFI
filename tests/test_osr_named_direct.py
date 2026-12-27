import numpy as np
import pytest

from experiments.osr import named_direct as m,six_response as ref,band_span
from experiments.osr.score import methods


def test_remove_only_offset_and_preserve_the_dynamic_component():
    rng=np.random.default_rng(1000)
    z=rng.normal(size=(6,12,7))
    joint=rng.normal(size=14)
    add=rng.normal(size=(2,19))
    add[0,:12]=0.
    rule=joint,add
    base=rng.normal(size=len(z))
    table=m.all_claims(base,z,rule)
    other=m.all_claims(base+200.,z,rule)
    np.testing.assert_array_equal(table[:,:,1:],other[:,:,1:])
    np.testing.assert_allclose(table[:,:,0],base[:,None]+np.tanh(table[:,:,1]))
    archived=m.change.all_claims(base,z,rule)
    np.testing.assert_allclose(base[:,None]+np.tanh(table[:,:,2]),archived[:,:,1],atol=1.e-10)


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
    target=tmp_path/'r100'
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
            np.testing.assert_array_equal(table[:,:,1],table[:,:,2])
        else:
            assert np.any(np.abs(table[:,:,1]-table[:,:,2])>.0001)
            np.testing.assert_allclose(z[:,6:,:start],z[:,:6,:start]-initial,atol=1.e-10)
        np.testing.assert_allclose(model.gate.direct(q),table[:,:,1:],atol=1.e-10)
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
    # The production path for both direct columns must not evaluate the old margin.
    model.gate.full=lambda _:pytest.fail('Legacy path reached')
    for j,arm in enumerate(model.claim_arms[1:],1):
        result=model.verify_claim(q[0],model.names[-1],space=m.SPACE,arm=arm)
        assert result['margin']==pytest.approx(table[0,-1,j])
    with pytest.raises(ValueError):
        model.verify_claim(q[0],model.names[0],space='wrong')
    assert methods(dict(verifier='device_predictive',predictive_model='named_direct'))==(m.ARMS,m.PRIMARY)
