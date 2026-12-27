import numpy as np
import pytest

from experiments.osr import candidate_strength as m,partial_identity as ref,band_span
from experiments.osr.score import methods


def test_claim_binding_cannot_borrow_a_different_templates_peak():
    h=np.array([[2.,2.,0.],[1.,3.,2.]])
    z=np.array([[[.1,.3,.9]]*2,[[.4,-.2,.8]]*2])
    rule=np.array([[0.,0.,0.],[1.,1.,2.]])
    out=m.adjust(np.zeros(2),h,z,rule)
    scores=np.tanh(z[:,0])
    np.testing.assert_allclose(out[:,1],scores.max(1))
    np.testing.assert_allclose(out[:,2],[scores[0,:2].mean(),scores[1,1]])
    np.testing.assert_allclose(out[:,3],np.average(scores,axis=1,weights=np.exp(h)))
    assert (out[:,2:]<out[:,1:2]).all()
    with pytest.raises(ValueError):
        m.components(h[:,:2],z,rule)


def test_permuting_templates_and_shifting_evidence_preserves_decisions():
    rng=np.random.default_rng(841)
    h=rng.normal(size=(30,11))
    z=rng.uniform(-1,1,size=(30,2,11))
    rule=rng.normal(size=(2,3))
    p=rng.permutation(11)
    np.testing.assert_allclose(m.components(h,z,rule),m.components(h[:,p]+500,z[:,:,p],rule),atol=1.e-12)


def test_replay_reproduces_online_template_and_linked_comparison(tmp_path):
    rng=np.random.default_rng(843)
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
        np.testing.assert_allclose(s,m.cached_replay(tmp_path/'r84',cfg,model,ids)[0],atol=1.e-10)
        assert model.verify_one(q[0],space=m.SPACE)['margin']==pytest.approx(s[0,7])
        with pytest.raises(ValueError):
            m.cached_replay(tmp_path/'r84',cfg,model,ids[::-1])
    assert methods(dict(verifier='device_predictive',predictive_model='candidate_strength'))==(m.ARMS,m.PRIMARY)
