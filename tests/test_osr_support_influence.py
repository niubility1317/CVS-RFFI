import json
import numpy as np
import pytest
from scipy.special import softmax

from experiments.osr import support_influence as p, branch_correlation as b
from experiments.osr.score import methods


def test_deletion_agrees_with_removing_just_one_record():
    rng=np.random.default_rng(681)
    x=rng.normal(size=(7,5,55,320))*.02
    q=rng.normal(size=(3,55,320))*.02
    table=rng.normal(size=(4,139))*.05
    model=b.w.Comparison(x,table)
    original=model(q)[1]
    delete=p.Deletions(model)
    influence=delete(q)
    # Re-evaluate the candidate with four physical records and all other
    # anchors with five. Do not pass a synthetic shot count to the matcher.
    for j,k in [(0,2),(4,1),(6,4)]:
        left=np.delete(x[j],k,axis=0)
        anchors=x[[t for t in range(6) if t!=j]]
        direct=p.relative.responses(q,left[None],table[0])[0][:,0]
        probe=p.relative.responses(q,anchors,table[0])[1]
        target=p.relative.responses(left,anchors,table[0])[1].mean(0)
        panel=p.relative.distances(probe,target)
        native=p.axis.similarity(q[:,p.axis.NATIVE],left[None,:,p.axis.NATIVE].mean(1),
                                 anchors[:,:,p.axis.NATIVE])[:,0,:12]
        feats=np.column_stack((direct,panel,native))
        actual=feats@table[2,:feats.shape[1]]+table[2,-1]
        np.testing.assert_allclose(influence[:,j,k],original[:,j]-actual,atol=1e-10)
    ix=rng.permutation(5)
    perm=p.Deletions(b.w.Comparison(x[:,ix],table))(q)
    np.testing.assert_allclose(influence[:,:,ix],perm,atol=1e-10)


def test_relative_adjustment_cancels_common_spread():
    rng=np.random.default_rng(682)
    h=rng.normal(size=(15,9))
    effects=rng.normal(size=(15,9,5))
    y=p.adjustments(h,effects)
    np.testing.assert_array_less(y[:,0],np.ones(len(h))*1.e-10)
    se=2*effects.std(2)
    expected=np.log((softmax(h,axis=1)*softmax(-se,axis=1)).sum(1)*h.shape[1])
    np.testing.assert_allclose(y[:,2],expected,atol=1e-11)
    np.testing.assert_allclose(p.adjustments(h,np.repeat(effects[:,:1],9,axis=1))[:,1:],0.,atol=1.e-11)
    with pytest.raises(ValueError):
        p.adjustments(h,effects[:,:,:4])


def test_cached_and_online_histories(tmp_path):
    rng=np.random.default_rng(64)
    x=rng.normal(size=(9,5,p.DEPTH,320)).astype('f')*.02
    for j,width in b.w.VIEWS:
        x[:,:,j,width:]=0.
    names=tuple('abcdefghi')
    ids=tuple(map(str,range(45)))
    params=dict(table=rng.normal(size=(4,139))*.01)
    model=reference=None
    cfg=dict(branch_ref='r59',splits=['s6','s8'],mirror_ref='r45',seed=1,parent='test')
    folder=tmp_path/'r59/osr'
    folder.mkdir(parents=True)
    qids=np.arange(5)
    q=x[8]
    parent=tmp_path/'r45'
    (parent/'prediction-input').mkdir(parents=True)
    (parent/'osr').mkdir()
    space='pamf-f0-2701-r69-stf-mirror-v1'
    meta=dict(parent='test',model_seed=1,module=space,truth_read=False,query_fit=False)
    file=parent/'osr/complete.json'
    file.write_text(json.dumps(meta),encoding='utf8')
    np.savez(parent/'prediction-input/query.npz',ids=qids,x=q[:,:57],space=space,role='query')
    for start,n in ((0,6),(6,8)):
        def enroll(module,previous):
            return module.Membership.register(names[start:n],ids[5*start:5*n],
                    x[start:n],previous=previous,params=params if not start else None,space=p.SPACE)
        model=enroll(p,model)
        reference=enroll(b,reference)
        base,h,v=reference.gate.trace(q)
        np.savez(folder/f'pred-{n}.npz',ids=qids,space=b.SPACE,names=names[:n],arms=b.ARMS,
                 split=f's{n}',evidence=h,witness=v)
        path=tmp_path/f'{n}.npz'
        model.save(path)
        model=p.Membership.load(path)
        s=model.scores(q,space=p.SPACE)[0]
        np.testing.assert_allclose(s[:,:4],base[:,[0,1,2,6]],atol=1e-9)
        cached=p.cached_replay(tmp_path/'r68',cfg,model,qids)[0]
        np.testing.assert_allclose(s,cached,atol=1e-9)
        assert model.gate.params[f'mix_{n}'].shape==(2,5)
        np.testing.assert_allclose(s[:1],model.scores(q[:1],space=b.SPACE)[0],atol=1e-8)
        with pytest.raises(ValueError):
            p.cached_replay(tmp_path/'r68',cfg,model,qids[::-1])
        if start:
            np.testing.assert_array_equal(first,model.gate.params['mix_6'])
        first=model.gate.params['mix_6'].copy()
    assert methods({'verifier':'support_influence'})==(p.ARMS,p.PRIMARY)
    assert model.verify_one(q[1],space=p.SPACE)['margin']==pytest.approx(s[1,7])
    file.write_text(json.dumps(dict(meta,query_fit=True)),encoding='utf8')
    with pytest.raises(ValueError,match='blind prefix'):
        p.cached_replay(tmp_path/'r68',cfg,model,qids)
