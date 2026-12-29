import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_readout as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_140.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_dual_distances_agree_with_primal():
    rng=np.random.default_rng(80)
    n,k,d=6,4,9
    a=m.base.unit(rng.normal(size=(n,k,d)))
    q=m.base.unit(rng.normal(size=(7,d)))
    x=a.reshape(-1,d)
    model=m.Readout(np.repeat((x@x.T)[None],6,axis=0),k)
    p,z=model.apply(np.repeat((q@x.T)[None],6,axis=0),np.ones((6,len(q))))
    center=a.mean(1)
    e=(a-center[:,None]).reshape(-1,d)
    ridge=np.trace(e.T@e)/(n*(k-1))
    op=np.linalg.inv(np.eye(d)+e.T@e/ridge)
    delta=q[:,None]-center
    dist=np.sum((delta@op)*delta,axis=2)
    noise=np.sum((e@op)*e)/(n*(k-1))*(1+1./k)
    np.testing.assert_allclose(z[:,:,0],np.log(noise+1.e-10)-np.log(dist+1.e-10))
    np.testing.assert_allclose(p.sum(1),1.)
    for j in range(n):
        np.testing.assert_allclose(z[:,j,1],np.delete(z[:,:,0],j,axis=1).max(1))


def test_original_and_restored_have_disjoint_readouts():
    rng=np.random.default_rng(7)
    x=rng.normal(size=(30,42,320))
    p,z=m.episodes(x,6,0)
    x[:,21:]*=-rng.uniform(size=x[:,21:].shape)
    q,s=m.episodes(x,6,0)
    np.testing.assert_allclose(p,q)
    np.testing.assert_allclose(z,s)
    x[:5]+=5
    _,t=m.episodes(x,6,0)
    np.testing.assert_allclose(z[:5,:-1],t[:5,:-1])
    assert not np.allclose(z[:5,-1],t[:5,-1])


def test_linear_direction_and_raw_only_ablation():
    rng=np.random.default_rng(30)
    p=np.ones((30,6,5))/5
    w=m.prev.weights(p)
    q=rng.normal(size=(30,6,5,6))
    ix=np.arange(5)
    q[:,ix,ix,0]+=2.
    v=m.linear(q,w,6)
    assert v[0]>0
    raw=m.linear(q,w,6,subset=slice(3,6))
    np.testing.assert_array_equal(raw[:3],0.)
    q[:,:,:,:3]*=10.
    np.testing.assert_allclose(raw,m.linear(q,w,6,subset=slice(3,6)))


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(140)
    support=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        support[:,:,j,width:]=0.
    q=rng.normal(size=(3,p.DEPTH,320)).astype('f')*.02
    fields=m.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    verifier=m.Bank()
    previous=0
    bank=table=None
    for n in (6,11):
        bank=p.Membership.register(list("abcdefghijk"[previous:n]),list(range(5*previous,5*n)),
            support[previous:n],previous=bank,params=dict(table=rng.normal(size=(4,139))*.01)
            if not previous else None,space=p.SPACE)
        ids=list(range(5*previous,5*n))
        with pytest.raises(ValueError):
            verifier.register(bank,fields[5*previous:5*n],ids[::-1])
        verifier.register(bank,fields[5*previous:5*n],ids)
        previous=n
        f=tmp_path/f"bank-{n}.npz"
        bank.save(f)
        verifier.save(tmp_path/f"rule-{n}.npz")
        with pytest.raises(ValueError):
            m.prev.Bank.load(tmp_path/f"rule-{n}.npz",f)
        verifier=m.Bank.load(tmp_path/f"rule-{n}.npz",f)
        scores=verifier.stages[-1][1].margins(q,fields[-3:])
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        table=m.update(table,claims,scores)
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
