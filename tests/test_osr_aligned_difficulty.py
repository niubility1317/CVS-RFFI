import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_difficulty as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_143.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_packet_quality_is_scale_invariant_and_row_local():
    rng=np.random.default_rng(1)
    z=rng.normal(size=(4,*m.SHAPE))+1j*rng.normal(size=(4,*m.SHAPE))
    x=m.quality(z)
    factors=rng.uniform(.5,2.,size=(4,2,1,1))*np.exp(1j*rng.uniform(size=(4,2,1,1)))
    np.testing.assert_allclose(m.quality(z*factors),x,atol=1.e-9)
    np.testing.assert_allclose(m.quality(z[:1]),x[:1])
    z[:,1,:,2]+=10
    np.testing.assert_allclose(m.quality(z)[:,:5],x[:,:5])
    assert np.all(m.quality(z)[:,5]<x[:,5])


def test_remove_device_offsets_without_using_other_queries():
    rng=np.random.default_rng(2)
    q=rng.normal(size=(11,5,6))
    y=q[:,:,2]+.3*rng.normal(size=(11,5))
    a=m.slope(q,y)
    b=m.slope(q+rng.normal(size=(11,1,6)),y+2*rng.normal(size=(11,1)))
    np.testing.assert_allclose(a,b)
    assert a[2]>.4
    np.testing.assert_array_equal(m.slope(q,y,slice(0,3))[3:],0.)


def test_counterfactual_adjustment_preserves_paired_shift():
    rng=np.random.default_rng(3)
    n=6
    t=rng.normal(size=(n,5,n,n-1))
    b=(t.sum(-1,keepdims=True)-t)/(n-2)
    a=rng.dirichlet(np.ones(n-1),size=(n,5,n))
    shift=rng.normal(size=(n,5,7))
    k,j=m.alt.matching(n)
    known,unknown=b[j].ravel(),b[k].ravel()
    index=shift[k[0]].reshape(-1,7)
    u,v,w=m.alt.paired_trials(b[...,None],a)
    np.testing.assert_allclose(u[:,0],unknown)
    np.testing.assert_allclose(v[:,0],known)
    new=m.auxiliary(known,index)-m.auxiliary(unknown,index)
    np.testing.assert_allclose(new[:,:3],0.)
    np.testing.assert_allclose(new[:,3:],np.repeat((known-unknown)[:,None],5,axis=1),atol=1.e-10)
    np.testing.assert_allclose(b[:,:,-1].mean(-1),t[:,:,-1].mean(-1))


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(143)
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
