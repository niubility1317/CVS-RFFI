import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_aggregate as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_142.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_uniform_decomposition_and_omit_claim():
    from scipy.special import softmax
    rng=np.random.default_rng(21)
    raw=m.components(np.exp(rng.normal(size=(7,8,6))))
    out=m.aggregate(raw,.2,1.7)
    for j in range(6):
        s=np.delete(raw,j,axis=1)
        t=(s[:,:,0]-.2)*1.7
        kl=-np.log(softmax(t,axis=1)*5).mean(1)
        np.testing.assert_allclose(out[:,j,0],out[:,j,1]+kl)
        np.testing.assert_allclose(out[:,j,4],kl)
        np.testing.assert_allclose(out[:,j,1],(out[:,j,5]+out[:,j,6]-.2)*1.7)
        np.testing.assert_allclose(out[:,j,3],np.sort(t,axis=1)[:,:-1].mean(1))
        np.testing.assert_allclose(out[:,j,7],np.log(np.exp(s[:,:,1]).sum(1)/np.exp(-s[:,:,2]).sum(1)))
        x=raw.copy()
        x[:,j]+=100
        np.testing.assert_allclose(m.aggregate(x,.2,1.7)[:,j],out[:,j])


def test_same_pair_projection_cancels_probe_variation():
    rng=np.random.default_rng(63)
    a=rng.normal(size=(90,3))
    b=a+rng.normal(size=(90,3))+.2
    w=np.full(90,1./90)
    tx=rng.normal(size=(90,3))*10
    paired=m.direction(a,b,w,6,True)
    np.testing.assert_allclose(m.direction(a+tx,b+tx,w,6,True),paired)
    assert not np.allclose(m.direction(a+tx,b+tx,w,6,False),paired)


def test_rank_only_preserves_threshold_and_accepted_margin():
    rng=np.random.default_rng(142)
    prev=None
    for n in (6,11,16,26):
        x=rng.normal(size=(18,n,4+len(m.MODES)))
        x[:1,:,4:]=1.e4
        plane=rng.normal(size=(18,n))
        table=m.update(prev,plane,x)
        r=table[:,:,m.ARMS.index("locked_conditional")]
        for key in ("rank_mean","rank_uniform","rank_paired"):
            z=table[:,:,m.ARMS.index(key)]
            np.testing.assert_array_equal(r>=0,z>=0)
            np.testing.assert_array_equal(r[r>=0],z[r>=0])
        assert np.all(table[:,:,m.ARMS.index(m.PRIMARY)]>=r)
        if prev is not None:
            j=m.ARMS.index(m.PRIMARY)
            assert np.all(table[:,:prev.shape[1],j]<=prev[:,:,j])
        prev=table


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(142)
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
