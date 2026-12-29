import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_selection as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_139.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_exact_nomination_including_ties():
    from itertools import product
    x=np.array([[[1.,2.,3.],[2.,2.,3.],[1.,1.,3.],[0.,2.,3.]],
                [[3.,3.,3.],[3.,3.,3.],[3.,3.,3.],[3.,3.,3.]]])
    p=m.win_probabilities(x)
    brute=[]
    for row in x:
        trials=np.array(list(product(*row)))
        wins=trials==trials.max(1,keepdims=True)
        brute.append((wins/wins.sum(1,keepdims=True)).mean(0))
    np.testing.assert_allclose(p,brute)
    rng=np.random.default_rng(139)
    support=rng.normal(size=(3,4,7))
    q=rng.normal(size=(5,7))
    s=support.reshape(-1,7)
    a,b=m.proxy(s@s.T,q@s.T,4)
    i,j=np.triu_indices(4,1)
    pairs=(support[:,i]+support[:,j])*.5
    score=-np.linalg.norm(q[:,None,None]-pairs,axis=-1)**2
    np.testing.assert_allclose(a,m.win_probabilities(score))
    np.testing.assert_allclose(b-(q*q).sum(1)[:,None],-np.linalg.norm(q[:,None]-support.mean(1),axis=-1)**2)


def test_weighted_roles_and_budget():
    rng=np.random.default_rng(48)
    n=6
    x=rng.normal(size=(30,n,n-1,3))
    p=np.repeat(np.eye(n,n-1)[None],30,axis=0)
    p[:,-1]=1./(n-1)
    w=m.weights(p)
    h,r,u=w
    assert h.sum()+r.sum()==pytest.approx(1.)
    assert u.sum()==pytest.approx(1.)
    assert not h[:,-1].any() and not r[:,-1].any() and not u[:,:-1].any()
    assert h.sum()==pytest.approx((6+1./5)/7)
    assert r.sum()>0
    rule=m.fit(x,w,n)
    result=m.ratios(x,[rule]*3)
    np.testing.assert_allclose(result[...,2],result[...,3])
    prior=rule[0]
    expected=np.log((6*prior*2+(1-prior)*3)/(6*prior+1-prior)/4)
    assert m.mixture(np.log([2.,3.,4.]),prior,6)==pytest.approx(expected)
    score=np.round(result[...,2],1)
    threshold=m.budget(score,w)
    def valid(q):
        return (h[q].sum()<=.02+1.e-10 and (h+r)[q].sum()<=.1+1.e-10)
    assert valid(score<threshold) and not valid(score<=threshold)


def test_previous_controls_match_and_whole_identity_removal():
    rng=np.random.default_rng(53)
    x=rng.normal(size=(30,8))
    f=rng.normal(size=(6,5,*m.SHAPE))+1j*rng.normal(size=(6,5,*m.SHAPE))
    rule,info=m.calibrate(x@x.T,f)
    old,_=m.prev.calibrate(x@x.T,f)
    np.testing.assert_allclose(rule[:m.OLD],old)
    assert info['episodes']==30
    def probes():
        raw,g,cross=m.prev.episode_table(x@x.T,m.conditional.witness(f.reshape(30,*m.SHAPE)),6,1,3)
        return m.evidence(raw),m.proxy(g,cross,4)[0]
    q,p=probes()
    x[5:10]+=2.
    f[1]+=3.
    a,b=probes()
    np.testing.assert_allclose(a[:-1],q[:-1])
    np.testing.assert_allclose(b[:-1],p[:-1])
    assert not np.allclose(q[-1],a[-1])


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(139)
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
