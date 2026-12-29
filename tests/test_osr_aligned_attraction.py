import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_attraction as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_131.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_effects_known_solution_and_absent_diagonal():
    rng=np.random.default_rng(9)
    n=9
    x=rng.normal(size=(n,n))
    np.fill_diagonal(x,np.nan)
    a,b,e=m.decompose(x)
    valid=~np.eye(n,dtype=bool)
    assert np.allclose(e.sum(0),0.) and np.allclose(e.sum(1),0.)
    assert abs(a.sum())<1.e-10 and abs(b.sum())<1.e-10
    np.testing.assert_allclose((x[valid].mean()+a[:,None]+b+e)[valid],x[valid])
    z=np.tile((a[:,None]+b)[None],(5,1,1))
    rule,_=m.estimate(z)
    np.testing.assert_allclose(rule.bias,b,atol=1.e-12)
    np.testing.assert_allclose(rule.residual,0.,atol=1.e-12)
    z[1,2,4]=np.nan
    with pytest.raises(ValueError):
        m.estimate(z)


def test_transposition_ties_and_rival_selection():
    e=np.array([[0.,2.,-2.],[-2.,0.,2.],[2.,-2.,0.]])
    rule=m.Effects(np.zeros(3),e,.1)
    p=np.array([[9.,20.,-10.],[0.,0.,0.]])
    s=m.correct(p,rule)
    np.testing.assert_allclose(s[1],0.)
    # Rival 1 triggers name 0 with -2, not the transposed value +2.
    assert s[0,0,m.LOCAL.index("incoming")]==pytest.approx(11.)
    assert s[0,0,m.LOCAL.index("reverse")]==pytest.approx(7.)
    np.testing.assert_allclose(s[0,0]-9.,m.correct(np.array([[100.,20.,-10.]]),rule)[0,0]-100.)
    np.testing.assert_allclose(m.correct(p+2.,rule),s+2.,atol=1.e-10)


def test_labels_and_query_independence():
    rng=np.random.default_rng(673)
    d=rng.normal(size=(5,6,6))
    p=rng.normal(size=(7,6))
    rule,_=m.estimate(d)
    order=[1,3,0,2,5,4]
    alt,_=m.estimate(d[:,order][:,:,order])
    x=m.update(None,p,rule)
    np.testing.assert_allclose(x[:,order],m.update(None,p[:,order],alt),atol=1.e-10)
    np.testing.assert_allclose(x[:1],m.update(None,p[:1],rule),atol=1.e-10)
    bigger,_=m.estimate(rng.normal(size=(5,11,11)))
    y=m.update(x,rng.normal(size=(7,11)),bigger)
    assert np.all(y[:,:6,len(m.LOCAL):]<=x[:,:,len(m.LOCAL):])


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(131)
    support=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        support[:,:,j,width:]=0.
    q=rng.normal(size=(3,p.DEPTH,320)).astype('f')*.02
    verifier=m.Bank()
    previous=0
    bank=table=None
    for n in (6,11):
        bank=p.Membership.register(list("abcdefghijk"[previous:n]),list(range(5*previous,5*n)),
            support[previous:n],previous=bank,params=dict(table=rng.normal(size=(4,139))*.01)
            if not previous else None,space=p.SPACE)
        previous=n
        verifier.register(bank)
        f=tmp_path/f"bank-{n}.npz"
        bank.save(f)
        verifier.save(tmp_path/f"rule-{n}.npz")
        verifier=m.Bank.load(tmp_path/f"rule-{n}.npz",f)
        rule=verifier.stages[-1][1]
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        table=m.update(table,claims,rule)
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],"a",space="old")
