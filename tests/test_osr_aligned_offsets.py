import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_offsets as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_151.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("field_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_two_way_removes_heterogeneous_probe_levels_without_diagonal():
    rng=np.random.default_rng(151)
    n=11
    beta=rng.normal(size=(n,len(m.INPUTS)))
    beta-=beta.mean(0)
    x=rng.normal(size=(n,5,1,len(m.INPUTS)))+beta[None,None,:,:]
    x[np.arange(n),:,np.arange(n)]=np.nan
    coeff,_=m.effects(x)
    np.testing.assert_allclose(coeff[...,0],beta,atol=1.e-12)
    np.testing.assert_allclose(coeff[...,1],beta,atol=1.e-12)
    x+=rng.normal(size=(n,1,1,len(m.INPUTS)))*100
    c,_=m.effects(x)
    np.testing.assert_allclose(c[...,0],beta,atol=1.e-12)
    y=m.correct(rng.normal(size=(9,n,len(m.INPUTS))),coeff)
    for group in np.split(y,len(m.TYPES)+1,axis=2)[1:]:
        np.testing.assert_array_equal(group.argsort(axis=0),y[:,:,:len(m.INPUTS)].argsort(axis=0))


def test_pure_probe_changes_do_not_create_claim_offsets():
    rng=np.random.default_rng(123)
    a=rng.normal(size=(6,5,1,len(m.INPUTS)))
    x=np.broadcast_to(a,(6,5,6,len(m.INPUTS)))
    c,_=m.effects(x)
    np.testing.assert_allclose(c[:,:,0],0.,atol=1.e-12)
    x=x.copy()
    x[3,1,4,1]=np.nan
    with pytest.raises(ValueError):
        m.effects(x)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(151)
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
        table=m.combine(table,claims,scores,verifier.stages[-1][1].offsets)
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
