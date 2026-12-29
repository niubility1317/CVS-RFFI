import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_components as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_148.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("component_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_scores_and_history_at_fixed_name():
    rng=np.random.default_rng(148)
    past=history=None
    for n in (6,11,16,26):
        x=m.Packet(rng.normal(size=(3,1)),rng.normal(size=(3,n,14)),rng.normal(size=16),
                   rng.normal(size=(3,n)),rng.normal(size=(3,n)),rng.normal(),rng.random()+.1)
        c=rng.normal(size=(3,n,len(m.CONTROL)))
        c[:,:,m.CONTROL.index("tangent_link")]=x.local()
        table,shifts=m.update(history,past,x,c)
        if past is not None:
            h=past.r.shape[1]
            np.testing.assert_allclose(shifts.sum(-1),x.local()[:,:h]-past.local())
            a=m.ARMS.index("smooth_all")
            np.testing.assert_allclose(table[:,:h,a],(history[:,:,a]*h+(n-h)*x.local()[:,:h])/n)
            for k in m.POLICIES:
                j=m.ARMS.index("locked_"+k)
                assert np.all(table[:,:h,j]<=history[:,:,j])
            k=m.ARMS.index("birth_score")
            np.testing.assert_array_equal(table[:,:h,k],history[:,:,k])
        c[0,0,m.CONTROL.index("tangent_link")]+=1.
        with pytest.raises(ValueError):
            m.update(history,past,x,c)
        past,history=x,table


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(147)
    support=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        support[:,:,j,width:]=0.
    q=rng.normal(size=(3,p.DEPTH,320)).astype('f')*.02
    fields=m.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    verifier=m.Bank()
    previous=0
    bank=table=old=past=None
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
        old=m.prev.update(old,claims,scores)
        controls=old[:,:,[m.prev.ARMS.index(k) for k in m.CONTROL]]
        t,u=(controls[:,:,m.CONTROL.index(k)] for k in ("tangent","prior_shared"))
        current=m.packet(bank,verifier.stages[-1][1],s,z,t,u)
        table,_=m.update(table,past,current,controls)
        past=current
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
