import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_rank as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_152.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("field_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_rank_transport_by_direct_deletion_with_ties():
    x=np.array([[1.,1.,5.,-3.,2.],[3.,3.,3.,3.,3.]])
    profile=np.array([[4.,10.],[2.,8.],[4.,0.],[-1.,2.]])
    w=m.rank_weights(x)
    np.testing.assert_allclose(w.sum(1),1.)
    np.testing.assert_allclose(w.sum(2),1.)
    after=w@m.transport(profile)
    for j in range(5):
        direct=[]
        for dropped in range(5):
            if j!=dropped:
                rest=np.delete(x,dropped,axis=1)
                direct.append(m.rank_weights(rest)[:,j-int(dropped<j)]@profile)
        np.testing.assert_allclose(after[:,j],np.mean(direct,axis=0))
    np.testing.assert_allclose(after.mean(1),np.tile(profile.mean(0),(2,1)))
    with pytest.raises(ValueError):
        m.rank_weights(np.array([[1.,np.nan]]))


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(152)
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
        model=verifier.stages[-1][1]
        np.testing.assert_allclose(model.profile.mean(0),0.,atol=1.e-10)
        table=m.combine(table,claims,scores,model,z[:,:6].mean(1))
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
