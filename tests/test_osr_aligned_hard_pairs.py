import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_hard_pairs as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_154.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("field_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_each_exchange_keeps_the_same_probe_and_position():
    n=6
    h,f,j=np.indices((n,5,n))
    items=np.stack((h,f,j,j*5+f),axis=-1)
    a,b,ga,gb,v=m.pair_design(items,h+f+j,h!=j)
    np.testing.assert_array_equal(a[:,1:],b[:,1:])
    np.testing.assert_array_equal(b[:,0],b[:,2])
    assert np.all(a[:,0]!=a[:,2]) and v.all()
    np.testing.assert_array_equal(ga-gb,a[:,0]-b[:,0])
    assert len(np.unique(a,axis=0))==n*5*(n-1)


def test_tail_weights_and_common_probe_translation():
    rng=np.random.default_rng(154)
    a,b=rng.normal(size=(2,150,4))
    q,u=rng.normal(size=(2,150))
    x=rng.uniform(.1,.9,size=len(a))
    rules,stats=m.fit_pairs(a,b,q,u,x,6)
    assert stats['weighted_unknown'][-1]<=.12
    assert rules[-1,-1]<=rules[0,-1]
    shift=np.arange(4)*10.
    other,_=m.fit_pairs(a+shift,b+shift,q,u,x,6)
    np.testing.assert_allclose(rules[:,:4],other[:,:4],atol=1.e-9)
    np.testing.assert_allclose(a@rules[:,:4].T+rules[:,-1],
                               (a+shift)@other[:,:4].T+other[:,-1],atol=1.e-9)
    assert not np.allclose(rules[0],rules[1])
    with pytest.raises(ValueError):
        m.fit_pairs(a[:-1],b,q,u,x,6)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(154)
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
        angular=m.angular.Model(bank,verifier.fields,verifier.stages[-1][1].rule[:m.angular.SIZE])
        scores=angular.margins(q,fields[-3:])
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        model=verifier.stages[-1][1]
        np.testing.assert_allclose(model.extra[:n].sum(),1.)
        table=m.combine(table,claims,scores,model,z[:,:6].mean(1))
        assert np.all(table[:,:,m.ARMS.index("locked_guard")]<=table[:,:,m.ARMS.index(m.PRIMARY)])
        assert (table[:,:,m.ARMS.index(m.PRIMARY)]>=table[:,:,m.ARMS.index("locked_tangent")]).all()
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE)
            assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(m.PRIMARY)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
