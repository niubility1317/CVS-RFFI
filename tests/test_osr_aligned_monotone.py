import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_monotone as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_155.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("field_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_mixture_is_monotonic_for_fixed_order_and_permutation_equivariant():
    rng=np.random.default_rng(155)
    s=rng.normal(size=(8,6,2))
    sim=np.round(rng.normal(size=(8,6)))
    center=rng.normal(size=(6,2))
    params=np.array([[.3,.5],[2.,3.]])
    first=m.primitives(s,sim,center,params)
    second=m.primitives(s+rng.uniform(size=s.shape),sim,center,params)
    assert np.all(second>=first-1.e-12)
    np.testing.assert_allclose(first,m.primitives(s[:,::-1],sim[:,::-1],center,params),atol=1.e-12)


def test_probe_or_gallery_is_matched_not_both():
    i,f,j=np.indices((6,5,6))
    x=np.stack((i,f,j,j*5+f,i,f,j,i),axis=-1)
    gate=i+j+f
    for switch in (True,False):
        a,b,ga,gb=m.comparisons(x,gate,switch)
        assert len(a)==150 and np.all(b[:,0]==b[:,2])
        np.testing.assert_array_equal(a[:,1],b[:,1])
        aligned,changed=(2,0) if switch else (0,2)
        np.testing.assert_array_equal(a[:,aligned],b[:,aligned])
        assert np.all(a[:,changed]!=b[:,changed])
        np.testing.assert_array_equal(ga-gb,a[:,changed]-b[:,changed])


def test_constrained_solution_obeys_kkt_on_active_and_free_coefficients():
    rng=np.random.default_rng(105)
    d=rng.normal(size=(53,8))
    d[:,0]-=3.
    weights=rng.uniform(size=53)
    a=m.simplex_fit(d,weights,6)
    assert a.min()>=0. and a.sum()==pytest.approx(1.)
    grad=d.T@(weights*(d@a-1.))/weights.sum()+(a-1./8)/6
    assert a[0]==0. and grad[0]>=grad.min()
    np.testing.assert_allclose(grad[a>1.e-10],grad.min(),atol=1.e-10)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(155)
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
