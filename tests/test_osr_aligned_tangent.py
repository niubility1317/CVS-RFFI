import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_tangent as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_146.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_isometry_and_within_between_decomposition():
    rng=np.random.default_rng(11)
    z=rng.normal(size=(25,*m.SHAPE))+1j*rng.normal(size=(25,*m.SHAPE))
    p=m.prev.witness(z)
    x=m.vector(p)
    np.testing.assert_allclose(m.prev.sq(x[1:]-x[0]),m.prev.sq(p[1:]-p[0]),atol=1.e-12)
    x=x.reshape(5,5,2,40,3)
    c,w,b=m.scatter(x)
    v=x[:,:,1,9]
    np.testing.assert_allclose(w[1,9],np.mean([np.cov(a.T) for a in v],0))
    np.testing.assert_allclose(b[1,9],np.cov(v.mean(1).T))
    # Distinct positions only within an identity. Across devices all pairs are valid.
    own=[np.outer(a[i],a[j]) for a in v for i in range(5) for j in range(5) if i!=j]
    other=[np.outer(v[i].mean(0),v[j].mean(0)) for i in range(5) for j in range(5) if i!=j]
    np.testing.assert_allclose(b[1,9]-w[1,9]/5,np.mean(own,0)-np.mean(other,0),atol=1.e-12)


def test_metrics_are_psd_and_respect_common_axis():
    rng=np.random.default_rng(46)
    z=rng.normal(size=(7,5,2,40,3))
    v=m.metrics(z)
    assert np.linalg.eigvalsh(v).min()>-1.e-10
    np.testing.assert_allclose(m.trace(v).mean(-1),1.,atol=1.e-9)
    np.testing.assert_allclose(m.move(v[m.METRICS.index('fisher')]),v[m.METRICS.index('fisher_moved')])
    z[:]=0.
    z[...,0]=1
    t=m.metrics(z)
    a=t[m.METRICS.index("tangent")]
    r=t[m.METRICS.index("radial")]
    assert a[0,0,0,0]<a[0,0,1,1] and r[0,0,0,0]>r[0,0,1,1]
    assert np.isfinite(t).all()


def test_exclude_claimant_in_all_metric_estimators():
    rng=np.random.default_rng(15)
    g=rng.normal(size=(27,8))
    k=g@g.T
    z=rng.normal(size=(27,*m.SHAPE))+1j*rng.normal(size=(27,*m.SHAPE))
    y=m.prev.witness(z)
    a=m.Evidence(k[:24,:24],y[:24],4)
    y[:4]*=2.
    b=m.Evidence(k[:24,:24],y[:24],4)
    np.testing.assert_array_equal(a.transforms[0],b.transforms[0])
    assert not np.allclose(a.transforms[2],b.transforms[2])
    y=m.prev.witness(z)
    scores=a.score(k[24:,:24],y[24:])
    original=m.prev.Regressors(k[:24,:24],y[:24],4).score(k[24:,:24],y[24:])[0]
    np.testing.assert_allclose(scores[:,:,:2],original[:,:,[0,5]],atol=1.e-11)
    np.testing.assert_allclose(scores[:,:,1],scores[:,:,2],atol=1.e-11)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(146)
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
