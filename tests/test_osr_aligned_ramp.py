import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_ramp as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_157.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("ramp_ref","field_ref","member_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def signal(change=False):
    t=np.arange(256)
    h=np.zeros(len(m.LAGS),dtype=complex)
    h[5:8]=[1.,.15+.05j,-.1j]
    samples=t[:,None]-m.LAGS
    X=np.where(samples<0,0.,np.where(samples<200,m.ideal(samples,False),m.ideal(samples,True)))
    envelope=np.where((samples>=0)&(samples<20),.8+.1j,1.) if change else 1.
    return (X*envelope)@h


def as_iq(x):
    return np.stack((x.real,x.imag),axis=1)


def test_reference_fit_cannot_observe_either_probe_interval():
    a,b=signal(),signal(True)
    b[140:185]+=.5j
    y=as_iq(np.stack((a,b)))
    _,h,noise=m.infer(y)
    np.testing.assert_allclose(h[0],h[1])
    np.testing.assert_allclose(noise[0],noise[1])
    z=m.observe(y)
    assert np.max(abs(z[0,:2]))<1.e-4
    np.testing.assert_allclose(z[1,0,:10].mean(),-.2+.1j,atol=.04)
    assert np.max(abs(z[1,0,10:]))<.02
    assert np.linalg.norm(z[1,1])>.05
    with pytest.raises(ValueError):
        m.observe(np.zeros_like(y))


def test_phase_gain_frequency_and_batch_invariance():
    x=signal(True)
    y=x*3.1*np.exp(1j*(.79+.012*np.arange(256)))
    z=m.observe(as_iq(np.stack((x,y))))
    np.testing.assert_allclose(z[0],z[1],atol=2.e-6)
    np.testing.assert_allclose(z[:1],m.observe(as_iq(x[None])),atol=2.e-6)
    rng=np.random.default_rng(157)
    x=rng.normal(size=(6,5,*m.OBS))+1j*rng.normal(size=(6,5,*m.OBS))
    a=m.distances(x,x[0])
    np.testing.assert_allclose(a[:1],m.distances(x,x[0,:1]))
    np.testing.assert_allclose(a[:,::-1],m.distances(x[::-1],x[0]))


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(157)
    support=rng.normal(size=(11,5,p.DEPTH,320)).astype('f')*.02
    for j,width in six.band.branch.w.VIEWS:
        support[:,:,j,width:]=0.
    q=rng.normal(size=(3,p.DEPTH,320)).astype('f')*.02
    fields=m.paired(rng.normal(size=(58,2,256)),rng.normal(size=(58,2,256)))
    verifier=m.Bank()
    previous=0
    bank=table=core=None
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
        angular=m.prev.angular.Model(bank,verifier.fields,verifier.stages[-1][1].rule[:m.prev.angular.SIZE])
        short,extra=m.split(fields[-3:])
        scores=angular.margins(q,short)
        s,_,_,z=bank.gate.full(q)
        claims=bank.table(s,z)[:,:,2]
        model=verifier.stages[-1][1]
        np.testing.assert_allclose(model.extra[:n].sum(),1.)
        core=m.prev.combine(core,claims,scores,model,z[:,:6])
        controls=core[:,:,[m.prev.ARMS.index(k) for k in m.CONTROLS]]
        cut,scale=verifier.cuts[-1]
        a=(m.distances(verifier.ramps,extra)-cut)/scale
        table=m.combine(table,controls,a)
        assert table.shape==(3,n,len(m.ARMS))
        for j in (0,n-1):
            for k in (m.PRIMARY,"locked_first","locked_steady","locked_filter"):
                obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE,arm=k)
                assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(k)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
