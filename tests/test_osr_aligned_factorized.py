import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_factorized as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_159.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("ramp_ref","field_ref","member_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_components_agree_with_matrix_and_positive_gain():
    rng=np.random.default_rng(159)
    A=rng.normal(size=(8,2,7,5))+1j*rng.normal(size=(8,2,7,5))
    G=A.conj().swapaxes(-2,-1)@A
    v=rng.normal(size=(8,2,5))+1j*rng.normal(size=(8,2,5))
    bank=(G[:6],v[:6])
    probes=(G[6:],v[6:])
    s=m.aggregate(bank,3)
    q=(m.diag(probes[0]),probes[1])
    scores=m.decompose(s,q)
    direct=m.forward.predict(bank,probes,3,diagonal=True)
    score=lambda name:scores[:,:,m.PARTS.index(name)]
    np.testing.assert_allclose(score("diagonal"),direct[0].mean(-1),atol=1.e-10)
    np.testing.assert_allclose(score("volume"),direct[2].mean(-1),atol=1.e-10)
    assert (score("profile")>=score("diagonal")-1.e-10).all()
    assert (score("separate")>=score("profile")-1.e-10).all()
    for scale in (1.e-3,13.):
        np.testing.assert_allclose(m.profile(m.terms(s,(q[0],q[1]*scale))),score("profile"))
    np.testing.assert_allclose(m.gain(np.array([-2.,0.,4.]),np.array([1.,0.,2.])),[0.,0.,2.])
    zeros=tuple(np.zeros_like(x) for x in s)
    assert np.all(m.decompose(zeros,q)==0)


def test_live_profile_uses_frozen_support_only(monkeypatch):
    rng=np.random.default_rng(159)
    x=rng.normal(size=(6,2,256))
    _,f=m.split(m.paired(np.repeat(x,5,axis=0),np.repeat(x,5,axis=0)))
    bank=m.Bank()
    bank.ramps=f.reshape(6,5,*m.OBS)
    k=m.MODES.index("profile")
    ref=m.distances(bank.ramps,f[:2])
    assert np.ptp(ref[:,:,k])>1.e-4
    def forbidden(*args,**kwargs):
        pytest.fail("unexpected all-arm solve")
    monkeypatch.setattr(m.forward,"predict",forbidden)
    for i in range(2):
        for j in (0,5):
            assert bank.claim_value(6,f[i:i+1],j,k)==pytest.approx(ref[i,j,k])
        monkeypatch.setattr(m,"prepare",forbidden)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(159)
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
            m.ramp.Bank.load(tmp_path/f"rule-{n}.npz",f)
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
            for k in (m.PRIMARY,"locked_joint","locked_diagonal","locked_profile_relative"):
                obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE,arm=k)
                assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(k)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
