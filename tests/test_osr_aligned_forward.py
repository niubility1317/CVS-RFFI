import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_forward as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_158.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("ramp_ref","field_ref","member_ref","classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_evidence_matches_direct_complex_gaussian():
    rng=np.random.default_rng(158)
    # Four independent support observations with one latent coefficient vector per path.
    A=(rng.normal(size=(5,2,9,4))+1j*rng.normal(size=(5,2,9,4)))/4
    z=rng.normal(size=(5,2,9))+1j*rng.normal(size=(5,2,9))
    G=A.conj().swapaxes(-2,-1)@A
    v=(A.conj().swapaxes(-2,-1)@z[...,None])[...,0]
    pred=m.predict((G[:4],v[:4]),(G[4:],v[4:]),4)[0]
    for side in (0,1):
        def logdensity(ix):
            x=A[ix,side].reshape(-1,4)
            y=z[ix,side].reshape(-1)
            C=np.eye(len(y))+x@x.conj().T
            return -np.linalg.slogdet(C)[1]-np.vdot(y,np.linalg.solve(C,y)).real
        reference=logdensity(slice(None))-logdensity(slice(4))-logdensity(slice(4,5))
        np.testing.assert_allclose(pred[0,0,side],reference,atol=1.e-10)


def test_sufficient_reconstruction_and_symmetries():
    rng=np.random.default_rng(158)
    raw=rng.normal(size=(32,2,256))
    _,x=m.split(m.paired(raw,raw))
    G,v,_,_=m.sufficient(x)
    y,h,noise=m.ramp.infer(raw)
    A=np.einsum("bl,tlk->btk",h,m.ramp.BASIS)
    lam=noise+.05*(abs(A)**2).sum((1,2))/20.+1.e-8
    rhs=(A.conj().transpose(0,2,1)@(y[:,:45]-h@m.ramp.ONSET.T)[...,None])[...,0]
    np.testing.assert_allclose(v[:,0,:,0],rhs/lam[:,None],rtol=1.e-5,atol=1.e-5)
    np.testing.assert_allclose(G[:,0],G[:,1])
    bank=x[:30].reshape(6,5,*m.OBS)
    score=m.distances(bank,x[30:])
    np.testing.assert_allclose(score[0],m.distances(bank,x[30:31])[0],atol=1.e-7)
    order=np.array([2,4,0,1,3])
    np.testing.assert_allclose(score[:,:,:-2],m.distances(bank[:,order],x[30:])[:,:,:-2],atol=1.e-7)
    np.testing.assert_allclose(score[:,:,m.MODES.index("raw_joint")],score[:,:,m.MODES.index("restored_joint")])
    with pytest.raises(ValueError):
        m.split(m.ramp.paired(raw,raw))


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(158)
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
            for k in (m.PRIMARY,"locked_leading","locked_steady","locked_ramp"):
                obs=verifier.verify_claim(q[1],fields[-2],bank.names[j],space=p.SPACE,arm=k)
                assert obs["margin"]==pytest.approx(table[1,j,m.ARMS.index(k)],abs=1.e-7)
    with pytest.raises(ValueError):
        m.Bank.load(tmp_path/"rule-11.npz",tmp_path/"bank-6.npz")
    with pytest.raises(ValueError):
        verifier.verify_claim(q[0],fields[-3],"a",space="old")
