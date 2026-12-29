import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_projective as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_132.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_known_preamble_and_per_packet_cfo():
    # Periodic first 200 samples with the 12 L-STF tones, then a different field.
    x=np.zeros(80,complex)
    x[m.BINS[m.ACTIVE]]=np.exp(1j*np.arange(12))
    tail=np.random.default_rng(49).normal(size=56)
    iq=np.r_[np.tile(np.fft.ifft(x)[:20],10),tail]
    phase=np.exp(.83j+2j*np.pi*19000*np.arange(256)/25e6)
    p=np.stack((iq,iq*phase))
    z=m.tones(np.stack((p.real,p.imag),axis=1))
    assert z.shape==(2,52,3) and m.ACTIVE.sum()==12
    # The shared CFO routine first makes the steady waveform unit RMS.
    np.testing.assert_allclose(z[0,:,0],x[m.BINS]/np.sqrt(12.),atol=1.e-7)
    np.testing.assert_allclose(z[1],np.exp(.83j)*z[0],atol=1.e-7)
    with pytest.raises(ValueError):
        m.tones(np.zeros((1,2,256)))


def test_per_frequency_common_gain_and_frobenius_metric():
    rng=np.random.default_rng(25)
    z=rng.normal(size=(2,52,3))+1j*rng.normal(size=(2,52,3))
    h=rng.normal(size=(2,52,1))+1j*rng.normal(size=(2,52,1))
    u=m.project(z)
    np.testing.assert_allclose(m.project(z*h),u,atol=1.e-12)
    inner=(m.unit(z[0])*m.unit(z[1]).conj()).sum(1)
    np.testing.assert_allclose((u[0]*u[1]).sum(1),abs(inner)**2,atol=1.e-12)
    z[...,0]*=1j
    shifted=m.project(z)
    np.testing.assert_allclose(shifted[...,:3],u[...,:3],atol=1.e-12)
    assert not np.allclose(shifted,u)


def test_fold_only_and_label_invariance():
    rng=np.random.default_rng(73)
    v=rng.normal(size=(6,5,*m.SHAPE))+1j*rng.normal(size=(6,5,*m.SHAPE))
    w,_=m.calibrate(v)
    perm=[4,1,0,3,5,2]
    a,_=m.calibrate(v[perm,::-1])
    np.testing.assert_allclose(a,w,atol=1.e-10)
    q=v[:,0]
    model=m.Model(v,w)
    np.testing.assert_allclose(model.margins(q),model.margins(q[::-1])[::-1],atol=1.e-10)
    np.testing.assert_allclose(model.margins(q)[:1,:,-1],model.joint(q[:1]),atol=1.e-10)


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(132)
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
        verifier=m.Bank.load(tmp_path/f"rule-{n}.npz",f)
        scores=verifier.stages[-1][1].margins(fields[-3:])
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
