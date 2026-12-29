import json
from pathlib import Path

import numpy as np
import pytest

from experiments.osr import aligned_bands as m, six_response as six
from experiments.osr.aligned_predict import check_config
from experiments.osr.aligned_score import scheme


def test_sources_and_compensated_window():
    c=json.loads(Path("configs/osr_aligned_133.json").read_text())
    check_config(c)
    assert scheme(c) is m
    for key in ("classifier_ref","aligned_run","splits","evidence_ref","reference_run","input_path"):
        with pytest.raises(ValueError):
            check_config(dict(c,**{key:"wrong"}))


def test_complete_matched_grid():
    grid=np.stack(list(m.NEIGHBORS.values()))
    assert len(grid)==20 and len(np.unique(grid,axis=0))==20 and m.ADJACENT.sum()==24
    assert not (m.ADJACENT&m.ACTIVE).any()
    np.testing.assert_array_equal(grid.sum(0),m.ADJACENT*10)
    ref=m.BINS[m.ACTIVE]
    for mask in grid:
        ks=m.BINS[mask]
        assert len(ks)==12
        np.testing.assert_array_equal(ks,-ks[::-1])
        assert (abs(ks-ref)==1).all() and np.mean(abs(ks))==np.mean(abs(ref))


def test_common_mode_and_noise_geometry():
    rng=np.random.default_rng(133)
    z=rng.normal(size=(3,2,52,3))+1j*rng.normal(size=(3,2,52,3))
    offset=rng.normal(size=(3,2,52,1))+.5j
    scale=rng.normal(size=(3,2,52,1))+1j*rng.normal(size=(3,2,52,1))
    u=m.contrasts(np.eye(3)).T
    np.testing.assert_allclose(u@u.T,np.eye(2),atol=1.e-14)
    np.testing.assert_allclose(m.project(m.contrasts(z*scale+offset)),m.project(m.contrasts(z)),atol=1.e-12)
    assert not np.allclose(m.project(z+offset),m.project(z))


def test_matched_columns_and_live_decision():
    rng=np.random.default_rng(134)
    z=rng.normal(size=(31,*m.SHAPE))+1j*rng.normal(size=(31,*m.SHAPE))
    x=z[:30].reshape(6,5,*m.SHAPE)
    controls,_=m.base.calibrate(x)
    w,info=m.base.calibrate(x,modes=m.MODES,describe=m.representations)
    model=m.Model(x,w)
    q=z[-1:]
    old=m.base.Model(x,controls).margins(q)
    now=model.margins(q)
    assert len(info["support_top"])==len(m.MODES)
    for key in ("active","quiet","joint"):
        np.testing.assert_allclose(now[:,:,m.MODES.index(key)],old[:,:,m.base.MODES.index(key)])
    np.testing.assert_allclose(model.deployed(q),now[:,:,m.MODES.index("contrast")])
    np.testing.assert_allclose(model.margins(z)[-1:],now,atol=1.e-12)
    assert m.Bank.space!=m.base.Bank.space


def test_archive_and_live_scoring_agree(tmp_path):
    p=m.parent
    rng=np.random.default_rng(133)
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
            m.base.Bank.load(tmp_path/f"rule-{n}.npz",f)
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
