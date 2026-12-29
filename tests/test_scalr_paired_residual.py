import json
from pathlib import Path
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_residual_run as run
from experiments.pamf_phase2_practical.milkr.scalr_paired_residual import (
    Regression, centered, inside, paired_vectors, Space, physical, unit)
from experiments.pamf_phase2_practical.scalr_residual_score import score


def test_matching_prefix_and_truth_barrier(tmp_path):
    cfg=json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_paired_residual_20261230.json').read_text())
    run.check(cfg)
    for k in ('units','source','reference','cached','aligned','gate','osr','arms','sessions','primary','seed'):
        with pytest.raises(ValueError):
            run.check(dict(cfg,**{k:None}))
    (tmp_path/'predictions_complete.json').write_text('{"status":"PREDICTING"}')
    with pytest.raises(ValueError,match='Truth unavailable'):
        score(cfg,{},tmp_path)


def test_device_press_matches_refitting_and_ignores_excluded_devices():
    rng=np.random.default_rng(104)
    y=np.repeat(np.arange(7),5)
    donor=y<5
    d=rng.normal(size=(len(y),9))
    m=d@rng.normal(size=(9,9))+rng.normal(size=(7,9))[y]
    op=Regression.fit(m,d,y,donor)
    labels=y[donor]
    e,t=centered(d[donor],labels),centered(m[donor],labels)
    reg=np.sum(e**2)/20
    cross=np.empty_like(e)
    for group in range(5):
        mask=labels!=group
        cross[~mask]=e[~mask]@np.linalg.solve(e[mask].T@e[mask]+reg*np.eye(9),e[mask].T@t[mask])
    assert op.gain==pytest.approx(np.clip((cross*t).sum()/(cross**2).sum(),0,1))
    assert op.held_reduction==pytest.approx(1-((t-op.gain*cross)**2).sum()/(t**2).sum())
    assert op.held_reduction>0
    m[~donor]+=10000
    d[~donor]*=-13
    changed=Regression.fit(m,d,y,donor)
    np.testing.assert_allclose(changed.correction(d[:5]),op.correction(d[:5]))
    donor[0]=False
    with pytest.raises(ValueError,match='Whole donor'):
        Regression.fit(m,d,y,donor)


def test_identical_paths_and_class_constant_changes_do_not_create_a_correction():
    rng=np.random.default_rng(41)
    y=np.repeat(np.arange(6),5)
    raw=rng.normal(size=(len(y),7,8))
    first,mid,change=paired_vectors(raw,raw)
    np.testing.assert_allclose(first,mid)
    x=unit(rng.normal(size=(len(y),256))+1j*rng.normal(size=(len(y),256)))
    gram=physical(x,x)
    bank=Space.fit(mid,change,gram,y,y>=0)
    assert bank.nuisance.gain==0
    np.testing.assert_allclose(bank.bank,first)
    constant=rng.normal(size=(6,change.shape[1]))[y]
    op=Regression.fit(mid,constant,y,y>=0)
    np.testing.assert_array_equal(op.correction(constant),np.zeros_like(mid))


def test_same_packet_and_group_peaks():
    rng=np.random.default_rng(4)
    x=rng.normal(size=(35,7,16))
    a,b,c=paired_vectors(x,x+.5*rng.normal(size=x.shape))
    y=np.repeat(np.arange(7),5)
    matrix=a@a.T
    bank=Space.fit(b,c,matrix,y,y<5)
    z=bank.evidence(b,c,matrix)
    np.testing.assert_allclose(z[:1],bank.evidence(b[:1],c[:1],matrix[:1]),atol=1.e-12)
    parent=rng.normal(size=z.shape)
    parent[2,:]=0.
    v=inside(parent,z)
    np.testing.assert_array_equal(parent[2],v[2])
    for part in (slice(0,6),slice(6,None)):
        np.testing.assert_array_equal(parent[:,part].max(1),v[:,part].max(1))
    np.testing.assert_array_equal(inside(parent,z,arrivals_only=True)[:,:6],parent[:,:6])
