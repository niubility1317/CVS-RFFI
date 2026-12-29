import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from experiments.pamf_ground import proxy, train, features
from experiments.osr import aligned_pamf as osr
from experiments.osr.aligned_predict import check_config


def test_proxy_fold_identity_and_tied_ranking():
    z = np.broadcast_to(np.eye(6)[None,:,None,:], (15,6,40,6)).copy()
    fixed = proxy.calibrate(z)
    row = proxy.evaluate(z, fixed)
    assert fixed == row['auc'] == row['oscr'] == row['A'] == row['R'] == row['correct_at_far10'] == 1
    assert row['probes'] == 3150 and len(row['by_domain']) == 15
    z.fill(1.)
    row = proxy.evaluate(z, 0.)
    assert row['auc'] == .5 and row['oscr'] == pytest.approx(.1)
    assert row['correct_at_far10'] == 0 and row['R'] == 0


def test_worst_pairs_and_gradients():
    torch.manual_seed(12)
    net = features.Fingerprint()
    z = net(torch.randn(60,136,45)).reshape(2,6,5,-1)
    a = train.objective(*z,'open_mean')
    b = train.objective(*z,'open_tail')
    assert b[2] > a[2] and b[1] == a[1]
    torch.testing.assert_close(a[0],train.objective(*z,'pamf_open')[0])
    b[0].backward()
    assert all(p.grad is not None and p.grad.norm() > 0 and torch.isfinite(p.grad).all()
               for p in net.parameters())


def test_compensated_source_views_and_fixed_handle(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('code').resolve()))
    iq = np.random.default_rng(5).normal(size=(1,2,256)).astype('f')
    result = train.practical(iq,[0],[1],[1],['opaque'],aligned=True,scenario='practical_high')
    assert result.shape == iq.shape and np.isfinite(result).all()
    cfg = json.loads(Path('configs/pamf_open_01.json').read_text())
    check_config(cfg)
    for field, bad in [('shots',4),('aligned_run','prior'),('evidence_ref','wrong'),('classifier_ref','wrong')]:
        with pytest.raises(ValueError):
            check_config(dict(cfg,**{field:bad}))


def test_gallery_reload_independence_and_invalid_support(tmp_path):
    rng = np.random.default_rng(33)
    x = rng.normal(size=(6,5,2,64))
    x /= np.linalg.norm(x,axis=-1,keepdims=True)
    m = osr.Gallery(list('abcdef'),range(30),x)
    with pytest.raises(ValueError):
        osr.Gallery(m.names,[0]*30,x)
    with pytest.raises(ValueError):
        osr.Gallery(m.names,m.ids,x[:,:4])
    p = tmp_path/'state.npz'
    m.save(p)
    n = osr.Gallery.load(p)
    q = x[:,0]
    plane = rng.normal(size=(6,6))
    full = m.scores(q,plane)
    np.testing.assert_allclose(full[...,0],plane)
    np.testing.assert_allclose(full[:1],n.scores(q[:1],plane[:1]))
    assert n.verify(q[0],'c',plane[0,2])['margin'] == pytest.approx(full[0,2,-1])
    with pytest.raises(FileExistsError):
        m.save(p)
