from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import tri_clean95 as t, w24_fast as fast
from experiments.pamf_lora_main.tri_clean95_delivery import frozen_predictions
from experiments.pamf_ssl_research.u_gradprotect_objective import protected_loss


def test_source_only_and_qualified_prediction(tmp_path):
    with pytest.raises(ValueError, match='random initialization'):
        t.study(dict(w24_fast=True))
    np.savez(tmp_path/'U_s_metadata.npz', ids=[7], rx_i=[1], y=[4])
    with pytest.raises(ValueError, match='TX access'):
        t.labels(tmp_path, dict(role_ids={'U_s': [7]}), 'U_s')
    with pytest.raises(ValueError, match='selection'):
        frozen_predictions(Path(tmp_path), list(t.W24_FAST_ROWS), qualified_rows=t.W24_FAST_ROWS)


def test_native_perturbation_is_packet_local_and_jointly_normalized():
    x = np.exp(2j*np.pi*.05*np.arange(8192)).astype('complex64')
    raw = np.stack([x, x*3])
    a, b = fast.receiver_views(raw, .008, 9)
    assert a.shape == (2, 8, 2, 432)
    assert not np.array_equal(a, b)
    np.testing.assert_allclose((a[..., :384]**2).sum(2).mean((1, 2)), 1., atol=2e-6)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    for view in fast.receiver_views(raw, 0., 9):
        np.testing.assert_allclose(view[0], view[1], atol=2e-6)


def test_packing_keeps_all_six_partner_sets_separate():
    raw = torch.arange(16.).reshape(2, 8, 1, 1)
    ix = torch.arange(16).roll(8)
    style = (ix, torch.ones(16,dtype=torch.bool), torch.rand(16,1,1), {'t2.pool':True})
    def capture(model, x, plan, capture):
        rows, valid, mix, flags = plan
        assert torch.equal(x.flatten()[rows], x.reshape(6,2,8).flip(1).flatten())
        assert torch.equal(mix.view(6,16),style[2].view(1,16).expand(6,-1))
        return x, x, {'maps':x}, {'raw':x}
    with patch.object(fast,'packet_outputs',capture):
        out = fast.packed_views(None,raw,raw+100,raw+200,style)
    assert [a[0][0,0].item() for a in out] == [200,200,100,100,0,0]
    assert [bool(a[2]) and bool(a[3]) for a in out] == [True,True,False,False,False,False]


def test_projection_matches_original_with_missing_and_conflicting_gradients():
    params = [torch.nn.Parameter(torch.ones(n)) for n in (2,3,4,5,6,7)]
    named = list(zip(('p.t2.a','p.t2.b','p.cls_head.a','p.cls_head.b','other','idle'),params))
    def objectives():
        a,b,c,d,e,_ = params
        return (a.sum()+2*b.sum()+c.sum(), -3*a.sum()+d.sum()+e.sum())
    orig,_,_ = protected_loss(*objectives(), named)
    orig.backward()
    ref = [p.grad for p in params]
    for p in params:
        p.grad = None
    fast.grouped_backward(*objectives(), named)
    for p,g in zip(params, ref):
        torch.testing.assert_close(p.grad,g)
