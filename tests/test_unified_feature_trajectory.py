import numpy as np
import pytest
import torch

from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import unified_feature_trajectory as method


def test_feature_direction_distinguishes_repair_and_preservation():
    anchor = torch.tensor([[1.,0.,0.]])
    clean = torch.tensor([[0.,1.,0.]])
    away = torch.tensor([[0.,0.,1.]])
    at_anchor = method.feature_distances(anchor,clean,anchor)
    at_clean = method.feature_distances(clean,clean,anchor)
    at_away = method.feature_distances(away,clean,anchor)
    assert at_clean[0] < at_anchor[0]
    assert at_anchor[1] < at_clean[1]
    assert at_away[0] > at_clean[0] and at_away[1] > at_anchor[1]


def test_teacher_targets_have_no_gradient_and_equal_features_are_finite():
    anchor = torch.tensor([[1.,0.,0.],[1.,0.,0.]],requires_grad=True)
    clean = torch.tensor([[0.,1.,0.],[1.,0.,0.]],requires_grad=True)
    restored = torch.tensor([[.8,.1,.2],[.9,.1,.2]],requires_grad=True)
    loss = method.feature_objective(restored,clean,anchor,torch.tensor([0,1]),
                                    torch.tensor([True,True]),torch.tensor([-1.,1.]),2)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(restored.grad).all()
    assert (restored.grad.norm(dim=-1)>0).all()
    assert clean.grad is None and anchor.grad is None


def test_extra_source_features_preserve_original_teacher_and_metadata(monkeypatch):
    monkeypatch.setattr(inline,'DEVICE','cpu')
    monkeypatch.setattr(inline,'as_complex',torch.from_numpy)
    clean = np.ones((2,256),dtype=np.complex64)
    observed = 2*clean
    quiet = np.array([True,False])
    def encode(signal, _):
        nominal = Action(torch.ones(2,1,dtype=signal.dtype),torch.ones_like(signal),torch.zeros_like(signal))
        return signal,nominal
    def reader(signal, *, with_features=False):
        gain=signal.real.mean(-1)
        logits=torch.stack((gain,-gain),dim=1)
        if with_features:
            return logits,torch.stack((gain,gain.square()),dim=1)
        return logits
    opts=dict(include_anchor_logits=True,include_clean_logits=True,encoder=encode)
    base=inline.encode_source_pairs(clean,observed,quiet,'wisig',None,reader,**opts)
    bank=inline.encode_source_pairs(clean,observed,quiet,'wisig',None,reader,include_features=True,**opts)
    assert len(base)+2==len(bank)
    torch.testing.assert_close(bank[0],base[0])
    assert all(torch.equal(left,right) for left,right in zip(bank[3:],base[1:],strict=True))
    assert torch.equal(bank[1],torch.ones((2,2)))
    assert torch.equal(bank[2],torch.tensor([[2.,4.],[2.,4.]]))


def test_phase_keeps_same_matching_archive_and_rejects_early_truth(tmp_path,monkeypatch):
    assert method.PANEL.seed==method.archive.PANEL.seed
    assert method.PANEL.lora_rx==method.archive.PANEL.lora_rx
    assert method.PANEL.wisig_split==method.archive.PANEL.wisig_split
    assert method.fixed_proof('lora',commit='a')['steps']==method.previous.STEPS
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    method.write(tmp_path/'state.json',dict(status='RUNNING'))
    with pytest.raises(ValueError,match='Both blind matrices'):
        method.score(tmp_path,'lora',tmp_path/'truth',tmp_path/'output')
    assert not (tmp_path/'output').exists()
