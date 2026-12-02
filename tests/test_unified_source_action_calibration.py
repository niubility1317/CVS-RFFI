import pytest
import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action, real_dot
from experiments.pamf_lora_main import unified_source_action_calibration as method


def nominal(reference):
    kernel = reference.new_tensor([1., .17+.03j, .04j]).expand(len(reference), -1)
    main = torch.ones_like(reference)+.1j
    image = .14j*torch.ones_like(reference)
    return Action(kernel, main, image)


@pytest.mark.parametrize('width', [256,8192])
def test_forward_and_adjoint_including_reflected_edges(width):
    rng = torch.Generator().manual_seed(5)
    signal = torch.randn(2,width,generator=rng,dtype=torch.complex64)
    probe = torch.randn(2,width,generator=rng,dtype=torch.complex64)
    action = nominal(signal)
    delta = .2*torch.randn(2,width+2*method.PAD,generator=rng,dtype=torch.complex64)
    checked = method.PrecalibratedAction(action,delta)
    lhs,lhs_scale = real_dot(checked(signal),probe), signal.norm(dim=-1)*probe.norm(dim=-1)
    rhs = real_dot(signal,checked.adjoint(probe))
    torch.testing.assert_close((lhs-rhs)/lhs_scale, torch.zeros_like(lhs), atol=1e-6, rtol=0.)
    zero = method.PrecalibratedAction(action,torch.zeros_like(delta))
    assert torch.equal(zero(signal),action(signal))
    assert torch.equal(zero.adjoint(probe),action.adjoint(probe))


def test_calibration_uses_only_the_physical_gradient():
    rng = torch.Generator().manual_seed(2)
    observed = torch.randn(2,256,generator=rng,dtype=torch.complex64)
    action = nominal(observed)
    core = nn.Conv1d(9,2,1)
    module = method.CalibratedMAPUpdate(core)
    coarse, reference = .4*observed, .75j*observed
    variance = torch.full((2,),.3)
    scale = torch.ones(2,1)
    prior = method.wave.r17.prior(core,observed,coarse,coarse,variance,action)
    original = method.wave.r17.solve(observed,coarse,prior,variance,action)
    features = torch.randn(2,4,method.BANDS,generator=rng)
    anchor = observed*.7j
    args = ((),anchor,observed,scale,coarse,original,torch.ones_like(scale),reference,features,variance,action)
    restored, physical_loss = module(*args,source_clean=observed*.8j)
    torch.testing.assert_close(restored,anchor,atol=2e-6,rtol=2e-6)
    calibration = module.gain['calibration']
    for head in (calibration.amplitude,calibration.phase):
        assert torch.autograd.grad(restored.abs().sum(),head.bias,allow_unused=True,retain_graph=True)==(None,)
        grad, = torch.autograd.grad(physical_loss,head.bias,retain_graph=True)
        assert torch.isfinite(grad).all() and (grad!=0.).any()
    assert torch.autograd.grad(physical_loss,module.prior.weight,allow_unused=True)==(None,)


def test_quiet_identity_regularizer_prioritizes_unit_response():
    signal = torch.ones(2,256,dtype=torch.complex64)
    scale = torch.ones(2,1)
    action = nominal(signal)
    delta = torch.zeros(2,256+2*method.PAD,dtype=torch.complex64)
    identity = method.source_action_loss(action,delta,signal,signal,scale)
    changed = method.source_action_loss(action,delta+.2,signal,signal,scale)
    torch.testing.assert_close(changed-identity, torch.tensor(.51*.2**2), rtol=0., atol=2e-7)


def test_independent_cpu_score_rejects_before_truth(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    method.write(tmp_path/'state.json',dict(status='RUNNING'))
    with pytest.raises(ValueError,match='Both blind matrices'):
        method.score(tmp_path,'wisig',tmp_path/'truth',tmp_path/'score')
    assert not (tmp_path/'score').exists()
