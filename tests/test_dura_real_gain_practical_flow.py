from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main import dura_real_gain_practical_flow as flow
from experiments.pamf_lora_main import dura_real_gain_practical_flow_run as run


def test_spectral_velocity_keeps_real_gain_and_shrinks_quadrature():
    torch.manual_seed(19)
    spectrum = torch.randn(2,256,dtype=torch.complex64) + 1.
    anchor = torch.fft.ifft(spectrum,norm='ortho')
    proposal = torch.fft.ifft((.1+.2j)*spectrum,norm='ortho')
    value = torch.fft.fft(flow.shape_velocity(anchor,proposal),norm='ortho')
    torch.testing.assert_close(value,(.1+.2j*flow.QUADRATURE_WEIGHT)*spectrum,atol=2e-7,rtol=1e-5)


@pytest.mark.parametrize('length',[256,8192])
def test_two_step_rollout_is_bounded_and_zero_start_preserves_anchor(length):
    torch.manual_seed(7)
    initial = torch.randn(2,length,dtype=torch.complex64)
    context = torch.randn(2,flow.INPUT_CHANNELS,length)
    net = flow.VelocityField()
    torch.testing.assert_close(flow.integrate(net,context,initial),initial,rtol=0,atol=0)
    time_steps = []
    def constant(context,state,time):
        time_steps.append(float(time[0,0]))
        return 2.*initial
    recovered = flow.integrate(constant,context,initial)
    relative = (recovered-initial).norm(dim=1) / initial.norm(dim=1)
    torch.testing.assert_close(relative,torch.full_like(relative,flow.PRACTICAL_LIMIT))
    assert time_steps==[0.,.5]


def test_training_path_propagates_real_gradient_to_the_flow(monkeypatch):
    torch.manual_seed(22)
    clean = torch.randn(3,256,dtype=torch.complex64)
    anchors = torch.stack((.7*clean,.85*clean,clean))
    cues = torch.randn(3,3,flow.INPUT_CHANNELS,256)
    factor = torch.ones(3,3,1,dtype=torch.complex64)
    bank = (cues,anchors,factor)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.field = flow.VelocityField()
    model = Model()
    monkeypatch.setattr(run.base,'DEVICE',torch.device('cpu'))
    before = model.field.out.weight.detach().clone()
    history,count=run.train_flow(model,bank,clean,batch=2,seed=191,epochs=1,dataset='wisig')
    assert count==2 and len(history)==1 and history[0]>0
    assert torch.any(model.field.out.weight != before)


def test_forward_gate_selects_clean_at_its_exact_lower_envelope():
    original = torch.ones(2,256,dtype=torch.complex64)
    fields = torch.zeros(2,flow.INPUT_CHANNELS,256)
    factor = torch.ones(2,1,dtype=torch.complex64)
    limit = torch.tensor([[flow.CLEAN_SCALE*flow.MAX_EDIT],[flow.MAX_EDIT]])
    model = SimpleNamespace(cues=lambda x:(fields,original,factor,limit,original),
                            correct=lambda *args:original*.98,field=lambda x,z,t:.02*original)
    out,_,anchor,dose = flow.PracticalFlowRecovery.recover(model,original)
    torch.testing.assert_close(out[0],.98*anchor[0])
    torch.testing.assert_close(out[1],1.02*anchor[1])
    torch.testing.assert_close(dose,torch.full_like(dose,.02))


@pytest.mark.parametrize('dataset,updates',[('lora',480),('wisig',204)])
def test_integration_depth_and_legacy_training_updates_have_separate_contracts(dataset, updates):
    current, archived = run.expected(dataset),run.archived_contract(dataset)
    assert current['flow_integration_steps']==flow.STEPS==2 and 'flow_steps' not in current
    assert archived['flow_steps']==archived['clean_steps']==updates
    assert archived['optimizer_updates']==2*updates and 'flow_integration_steps' not in archived
