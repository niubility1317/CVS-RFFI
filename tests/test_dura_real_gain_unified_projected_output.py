import pytest
import torch

from experiments.pamf_lora_main.dura_real_gain_unified_projected_output import ProjectedOutput, limited_step


def test_projection_respects_quadratic_residual_budget():
    residual = torch.tensor([[1.,0.],[1.,0.],[1.,0.],[1.,0.],[1.,0.]],dtype=torch.complex128)
    edit = torch.tensor([[-1.,0.],[2.,0.],[0.,1.j],[0.,0.],[0.,0.]],dtype=torch.complex128)
    allowance = torch.tensor([.44,0.,.25,0.,.3],dtype=torch.float64)
    expected = torch.tensor([.2,1.,.5,1.,1.],dtype=torch.float64)
    step = limited_step(residual,edit,allowance)
    torch.testing.assert_close(step,expected)
    error = (residual-step[:,None]*edit).abs().square().sum(1)
    assert torch.all(error <= residual.abs().square().sum(1) + allowance + 1e-12)


def test_projection_has_finite_gradient_at_null_and_nontrivial_directions():
    edit = torch.tensor([[0.,0.],[0.,1.j],[-1.,0.],[2.,0.]],dtype=torch.complex64,requires_grad=True)
    residual = torch.ones_like(edit)
    step = limited_step(residual,edit,torch.tensor([0.,0.,.2,.3]))
    ((step[:, None] * edit).abs().square().mean() + step.mean()).backward()
    assert edit.grad.isfinite().all()


@pytest.mark.parametrize('received', (torch.zeros(2,8192),torch.zeros(2,2,8192),torch.zeros(2,2,256).double()))
def test_projected_output_rejects_non_native_input(received):
    model = ProjectedOutput(torch.nn.Module(),'real_gain')
    with pytest.raises(ValueError,match='native'):
        model(received)
