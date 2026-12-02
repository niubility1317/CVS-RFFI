from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main import dura_real_gain_action_crossfit as refit
from experiments.pamf_lora_main import dura_real_gain_action_crossfit_run as run
from experiments.pamf_restoration.models import pair


class BiasedAction:
    def __call__(self, wave):
        return .85 * wave + (.02+.04j) * wave.conj()

    adjoint = __call__


class Estimator(nn.Module):
    def forward(self, wave, coarse, **kwargs):
        return BiasedAction(), torch.full_like(wave[:, 0, 0], .15)


class NativeGain(nn.Module):
    def forward(self, wave):
        return .9 * wave, None


class Prior(nn.Module):
    def forward(self, features):
        return .1 * features[:, :2]


def native(anchor):
    original = nn.Module()
    original.packet = NativeGain()
    original.physical = SimpleNamespace(coarse=nn.Identity(), estimator=Estimator(), scale_exponent=1.,
                                       variance_from_minimum=1e-5, priors=nn.ModuleList(Prior() for _ in range(3)))
    return refit.CrossfitActionRecovery(original, anchor).eval()


def test_composed_real_adjoint_with_edge_and_image_terms():
    torch.manual_seed(33)
    x, y = torch.randn((2,3,256),dtype=torch.complex128)
    coefficients = .03 * torch.randn(3,6,dtype=torch.complex128)
    action = refit.CorrectedAction(BiasedAction(),coefficients)
    left = (action(x).conj()*y).real.sum(-1)
    right = (x.conj()*action.adjoint(y)).real.sum(-1)
    torch.testing.assert_close(left,right,atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('length', [256, 8192])
def test_crossfit_shrinks_to_the_disjoint_tile_safe_step(length):
    torch.manual_seed(101)
    reference = torch.randn(2,length,dtype=torch.complex64)
    impulse = torch.randn(2,6,dtype=torch.complex64) * .04
    target = (refit.design(reference) @ impulse.unsqueeze(-1)).squeeze(-1)
    found = refit.crossfit_action(reference,target)
    assert (found.abs().sum(-1) <= refit.ACTION_LIMIT+1e-6).all() and found.abs().min() > 0
    fitted = (refit.design(reference) @ found.unsqueeze(-1)).squeeze(-1)
    for k in range(2):
        before = target.reshape(2,refit.TILES,-1)[:, k::2].abs().square().sum((1,2))
        after = (target-fitted).reshape(2,refit.TILES,-1)[:, k::2].abs().square().sum((1,2))
        assert (after < before).all()


@pytest.mark.parametrize('length,anchor', [(8192,'real_gain'), (256,'posterior')])
def test_native_zero_strength_and_bounded_practical_readout(length, anchor):
    torch.manual_seed(31)
    x = torch.randn(2,length,dtype=torch.complex64)
    model = native(anchor)
    model.clean_limit.fill_(-100)
    supplied = x if anchor=='real_gain' else pair(x)
    out, _, old, dose = model(supplied,return_parts=True)
    assert torch.count_nonzero(dose)==0
    torch.testing.assert_close(out,old,atol=0,rtol=0)
    model.action_shrinkage.fill_(1.)
    out, _, old, dose = model(supplied,return_parts=True)
    assert out.shape==supplied.shape and out.dtype==supplied.dtype
    assert out.isfinite().all() and not torch.any(dose>refit.EDIT_LIMIT+1e-6)


def test_source_preparation_and_detail_optimizer_are_wired(monkeypatch):
    torch.manual_seed(19)
    model=native('posterior')
    clean=torch.randn(2,256,dtype=torch.complex64)
    left, right = .7*clean, .8*clean
    monkeypatch.setattr(run.base,'DEVICE',torch.device('cpu'))
    bank,target,stats=run.prepare(model,(clean,left,right),2,'wisig')
    assert bank[0].shape==(3,2,11,256) and stats.isfinite().all()
    values,steps=run.train_detail(model,bank,target,2,100,1,'wisig')
    assert steps==len(values)==1 and values[0]>0
