import torch

from experiments.cric_dura_comparison.io import write
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main import dura_real_gain_robust_likelihood_run as run
from experiments.pamf_lora_main.dura_real_gain_robust_likelihood import robust_variance, source_weighted_target


def test_joint_outlier_is_suppressed_without_packet_precision_change():
    residual = torch.zeros(3, 32, dtype=torch.complex64)
    residual[:, 11] = 15.+1j
    reference = residual.abs().square()
    reference[1] = 0.
    sigma = torch.tensor([.25, .50, .75])
    trust = torch.tensor([1., 1., 0.])[:, None, None]
    variance = robust_variance(residual, reference, sigma, trust)
    relative = sigma[:, None] / variance
    torch.testing.assert_close(relative.mean(-1), torch.ones(3))
    assert relative[0, 11] < 1. < relative[0, 0]
    torch.testing.assert_close(relative[1:], torch.ones_like(relative[1:]), atol=0., rtol=0.)


class NeighborAction:
    def __call__(self, value):
        return value + .3 * value.roll(1, dims=-1)

    def adjoint(self, value):
        return value + .3 * value.roll(-1, dims=-1)


def test_source_stationary_target_applies_time_weights_before_adjoint():
    rng = torch.Generator().manual_seed(30)
    clean = torch.randn(2, 64, dtype=torch.complex64, generator=rng)
    residual = .01 * torch.randn(2, 64, dtype=torch.complex64, generator=rng)
    variance = torch.rand(3, 2, 64, generator=rng) + .2
    action = NeighborAction()
    expected = clean + SCALE**2 * action.adjoint(residual / variance)
    incorrect = clean + SCALE**2 * (action.adjoint(residual) / variance)
    actual = source_weighted_target(clean, residual, action, variance)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, incorrect)


def test_second_lora_panel_excludes_first_on_same_receiver(tmp_path):
    rt = dict(dataset='lora', project=str(tmp_path))
    folder = tmp_path / 'runs' / run.previous.RUNS['lora']
    folder.mkdir(parents=True)
    first = run.previous.panel(rt)
    write(folder / 'panel.json', first)
    second = run.panel(rt)
    assert first['receiver'] == second['receiver']
    assert len(set(second['blind_order_indices'])) == 800
    assert set(first['blind_order_indices']).isdisjoint(second['blind_order_indices'])
