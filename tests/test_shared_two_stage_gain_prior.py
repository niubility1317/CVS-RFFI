import pytest
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main.shared_two_stage_gain_prior import CORRECTION_CAP, TwoStageGainPrior, encode


@pytest.mark.parametrize('points', [256, 8192])
def test_two_map_stages_start_at_anchor_and_keep_a_waveform_cap(points):
    torch.manual_seed(14)
    observed = torch.randn(1, points, dtype=torch.complex64)
    anchor = observed + .15*torch.randn_like(observed)
    other = observed.roll(1, dims=-1)
    action = Action(torch.ones(1, 1, dtype=observed.dtype), torch.ones_like(observed), torch.zeros_like(observed))
    inputs = encode(observed, lambda y: (anchor, y, other, action, torch.tensor([.04]), None))
    model = TwoStageGainPrior()
    first, final = model(*inputs)
    assert torch.equal(first, anchor) and torch.equal(final, anchor)
    (final - observed).abs().square().mean().backward()
    for gradient in (model.iq.out.weight.grad, model.spectral[-1].weight.grad):
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    with torch.no_grad():
        model.iq.out.bias.fill_(3.)
        model.spectral[-1].bias.fill_(2.)
        first, final = model(*inputs)
    assert not torch.equal(first, final)
    for stage in (first, final):
        assert (packet_scale(stage-anchor) <= CORRECTION_CAP*packet_scale(anchor)+2e-6).all()


def test_distinct_gpus_run_in_parallel_with_a_freeze_barrier(tmp_path, monkeypatch):
    root = tmp_path/'runs'/'paired'
    root.parent.mkdir()
    runtime = tmp_path/'runtime.json'
    write(runtime, dict(run_id='paired', project=str(tmp_path), run_root=str(root), python='python', gpu=7,
                        gpu_by_dataset={'lora': 7, 'wisig': 2}))
    events = []

    class Worker:
        def __init__(self, cmd, *, env, **kwargs):
            phase, dataset = cmd[-1], cmd[-2]
            self.pid = len(events)+1
            self.key = (phase, dataset, env['CUDA_VISIBLE_DEVICES'])
            events.append(('start', *self.key))

        def wait(self):
            events.append(('frozen', *self.key))
            return 0

    monkeypatch.setattr(learned, 'free_gpus', lambda: [2, 7])
    monkeypatch.setattr(learned.subprocess, 'Popen', Worker)
    learned.dispatch_pipeline(runtime, ('paired',), 'test')
    assert events == [(action, phase, dataset, gpu) for phase in ('fit', 'predict')
                      for action in ('start', 'frozen') for dataset, gpu in (('lora', '7'), ('wisig', '2'))]
    assert read(root/'state.json')['status'] == learned.base.COMPLETE
