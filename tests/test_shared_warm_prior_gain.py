import numpy as np
import pytest
import torch
from torch import nn

from experiments.pamf_action_restore.operators import Action
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_warm_prior_gain import (
    CAP, POOL, RETRY, RUN, WarmPriorGain, fixed_proof, reuse_wisig_fit, stage,
)


@pytest.mark.parametrize('points', [256, 8192])
def test_warm_prior_preserves_exact_start_and_learns_both_paths(points):
    torch.manual_seed(3)
    wave = torch.randn(2, points, dtype=torch.complex64)
    main = torch.ones_like(wave)
    image = .1j*main
    action = Action(wave.new_ones((2, 1)), main, image)
    noise = torch.full((2,), .04)
    coarse = .8*wave
    warm = .82*wave
    real = wave.roll(1, dims=-1)
    cores = nn.ModuleList([nn.Conv1d(9, 2, 1), nn.Conv1d(9, 2, 1)])
    second = stage(cores[0], wave, coarse, warm, noise, action)
    final = stage(cores[1], wave, coarse, second, noise, action)
    scale = torch.full((2, 1), 2.)
    anchor = scale*real
    model = WarmPriorGain(cores)
    args = (anchor, wave, scale, coarse, warm, final.detach(), real, noise, action)
    original = model(*args)
    assert torch.equal(original, anchor)
    (original-wave).abs().square().mean().backward()
    for param in (model.cores[0].weight, model.cores[1].weight, model.gain[-1].weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    assert all(param.grad is None for param in cores.parameters())

    with torch.no_grad():
        model.cores[-1].bias.add_(100.)
        restored = model(*args)
    assert not torch.equal(anchor, restored)
    assert (packet_scale(restored-anchor) <= CAP*packet_scale(anchor)+2e-6).all()


def test_retry_reuses_only_the_matching_original_wisig_fit(tmp_path):
    old = tmp_path/'runs'/RUN
    source = old/'source'/'wisig'
    source.mkdir(parents=True)
    proof = fixed_proof('wisig')
    write(source/'fit.json', proof)
    torch.save(dict(weights={'weight': torch.zeros(1)}, proof=proof), source/'gain.pt')
    np.save(source/'u_positions.npy', np.arange(POOL['wisig']))
    new = tmp_path/'runs'/RETRY
    runtime = dict(project=str(tmp_path), run_root=str(new))
    state = dict(run_id=RUN, status='FAILED', error='fit worker failed for lora, wisig', target_truth_read=False)
    write(old/'state.json', state)
    with pytest.raises(ValueError, match='LoRa-only'):
        reuse_wisig_fit(runtime)
    assert not new.exists()

    write(old/'state.json', dict(state, error='fit worker failed for lora'), exclusive=False)
    reuse_wisig_fit(runtime)
    reused = new/'source'/'wisig'
    assert read(reused/'fit.json') == proof
    assert (reused/'gain.pt').read_bytes() == (source/'gain.pt').read_bytes()
