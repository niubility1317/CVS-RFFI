from types import SimpleNamespace

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_inherited_score as score
from experiments.pamf_lora_main import dura_real_gain_r07_input_run as scorer
from experiments.pamf_lora_main.dura_real_gain_mirror_warm import (
    EDIT_LIMIT,
    MirrorWarmRecovery,
    circular_coefficients,
    mirror,
    solve_mirror_pairs,
)
from experiments.pamf_restoration.models import complex_iq, pair


def test_joint_mirror_inverse_matches_direct_augmented_normal_equations():
    torch.manual_seed(63)
    raw, kernel, main, image = torch.randn(4, 3, 32, dtype=torch.complex128)
    a, b = circular_coefficients(kernel[:, :7], main + 2., image * .4, 32)
    ab = torch.stack((a, b), dim=-1)
    block = torch.stack((ab, mirror(ab.transpose(-1, -2)).transpose(-1, -2).flip(-1).conj()), dim=-2)
    r = torch.fft.fft(raw, norm='ortho')
    ridge = .1 + .25 * (r.abs().square() + mirror(r.abs().square()))
    rhs = torch.stack((r, mirror(r).conj()), dim=-1)
    matrix = block.mH @ block + ridge[:, :, None, None] * torch.eye(2, dtype=block.dtype)
    expected = torch.linalg.solve(matrix, (block.mH @ rhs.unsqueeze(-1))).squeeze(-1)
    result = solve_mirror_pairs(r, a, b, ridge)
    torch.testing.assert_close(result, expected[..., 0])
    torch.testing.assert_close(mirror(result).conj(), expected[..., 1])


def test_circular_main_and_image_predict_time_domain_iq():
    torch.manual_seed(42)
    x = torch.randn(2, 256, dtype=torch.complex64)
    kernel = torch.randn(2, 9, dtype=x.dtype)
    main = torch.tensor([1.1 - .3j, .85 + .1j])[:, None]
    image = torch.tensor([.25 + .2j, -.125j])[:, None]
    filtered = torch.fft.ifft(torch.fft.fft(x) * torch.fft.fft(kernel, n=256))
    predicted = main * filtered + image * filtered.conj()
    a, b = circular_coefficients(kernel, main, image, 256)
    xf = torch.fft.fft(x, norm='ortho')
    spectrum = a * xf + b * mirror(xf).conj()
    torch.testing.assert_close(torch.fft.ifft(spectrum, norm='ortho'), predicted, rtol=2e-5, atol=2e-6)


def test_trainable_mirror_warm_start_is_bounded_and_uses_original_grid():
    torch.manual_seed(82)
    model = MirrorWarmRecovery(torch.nn.Identity(), 'posterior')
    x, y, local = torch.randn(3, 2, 256, dtype=torch.complex64)
    kernel, main, image = torch.randn(3, 2, 256, dtype=x.dtype)
    action = Action(.2 * kernel[:, :9], main + 1., .2 * image)
    value, _ = model.condition_coarse(y, pair(x), local, action, torch.ones(2, 1, 1),
                                      trace=True, sigma=torch.tensor([.002, .014]))
    refined = complex_iq(value)
    assert refined.shape == x.shape and refined.isfinite().all()
    assert ((refined - x).norm(dim=-1) <= EDIT_LIMIT * x.norm(dim=-1) + 1e-6).all()
    refined.abs().mean().backward()
    gradient = model.spectral_gain[-1].bias.grad
    assert torch.isfinite(gradient).all() and gradient.abs().min() > 0


def test_custom_view_is_part_of_the_freeze_and_scoring_contract(tmp_path, monkeypatch):
    views = ('clean', 'practical_low_suburban')
    receivers = {'lora': 'b210_2', 'wisig': 'index-2'}
    count, seed = 6, 76
    policy = dict(receivers=receivers, counts=dict.fromkeys(receivers, count),
                  seeds=dict.fromkeys(receivers, seed), views=views)
    labels = np.arange(count, dtype=np.int16)
    outputs = {}
    for view in views:
        outputs[view] = outputs['anchor_'+view] = labels
        outputs['dose_'+view] = np.zeros(count, dtype=np.float32)
    for dataset, receiver in receivers.items():
        root = tmp_path / dataset
        root.mkdir()
        write(root/'panel.json', dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=receiver,
                                     count=count, seed=seed, historic_exposure=True))
        screen.write_predictions(root, dataset, receiver, count, outputs, views=views)

    def read_synthetic_truth(args, panel, candidate, *, additional, summarize, views):
        assert tuple(candidate) == views and tuple(additional['original_anchor']) == views
        return summarize('lora', dict(candidate=candidate, dura=candidate, real_gain=candidate),
                         labels, seed=panel['seed'], receiver=panel['receiver'])

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr(score, 'score_lora', read_synthetic_truth)
    args = SimpleNamespace(dataset='lora', screen=tmp_path/'lora', other_screen=tmp_path/'wisig',
                           output=tmp_path/'score.json')
    scorer.score(args, policy=policy, extra=())
    result = read(args.output)
    assert result['views'] == list(views) and result['low_suburban_pairs']['dura']['net'] == 0
