"""Training equivalence, source isolation and frozen teacher caching for STAR."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import native_iq_train as train, native_iq_models as models
from experiments.pamf_lora_main import star_b_iq8192_fast as fast
from experiments.star_pamf_practical import training as star
from experiments.star_pamf_practical.complexcnn import ComplexConv
from experiments.star_pamf_practical.model import Domain_Classifier, Extractor
from experiments.star_pamf_practical.view_bn import encode_view


def test_packed_complex_convolution_respects_bias_and_tied_gradients():
    torch.manual_seed(2702)
    conv = ComplexConv(3, 4, 3).double()
    x = torch.randn(3, 6, 301, dtype=torch.double, requires_grad=True)
    actual, expected = fast.complex_conv(conv, x), conv(x)
    torch.testing.assert_close(actual, expected)
    cotangent = torch.randn_like(actual)
    inputs = (x, *conv.parameters())
    for left, right in zip(torch.autograd.grad(actual, inputs, cotangent),
                           torch.autograd.grad(expected, inputs, cotangent)):
        torch.testing.assert_close(left, right)
    y = torch.tensor([[[1., 1., -1., 3., 9.]]], requires_grad=True)
    fast.pair_max(y).sum().backward()
    torch.testing.assert_close(y.grad, torch.tensor([[[1., 0., 0., 1., 0.]]]))


def test_replay_preserves_two_bn_banks_and_evaluation():
    torch.set_num_threads(2)
    torch.manual_seed(111)
    model = Extractor().eval()
    x = torch.randn(3, 2, 2048)
    with torch.no_grad():
        model(x)
    ref, candidate = deepcopy(model).train(), deepcopy(model).train()
    def update(net, encode):
        a = encode(net, x, 'clean')
        b = encode(net, x + 2, 'sg')
        (a.square().mean() + b.square().mean()).backward()
        return a, b

    actual = update(candidate, fast.fast_view)
    expected = update(ref, encode_view)
    torch.testing.assert_close(actual, expected, rtol=5e-4, atol=5e-5)
    for key, buf in candidate.named_buffers():
        torch.testing.assert_close(buf, ref.get_buffer(key), rtol=1e-4, atol=2e-5)
    for param in candidate.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    candidate.eval()
    torch.testing.assert_close(fast.fast_view(candidate, x, 'clean'),
                               encode_view(candidate, x, 'clean'), rtol=0, atol=0)


def test_frozen_cache_matches_online_teacher_for_permuted_u():
    torch.set_num_threads(2)
    torch.manual_seed(101)
    model = star.new_model('cpu', 10).eval()
    x = torch.randn(5, 2, 256)
    with torch.no_grad():
        star.forward(model, x)
    with patch.object(train, 'sample_iq', side_effect=lambda data, ids, method, device: data[ids]):
        with pytest.raises(ValueError):
            train._star_teacher_cache(model, x, 1.5, 'cpu', 3)
        teacher = deepcopy(model).requires_grad_(False)
        cache = train._star_teacher_cache(teacher, x, 1.5, 'cpu', 3)
    ids = np.array([4, 0, 3])
    prob = (star.forward(teacher, x[ids])[1] / 1.5).softmax(1)
    torch.testing.assert_close(cache[ids], prob)
    config = replace(star.RECIPE, pseudo_threshold=0.)
    labeled = (x[:2], x[1:3], torch.tensor([0, 1]))
    unlabeled = (x[ids], x[ids] * .8, torch.tensor([0, 1, 2]))
    domain = Domain_Classifier(5)
    torch.manual_seed(20)
    online = star.objective(model, domain, labeled, unlabeled, teacher, 1.5, 100, config)
    torch.manual_seed(20)
    cached = star.objective(model, domain, labeled, unlabeled, None, 1.5, 100, config,
                            teacher_prob=cache[ids])
    torch.testing.assert_close(online, cached)


@pytest.mark.parametrize('pool', [False, True])
def test_fast_recipe_and_held_out_receiver_boundary(pool):
    attrs = [(fast.runner, ('job_config', 'smoke', 'METHOD', 'RUN')),
             (models, ('input_for', 'build')), (train, ('iq_tensor',)),
             (star, ('encode_view', 'encode_iq', 'objective', 'RECIPE'))]
    runtime = {k: k for k in ('run_id', 'run_root', 'source_root', 'target_root', 'satellite_root',
                               'u_satellite_root', 'code_commit', 'ibrff_model_root', 'sdg_model_root')}
    with ExitStack() as stack:
        for obj, names in attrs:
            for name in names:
                stack.enter_context(patch.object(obj, name, getattr(obj, name)))
        fast.configure(pool)
        runtime['run_id'] = fast.runner.RUN
        cfg = fast.runner.job_config(runtime, 'train')
        assert 'target_root' not in cfg
        assert not cfg['star_saved_tensor_cpu_offload'] and cfg['star_cache_frozen_u']
        assert star.RECIPE.epochs == 200 and star.RECIPE.pseudo_threshold == .95
        assert (star.RECIPE.frozen_teacher_epoch, star.RECIPE.labeled_ce_ramp_end,
                star.RECIPE.average_from) == (80, 110, 151)
        assert cfg['input_samples'] == 8192 and cfg['star_encoding_samples'] == 65536
        pred = fast.runner.job_config(runtime, 'predict')
        assert pred['target_root'] == 'target_root'
        for conf in (cfg, pred):
            layer = models.build('star_b', conf).encoder.flatten
            assert layer(torch.randn(1, 128, 253)).shape[-1] == (16384 if pool else 32384)


def test_score_follows_only_frozen_rows(tmp_path, monkeypatch):
    import json
    from experiments.pamf_lora_main import star_b_iq8192_e200_report as report

    (tmp_path / "multiple_receiver_test.zip").touch()
    calls = []
    states = {fast.RUN: iter(["RUNNING", "PREDICTIONS_FROZEN"]),
              fast.POOL_RUN: iter(["PREDICTIONS_FROZEN"])}
    for rid in states:
        submit = tmp_path / "local_artifacts" / rid / "release" / "submit.json"
        submit.parent.mkdir(parents=True)
        submit.write_text("{}")

    def status(_, path):
        return json.dumps({"status": next(states[path.parent.name])})

    monkeypatch.setattr(report, "remote_text", status)
    monkeypatch.setattr(report, "watch_score", lambda *args: calls.append(args[-1]))
    monkeypatch.setattr(report, "finish", lambda *args: calls.append(args[-1]))
    monkeypatch.setattr(report.time, "sleep", lambda _: None)
    monkeypatch.setattr(report.sys, "argv", [
        "watch", "--dataset", str(tmp_path), "--root", str(tmp_path), "--repo", str(tmp_path),
        "--ssh-config", "unused", "--variants", "dense-fast", "pool128-fast",
    ])
    report.main()
    assert calls == ["pool128-fast", fast.POOL_RUN, "dense-fast", fast.RUN]
