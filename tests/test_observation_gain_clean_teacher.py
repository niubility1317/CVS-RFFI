import pytest
import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import (
    LOCAL_STRUCTURE_RUN, TEACHER_RUN, TRIALS, original, read, recipe_for,
)
from experiments.pamf_lora_main.observation_gain_train import clean_teacher_loss, fit, objective


def test_teacher_masks_only_low_confidence_packets_and_keeps_view_order():
    probabilities = torch.tensor([[.97, .03], [.8, .2], [.03, .97]])
    logits = torch.zeros(6, 2, requires_grad=True)
    loss = clean_teacher_loss(lambda _: logits, torch.zeros(6, 256), probabilities)
    loss.backward()
    assert (logits.grad[:2, 0] < 0).all()
    assert (logits.grad[-2:, 1] < 0).all()
    assert (logits.grad[2:4] == 0).all()


def make_source_pair(size):
    clean = torch.randn(4, size, dtype=torch.complex64)
    noise = .1 * torch.randn(4, 2, size, dtype=torch.complex64)
    return dict(clean=clean, reference=clean, signal=clean, observed=clean[:, None] + noise,
                noise=noise, causal=torch.tensor([True, False, True, False]))


def toy_reader(iq):
    term = iq.real.mean(-1)
    return torch.stack((term + 4., term.neg()), dim=-1)


def test_guided_loss_is_additive_on_the_same_native_iq_path():
    torch.set_num_threads(2)
    cfg = read(original.RECIPE)
    base = recipe_for(cfg, TRIALS[LOCAL_STRUCTURE_RUN]['local025'])
    trial = recipe_for(cfg, TRIALS[TEACHER_RUN]['teacher025'])
    assert trial['model'] == base['model'] and trial['optimizer'] == base['optimizer']
    assert {k: v for k, v in trial['loss'].items() if k != 'clean_teacher'} == base['loss']
    model = ObservationGainRestorer(base['model']).eval()
    for length in (256, 8192):
        data = make_source_pair(length)
        data['clean_teacher_probabilities'] = toy_reader(data['clean']).softmax(-1)
        old, _ = objective(model, data, base['loss'])
        new, costs = objective(model, data, trial['loss'], reader=toy_reader)
        torch.testing.assert_close(new - old, .25 * costs['clean_teacher'], atol=1e-5, rtol=1e-5)


def test_streamed_teacher_caches_clean_and_counts_paired_views():
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    cfg = recipe_for(read(original.RECIPE), TRIALS[TEACHER_RUN]['teacher100'])
    cfg['optimizer'].update(steps=1, effective_batch=2)
    for length in (256, 8192):
        sizes = []

        def reader(iq):
            sizes.append((len(iq), iq.requires_grad))
            return toy_reader(iq)

        _, evidence = fit('observation', cfg, make_source_pair(length), 1, 1, 17, reader=reader)
        assert sizes == [(1, False)] * 4 + [(2, True)] * 2
        assert evidence['teacher_clean_forward_packets'] == 4
        assert evidence['teacher_restored_forward_packets'] == 4
        assert evidence['teacher_qualified_noisy_exposures'] == 4
        assert evidence['teacher_qualified_distinct_packets'] == 2
