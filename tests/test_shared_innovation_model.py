import pytest
import torch
import json

from experiments.pamf_lora_main.shared_innovation_model import RealInnovation, SharedInnovationDura
from experiments.pamf_lora_main import shared_innovation_train as training
from experiments.pamf_lora_main import shared_distilled_train as previous
from experiments.pamf_lora_main import shared_distilled_formal as prior_formal
from experiments.pamf_lora_main import shared_innovation_formal as formal
from experiments.pamf_lora_main import shared_innovation_latency as latency
from experiments.pamf_lora_main import shared_innovation_report as report
from experiments.pamf_lora_main import shared_scratch_formal_score as scorer


@pytest.mark.parametrize('length', [256, 8192])
def test_innovation_is_real_bounded_dc_free_and_rotation_equivariant(length):
    torch.manual_seed(7)
    model = RealInnovation()
    with torch.no_grad():
        model.gain[-1].bias.fill_(.7)
    observed = torch.randn(2, length, dtype=torch.complex64)
    estimate = torch.randn(2, length, dtype=torch.complex64)
    correction = model(observed, estimate)
    block = min(length, 1024)
    out = torch.fft.fft(correction.unflatten(-1, (-1, block)), norm='ortho')
    delta = torch.fft.fft((observed-estimate).unflatten(-1, (-1, block)), norm='ortho')
    ratio = out/(delta+1e-12)
    assert out[..., 0].abs().max() < 2e-5
    assert ratio[..., 1:].imag.abs().max() < 2e-4
    assert ratio[..., 1:].real.abs().max() <= .5001
    rotate = torch.polar(torch.tensor(1.), torch.tensor(.83))
    torch.testing.assert_close(model(rotate*observed, rotate*estimate), rotate*correction, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(model(observed, observed), torch.zeros_like(observed), atol=1e-6, rtol=0)


def test_initial_gain_is_identity_and_receives_gradient():
    torch.manual_seed(11)
    model = RealInnovation()
    observed = torch.randn(2, 256, dtype=torch.complex64)
    estimate = torch.randn(2, 256, dtype=torch.complex64)
    correction = model(observed, estimate)
    assert torch.count_nonzero(correction) == 0
    correction.real[:, 0].sum().backward()
    assert model.gain[-1].weight.grad.abs().sum() > 0


def test_training_scope_uses_innovation_model_and_restores_previous_settings():
    before = previous.RUN, previous.SEED, previous.STEPS, previous.ScratchRelaxedDuraRealGain, previous.base.BATCH
    with training.training_settings():
        assert previous.RUN == training.RUN and previous.SEED == training.SEED and previous.STEPS == 10000
        assert previous.ScratchRelaxedDuraRealGain is training.SharedInnovationDura
        assert previous.base.BATCH == {'lora': 2, 'wisig': 16}
    assert (previous.RUN, previous.SEED, previous.STEPS, previous.ScratchRelaxedDuraRealGain, previous.base.BATCH) == before


def test_complete_unrolled_model_returns_finite_packet():
    model = SharedInnovationDura().eval()
    with torch.no_grad():
        output = model(torch.randn(1, 256, dtype=torch.complex64))
    assert output.shape == (1, 256) and torch.isfinite(output).all()


def test_formal_loads_only_the_innovation_checkpoint_and_restores_state(tmp_path, monkeypatch):
    folder = tmp_path/'runs'/training.RUN/'lora'
    folder.mkdir(parents=True)
    proof = dict(status='SOURCE_FROZEN', dataset='lora', seed=training.SEED, steps=training.STEPS,
                 architecture='SharedInnovationDura', initialization='random_restorer_no_restoration_checkpoint',
                 TX_reads=0, V_reads=0, target_reads=0)
    (folder/'fit.json').write_text(json.dumps(proof), encoding='utf-8')
    torch.save({'proof': proof, 'model': SharedInnovationDura().state_dict()}, folder/'model.pt')
    monkeypatch.setattr(prior_formal, 'DEVICE', 'cpu')
    old = prior_formal.ScratchRelaxedDuraRealGain, prior_formal.candidate, formal.base.load_candidate
    with formal.scope():
        assert isinstance(formal.base.load_candidate(tmp_path, 'lora'), SharedInnovationDura)
        assert formal.checkpoint_folder(tmp_path, 'wisig') == tmp_path/'runs'/training.RUN/'wisig'
    assert (prior_formal.ScratchRelaxedDuraRealGain, prior_formal.candidate, formal.base.load_candidate) == old
    proof['architecture'] = 'ScratchRelaxedDuraRealGain'
    (folder/'fit.json').write_text(json.dumps(proof), encoding='utf-8')
    with formal.scope(), pytest.raises(ValueError, match='innovation architecture'):
        formal.base.load_candidate(tmp_path, 'lora')


def test_latency_and_score_scopes_keep_innovation_identity(monkeypatch):
    old = latency.previous.formal, latency.previous.base.formal, scorer.scoring.formal.PARENT
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setattr(scorer.scoring, 'score_lora', lambda **_: scorer.scoring.formal.PARENT)
    with latency.scope():
        assert latency.previous.formal is formal
        assert latency.previous.base.formal is formal
        with formal.scope():
            assert formal.base.load_candidate is formal.load_candidate
        assert scorer.score('lora') == training.RUN
    assert (latency.previous.formal, latency.previous.base.formal, scorer.scoring.formal.PARENT) == old


def test_report_checks_innovation_identity_and_discloses_real_gain(tmp_path, monkeypatch):
    proofs = {}
    for dataset, batch in training.BATCH.items():
        proofs[dataset] = dict(status='SOURCE_FROZEN', dataset=dataset, seed=training.SEED,
                               steps=training.STEPS, batch=batch, source_u_exposures=training.STEPS*batch,
                               architecture='SharedInnovationDura', initialization='random_restorer_no_restoration_checkpoint',
                               TX_reads=0, V_reads=0, target_reads=0, teacher='F', restoration_teacher='G', seconds=1,
                               peak_cuda_bytes=1, parameters=1, pseudo_accepted=0, margin_accepted=0)
    captured = {}
    monkeypatch.setattr(report.previous.report, 'render', lambda scores, output, **kw: captured.update(kw))
    report.render({}, proofs, tmp_path)
    assert captured['candidate'] == training.RUN
    assert '逐频差值' in '\n'.join(captured['method_lines'])
    proofs['lora']['architecture'] = 'ScratchRelaxedDuraRealGain'
    with pytest.raises(ValueError, match='innovation source proofs'):
        report.render({}, proofs, tmp_path)
