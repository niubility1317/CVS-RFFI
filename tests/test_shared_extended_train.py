from experiments.pamf_lora_main import shared_distilled_train as initial
from experiments.pamf_lora_main import shared_extended_train as extended
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_extended_formal as formal
from experiments.pamf_lora_main import shared_distilled_formal as prior_formal
from experiments.pamf_lora_main import shared_extended_latency as latency
from experiments.pamf_lora_main import shared_scratch_formal as scratch_formal
from experiments.pamf_lora_main import shared_scratch_formal_score as scorer
from experiments.pamf_lora_main import shared_extended_report as report
import pytest


def test_extended_settings_restore_existing_training_contract():
    before = initial.RUN, initial.SEED, initial.STEPS, source.BATCH
    with extended.training_settings():
        assert (initial.RUN, initial.SEED, initial.STEPS) == (extended.RUN, extended.SEED, 36000)
        assert source.BATCH == {'lora': 4, 'wisig': 16}
    assert (initial.RUN, initial.SEED, initial.STEPS, source.BATCH) == before


def test_formal_uses_both_extended_checkpoints_and_restores_scope(tmp_path):
    before = prior_formal.RUN, prior_formal.candidate, source.RUN, scratch_formal.RUN
    with formal.scope():
        assert prior_formal.checkpoint_folder(tmp_path, 'lora') == tmp_path/'runs'/extended.RUN/'lora'
        assert prior_formal.checkpoint_folder(tmp_path, 'wisig') == tmp_path/'runs'/extended.RUN/'wisig'
        assert prior_formal.candidate is extended
        assert source.RUN == extended.RUN and scratch_formal.RUN == formal.RUN
    assert (prior_formal.RUN, prior_formal.candidate, source.RUN, scratch_formal.RUN) == before


def test_formal_rejects_short_budget_checkpoint(tmp_path, monkeypatch):
    proof = {'status': 'SOURCE_FROZEN', 'dataset': 'lora', 'seed': extended.SEED, 'steps': 10000,
             'initialization': 'random_restorer_no_restoration_checkpoint', 'TX_reads': 0,
             'V_reads': 0, 'target_reads': 0}
    monkeypatch.setattr(prior_formal, 'read', lambda _: proof)
    monkeypatch.setattr(prior_formal.torch, 'load', lambda *a, **k: {'proof': proof})
    with formal.scope(), pytest.raises(ValueError, match='fixed source-only'):
        prior_formal.load_candidate(tmp_path, 'lora')


def test_latency_scope_uses_extended_formal_and_restores():
    old = latency.previous.RUN, latency.previous.candidate, latency.previous.base.candidate
    with latency.scope():
        assert latency.previous.RUN == latency.RUN
        assert latency.previous.candidate is extended
        assert latency.previous.base.candidate is extended
        assert latency.previous.formal.RUN == formal.RUN
    assert (latency.previous.RUN, latency.previous.candidate, latency.previous.base.candidate) == old


def test_independent_score_identifies_extended_candidate(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    old = scorer.scoring.formal.PARENT
    monkeypatch.setattr(scorer.scoring, 'score_lora', lambda **_: scorer.scoring.formal.PARENT)
    with formal.scope():
        assert scorer.score('lora') == extended.RUN
    assert scorer.scoring.formal.PARENT == old


def test_report_requires_extended_training_and_identifies_both_weights(tmp_path, monkeypatch):
    proofs = {}
    for dataset, batch in extended.BATCH.items():
        proofs[dataset] = dict(status='SOURCE_FROZEN', dataset=dataset, seed=extended.SEED,
                               steps=extended.STEPS, batch=batch, source_u_exposures=extended.STEPS*batch,
                               initialization='random_restorer_no_restoration_checkpoint', TX_reads=0,
                               V_reads=0, target_reads=0, teacher='F', restoration_teacher='G', seconds=1,
                               peak_cuda_bytes=1, parameters=1, pseudo_accepted=0, margin_accepted=0)
    captured = {}
    monkeypatch.setattr(report.report, 'render', lambda scores, output, **kw: captured.update(kw))
    report.render({}, proofs, tmp_path)
    assert captured['candidate'] == extended.RUN
    assert f'runs/{extended.RUN}/lora/model.pt' in '\n'.join(captured['method_lines'])
    assert f'runs/{extended.RUN}/wisig/model.pt' in '\n'.join(captured['method_lines'])
    proofs['lora']['steps'] = 10000
    with pytest.raises(ValueError, match='mismatched lora'):
        report.render({}, proofs, tmp_path)
