import json

import pytest
import torch

from experiments.pamf_lora_main import shared_distilled_formal as previous
from experiments.pamf_lora_main import shared_r17_pair_formal as formal
from experiments.pamf_lora_main import shared_r17_pair_latency as latency
from experiments.pamf_lora_main import shared_r17_pair_score_dispatch as scoring
from experiments.pamf_lora_main import shared_r17_pair_report as report
from experiments.pamf_lora_main import shared_scratch_formal_score as score_core


@pytest.mark.parametrize('variant', ['extended', 'innovation'])
def test_pair_strictly_loads_each_dataset_teacher_and_model(tmp_path, monkeypatch, variant):
    config = formal.VARIANTS[variant]
    model = config['model']()
    for dataset in ('lora', 'wisig'):
        run = config['candidate'].RUN if dataset == 'lora' else config['wisig']
        folder = tmp_path/'runs'/run/dataset
        folder.mkdir(parents=True)
        proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=config['candidate'].SEED,
                     steps=config['candidate'].STEPS, architecture=config['model'].__name__,
                     restoration_teacher='LoRa native real gain' if dataset == 'lora' else 'WiSig source-selected R17',
                     initialization='random_restorer_no_restoration_checkpoint', TX_reads=0, V_reads=0, target_reads=0)
        (folder/'fit.json').write_text(json.dumps(proof), encoding='utf-8')
        torch.save({'proof': proof, 'model': model.state_dict()}, folder/'model.pt')
    monkeypatch.setattr(previous, 'DEVICE', 'cpu')
    before = previous.RUN, previous.WISIG_RUN, previous.candidate, previous.checkpoint_folder
    with formal.scope(variant):
        assert isinstance(formal.base.load_candidate(tmp_path, 'lora'), config['model'])
        assert isinstance(formal.base.load_candidate(tmp_path, 'wisig'), config['model'])
        assert formal.WISIG_RUN == config['wisig']
    assert (previous.RUN, previous.WISIG_RUN, previous.candidate, previous.checkpoint_folder) == before
    proof['restoration_teacher'] = 'WiSig fixed DURA v1'
    (tmp_path/'runs'/config['wisig']/'wisig'/'fit.json').write_text(json.dumps(proof), encoding='utf-8')
    with formal.scope(variant), pytest.raises(ValueError, match='source-qualified restoration teacher'):
        formal.base.load_candidate(tmp_path, 'wisig')


@pytest.mark.parametrize('variant', ['extended', 'innovation'])
def test_latency_and_truth_last_score_keep_pair_scope(monkeypatch, variant):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.delenv('SHARED_R17_PAIR_VARIANT', raising=False)
    monkeypatch.setattr(score_core.scoring, 'score_lora', lambda **_: score_core.scoring.formal.PARENT)
    before = latency.previous.formal, latency.previous.base.formal
    with latency.scope(variant):
        assert latency.previous.formal is formal and latency.previous.base.formal is formal
        with formal.scope():
            assert formal.base.load_candidate is formal.load_candidate
    assert (latency.previous.formal, latency.previous.base.formal) == before
    with scoring.scope(variant):
        assert score_core.score('lora') == formal.VARIANTS[variant]['candidate'].RUN


@pytest.mark.parametrize('variant', ['extended', 'innovation'])
def test_pair_report_discloses_separate_teacher_weights(tmp_path, monkeypatch, variant):
    config = formal.VARIANTS[variant]
    source = config['candidate']
    proofs = {}
    for dataset, batch in source.BATCH.items():
        proofs[dataset] = dict(status='SOURCE_FROZEN', dataset=dataset, seed=source.SEED, steps=source.STEPS,
                               batch=batch, source_u_exposures=source.STEPS*batch, architecture=config['model'].__name__,
                               restoration_teacher='LoRa native real gain' if dataset == 'lora' else 'WiSig source-selected R17',
                               initialization='random_restorer_no_restoration_checkpoint', TX_reads=0, V_reads=0,
                               target_reads=0, teacher='F', seconds=1, peak_cuda_bytes=1, parameters=1,
                               pseudo_accepted=0, margin_accepted=0)
    captured = {}
    monkeypatch.setattr(report.previous.report, 'render', lambda scores, output, **kw: captured.update(kw))
    report.render({}, proofs, tmp_path, variant=variant)
    method = '\n'.join(captured['method_lines'])
    assert captured['candidate'] == source.RUN
    assert f'runs/{source.RUN}/lora/model.pt' in method
    assert f'runs/{config["wisig"]}/wisig/model.pt' in method
    assert 'DURA v1 仅作为冻结评测对照' in method
    proofs['wisig']['restoration_teacher'] = 'WiSig fixed DURA v1'
    with pytest.raises(ValueError, match='source-qualified teacher'):
        report.render({}, proofs, tmp_path, variant=variant)
