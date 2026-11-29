import csv

import numpy as np
import pytest

from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.shared_jointfailure_formal_score import verdict
from experiments.pamf_lora_main.shared_jointfailure_report import MODES, PARENT, render
from experiments.pamf_lora_main.shared_scratch_report import render as render_scratch


def completed_score(dataset):
    modes = MODES[dataset]
    labels = np.array([0, 1, 0, 1])
    predictions = np.broadcast_to(labels, (7, 5, 4)).copy()
    predictions[:, 0, 0] = 1
    predictions[:, -1, 1] = 0
    summary = summarize(predictions, labels, np.array(['a', 'a', 'b', 'b']),
                        np.array(['d1', 'd1', 'd2', 'd2']), modes, draws=10)
    summary['acceptance'] = verdict(summary, modes)
    return dict(status='ANALYZED', truth_last=True, dataset=dataset, modes=list(modes),
                target_feedback_to_weights=False, candidate=PARENT, prior_exposure='historically exposed', limitations=[],
                results={'all_registered': summary, 'development_excluded': summary})


def test_report_includes_paired_and_receiver_results(tmp_path, monkeypatch):
    monkeypatch.setattr('experiments.pamf_lora_main.shared_jointfailure_report.COUNTS', {'lora': 4, 'wisig': 4})
    out = tmp_path/'report'
    render({dataset: completed_score(dataset) for dataset in MODES}, out)
    with (out/'paired.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    row = next(r for r in rows if (r['dataset'], r['subset'], r['view'], r['control']) ==
               ('lora', 'all_registered', 'clean', 'direct'))
    assert (row['repaired'], row['harmed'], row['net'], float(row['difference_pp'])) == ('1', '1', '0', 0.0)
    assert len(rows) == 2 * 2 * 8 * 4
    with (out/'groups.csv').open(encoding='utf-8-sig', newline='') as handle:
        groups = list(csv.DictReader(handle))
    assert any((r['dataset'], r['dimension'], r['group']) == ('wisig', 'by_receiver', 'a') for r in groups)
    text = (out/'report.md').read_text(encoding='utf-8')
    assert 'practical_low_urban' in text and 'historically exposed' in text
    assert 'LoRa 发射机标签索引 0 至 9 对应实际发射机 31 至 40' in text
    assert 'WiSig 发射机标签索引 0 至 5 依次对应 TX 14-10、14-7、20-15、20-19、6-15、8-20' in text


def test_unfinished_score_refused_before_creating_report(tmp_path, monkeypatch):
    monkeypatch.setattr('experiments.pamf_lora_main.shared_jointfailure_report.COUNTS', {'lora': 4, 'wisig': 4})
    scores = {dataset: completed_score(dataset) for dataset in MODES}
    scores['wisig']['truth_last'] = False
    out = tmp_path/'report'
    with pytest.raises(ValueError, match='independent wisig formal score'):
        render(scores, out)
    assert not out.exists()


def test_wrong_candidate_or_incomplete_population_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr('experiments.pamf_lora_main.shared_jointfailure_report.COUNTS', {'lora': 4, 'wisig': 4})
    scores = {dataset: completed_score(dataset) for dataset in MODES}
    scores['lora']['candidate'] = 'other-candidate'
    with pytest.raises(ValueError, match='independent lora formal score'):
        render(scores, tmp_path/'wrong-candidate')
    scores['lora']['candidate'] = PARENT
    scores['wisig']['results']['all_registered']['overall']['count'] = 3
    with pytest.raises(ValueError, match='registered wisig sample coverage'):
        render(scores, tmp_path/'missing-samples')


def test_scratch_report_uses_its_own_candidate_and_training_proof(tmp_path, monkeypatch):
    monkeypatch.setattr('experiments.pamf_lora_main.shared_jointfailure_report.COUNTS', {'lora': 4, 'wisig': 4})
    candidate = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
    scores = {dataset: completed_score(dataset) for dataset in MODES}
    for value in scores.values():
        value['candidate'] = candidate
    proofs = {dataset: dict(status='SOURCE_FROZEN', dataset=dataset, seed=2026112967, steps=10000,
              initialization='random_restorer_no_restoration_checkpoint', TX_reads=0, V_reads=0, target_reads=0,
              seconds=123., peak_cuda_bytes=1024, parameters=2000, pseudo_accepted=7, source_u_exposures=8)
              for dataset in MODES}
    output = tmp_path/'scratch-report'
    render_scratch(scores, proofs, candidate, output)
    text = (output/'report.md').read_text(encoding='utf-8')
    assert candidate in text and '逐包学习 MAP 松弛权重' in text
    assert '待实测' in text and '7 / 8' in text
    assert '双专家均偏离' not in text
    assert (output/'groups.csv').is_file()
    latency = {dataset: dict(dataset=dataset, candidate=candidate, source_only=True, truth_read=False,
                             batch=1, samples=100, ms_mean=12.3456) for dataset in MODES}
    timed = tmp_path/'timed-report'
    render_scratch(scores, proofs, candidate, timed, latencies=latency)
    assert '12.346 ms' in (timed/'report.md').read_text(encoding='utf-8')
    latency['wisig']['truth_read'] = True
    with pytest.raises(ValueError, match='latency measurement'):
        render_scratch(scores, proofs, candidate, tmp_path/'invalid-latency', latencies=latency)


def test_scratch_report_rejects_incomplete_source_proof(tmp_path):
    with pytest.raises(ValueError, match='source training proof'):
        render_scratch({}, {'lora': {}, 'wisig': {}},
                       '20261129-phase1-shared-scratch-relaxed-s2026112967-r01', tmp_path/'missing')
    assert not (tmp_path/'missing').exists()


def test_distilled_report_records_both_teachers_and_rejects_wrong_training(tmp_path, monkeypatch):
    from experiments.pamf_lora_main.shared_distilled_report import render as render_distilled
    monkeypatch.setattr('experiments.pamf_lora_main.shared_jointfailure_report.COUNTS', {'lora': 4, 'wisig': 4})
    candidate = '20261129-phase1-shared-distill-relaxed-s2026112979-r01'
    scores = {dataset: completed_score(dataset) for dataset in MODES}
    for value in scores.values():
        value['candidate'] = candidate
    proofs = {dataset: dict(status='SOURCE_FROZEN', dataset=dataset, seed=2026112979, steps=10000,
              initialization='random_restorer_no_restoration_checkpoint', TX_reads=0, V_reads=0, target_reads=0,
              seconds=123., peak_cuda_bytes=1024, parameters=2000, pseudo_accepted=7, margin_accepted=6,
              source_u_exposures=8, teacher='teacher F', restoration_teacher='teacher G') for dataset in MODES}
    output = tmp_path/'distilled-report'
    render_distilled(scores, proofs, output)
    text = (output/'report.md').read_text(encoding='utf-8')
    assert 'teacher G' in text and 'teacher F' in text and '6 / 8' in text
    proofs['wisig']['TX_reads'] = 1
    with pytest.raises(ValueError, match='training proof'):
        render_distilled(scores, proofs, tmp_path/'invalid')
