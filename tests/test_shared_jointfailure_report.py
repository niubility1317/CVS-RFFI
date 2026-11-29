import csv

import numpy as np
import pytest

from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.shared_jointfailure_formal_score import verdict
from experiments.pamf_lora_main.shared_jointfailure_report import MODES, PARENT, render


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
