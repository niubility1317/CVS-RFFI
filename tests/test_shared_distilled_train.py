import torch

from experiments.pamf_lora_main import shared_distilled_train as train
from experiments.pamf_lora_main.shared_distilled_train import margin_retention


def test_margin_retention_uses_only_confident_clean_labels_with_agreeing_expert():
    clean = torch.tensor([[8., 0., 0.], [8., 0., 0.], [0., 0., 0.]])
    expert = torch.tensor([[4., 1., 0.], [0., 4., 0.], [4., 0., 0.]])
    student = torch.tensor([[1., 2., 0.], [0., 2., 0.], [0., 2., 0.]], requires_grad=True)
    loss, accepted = margin_retention(clean, expert, student)
    assert accepted == 1
    assert torch.allclose(loss, torch.tensor(4.))
    loss.backward()
    assert student.grad[0].abs().sum() > 0
    assert torch.equal(student.grad[1:], torch.zeros_like(student.grad[1:]))


def test_margin_retention_handles_no_accepted_labels_without_nan():
    clean = torch.zeros(2, 3)
    expert = torch.zeros(2, 3)
    student = torch.randn(2, 3, requires_grad=True)
    loss, accepted = margin_retention(clean, expert, student)
    assert accepted == 0
    assert torch.isfinite(loss) and loss == 0
    loss.backward()
    assert torch.equal(student.grad, torch.zeros_like(student.grad))


def test_wisig_loads_fixed_expert_before_source_archive(monkeypatch):
    from experiments.cric_dura_comparison import bootstrap
    calls = []
    monkeypatch.setattr(bootstrap, 'activate', lambda rt: calls.append('activate'))
    monkeypatch.setattr(bootstrap, 'numerical_policy', lambda: calls.append('policy'))
    monkeypatch.setattr(train, 'load_expert', lambda rt, ds: calls.append('expert') or 'expert')
    monkeypatch.setattr(train.base, 'source_data', lambda rt, ds: (calls.append('source') or 'source', [1]))
    monkeypatch.setattr(train, 'source_teacher', lambda rt, ds: calls.append('teacher') or 'teacher')
    assert train.setup_training({}, 'wisig') == ('source', [1], 'expert', 'teacher')
    assert calls.index('expert') < calls.index('source')


def test_formal_reads_distinct_training_roots_and_rejects_unknown_dataset(tmp_path):
    import pytest
    from experiments.pamf_lora_main.shared_distilled_formal import checkpoint_folder
    assert checkpoint_folder(tmp_path, 'lora') == tmp_path / 'runs' / train.RUN / 'lora'
    assert checkpoint_folder(tmp_path, 'wisig') == tmp_path / 'runs' / '20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02' / 'wisig'
    with pytest.raises(ValueError):
        checkpoint_folder(tmp_path, 'unexpected')


def test_latency_scope_uses_distilled_candidate_and_restores_original():
    from experiments.pamf_lora_main import shared_distilled_latency as latency
    from experiments.pamf_lora_main import shared_scratch_relaxed_latency as old
    previous = old.candidate
    with latency.scope():
        assert old.candidate.RUN == train.RUN
        assert old.formal.RUN == latency.formal.RUN
    assert old.candidate is previous
