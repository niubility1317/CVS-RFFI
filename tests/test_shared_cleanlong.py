from experiments.pamf_lora_main import shared_cleanlong_run as run
from experiments.pamf_lora_main import shared_cleanlong_target as pilot
from experiments.pamf_lora_main import shared_fullfusion_target as full


def test_worker_uses_fixed_long_budget_and_restores_globals(monkeypatch):
    old_steps, old_type = run.base.STEPS, run.base.SharedPhysicalSolveGain
    calls = []
    monkeypatch.setattr(run, 'read', lambda _: {})
    monkeypatch.setattr(run.base, 'fit', lambda rt, dataset, **kw: calls.append((run.base.STEPS, dataset, kw)))
    run.worker('ignored', 'lora')
    assert calls[0][0] == 2000 and calls[0][1] == 'lora'
    assert calls[0][2]['clean_teacher_weight'] == 1.
    assert (run.base.STEPS, run.base.SharedPhysicalSolveGain) == (old_steps, old_type)


def test_target_binds_exact_long_checkpoint():
    with pilot.target_scope():
        assert full.PARENT == run.RUN and full.candidate is run
        assert full.candidate.STEPS == 2000 and full.candidate.TRAIN_ACTION
