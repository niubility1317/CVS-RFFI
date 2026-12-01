from pathlib import Path

import pytest

from experiments.pamf_lora_main import unified_classwise_formal as method


def test_formal_jobs_cover_each_receiver_and_split_once():
    jobs = method.shards()
    lora = [rx for row in jobs.values() if row['dataset']=='lora' for rx in row['members']]
    wisig = [split for row in jobs.values() if row['dataset']=='wisig' for split in row['members']]
    assert tuple(lora)==method.rows.registered_receivers()
    assert len(lora)==len(set(lora))==15
    assert set(wisig)==set(method.formal.SPLITS)=={'cross_rx','cross_both'}
    assert len(wisig)==len(set(wisig))==2


def test_formal_scheduler_keeps_capacity_and_inflight_reservation():
    gpus = ['0, device-a, 16000', '3, device-b, 8191', '5, device-c, 8000',
            '7, device-d, 9000', '2, device-e, 15000']
    contexts = ['device-a, 20', 'device-a, 30', 'device-d, 40', 'device-d, 40']
    assert method.available_from_inventory(gpus,contexts,{2})==[7]
    assert method.available_from_inventory(gpus,contexts,{7})==[2]


def test_formal_runtime_rejects_a_different_source(monkeypatch):
    result = dict(run_id=method.RUN,run_root=str(Path('project')/'runs'/method.RUN),project='project',
                  source_run=method.RUN,source_steps=4800,code_commit='fixed-sha')
    monkeypatch.setattr(method,'read',lambda _:result)
    assert method.runtime_from(Path('runtime.json'))==result
    result['source_steps'] = 1200
    with pytest.raises(ValueError,match='exact source identity'):
        method.runtime_from(Path('runtime.json'))


def test_truth_side_process_requires_cpu_visibility(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','7')
    with pytest.raises(ValueError,match='independent CPU'):
        method.score_wisig(Path('runtime.json'))


def test_formal_state_publishes_complete_replacements(tmp_path, monkeypatch):
    path = tmp_path/'state.json'
    method.replace_state(path,{'status':'WAITING'})
    write = method.write

    def stage(destination, value, **kwargs):
        assert method.read(path)=={'status':'WAITING'}
        assert destination.parent==path.parent and destination!=path
        write(destination,value,**kwargs)

    monkeypatch.setattr(method,'write',stage)
    method.replace_state(path,{'status':'PREDICTING'})
    assert method.read(path)=={'status':'PREDICTING'}
    assert list(tmp_path.iterdir())==[path]


def test_larger_training_budget_requires_both_datasets_and_fixed_probes():
    jobs = method.jobs()
    assert list(jobs)[:2]==['fit_lora','fit_wisig']
    assert method.PROBE_STEPS==(1200,2400,3600,4800)
    for dataset in ('lora','wisig'):
        proof = method.training_proof(dataset,commit='fixed')
        assert proof['steps']==4800 and proof['source_probe_checkpoint_selection'] is False
