import json
from types import SimpleNamespace
import pytest

from experiments.pamf_lora_main import shared_jointfailure_score_dispatch as dispatch


def test_local_watcher_does_not_score_after_failed_predictions(tmp_path, monkeypatch):
    from experiments.pamf_lora_main import shared_jointfailure_formal_score as scorer
    def fake_run(*args, **kwargs):
        return SimpleNamespace(stdout=json.dumps({'status':'FAILED'}))
    monkeypatch.setattr(dispatch.subprocess, 'run', fake_run)
    monkeypatch.setattr(scorer, 'score_lora', lambda *a: pytest.fail('truth scorer must remain closed'))
    root = tmp_path/'local'
    with pytest.raises(RuntimeError):
        dispatch.watch_local(tmp_path/'ssh', '/remote/predictions', root, tmp_path/'truth', tmp_path/'exposure')
    assert json.loads((root/'state.json').read_text(encoding='utf-8'))['status'] == 'FAILED'


def test_remote_watcher_does_not_score_after_failed_predictions(tmp_path, monkeypatch):
    project = tmp_path/'project'
    prediction = project/'runs'/dispatch.PREDICTIONS
    prediction.mkdir(parents=True)
    (prediction/'state.json').write_text(json.dumps({'status':'FAILED'}), encoding='utf-8')
    root = tmp_path/'score'
    runtime = tmp_path/'runtime.json'
    runtime.write_text(json.dumps({'run_root':str(root), 'project':str(project)}), encoding='utf-8')
    monkeypatch.setattr(dispatch.subprocess, 'run', lambda *a, **k: pytest.fail('truth scorer must remain closed'))
    with pytest.raises(RuntimeError):
        dispatch.dispatch(runtime)
    assert json.loads((root/'state.json').read_text(encoding='utf-8'))['status'] == 'FAILED'
