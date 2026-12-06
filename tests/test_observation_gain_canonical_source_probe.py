import json
from pathlib import Path
import pytest
import torch
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import OVERLAP_NOISE_RUN,TRIALS,recipe_for
from experiments.pamf_lora_main import observation_gain_canonical_source_probe as probe


def test_source_coordinate_readouts_preserve_original_forward_both_lengths():
    torch.set_num_threads(2)
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    model=ObservationGainRestorer(recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])['model']).eval()
    for length in (256,8192):
        x=torch.randn(2,length,dtype=torch.complex64)
        with torch.no_grad():
            original=model(x);timed,canonical,estimated=probe.coordinate_readouts(model,x);after=model(x)
        assert all(w.shape==x.shape and w.isfinite().all() for w in (timed,canonical,estimated))
        torch.testing.assert_close(timed,original)
        torch.testing.assert_close(after,original)


def test_source_truth_scoring_requires_all_predictions_frozen(monkeypatch):
    import experiments.pamf_lora_main.unified_inherited_v_truth as truth_module
    called=[]
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    monkeypatch.setattr(probe,'spec',lambda runtime: ({},Path('.'),Path('.'),{},Path('.'),{}))
    monkeypatch.setattr(probe,'read',lambda path: {'status':'RUNNING'})
    monkeypatch.setattr(truth_module,'source_truth',lambda *args: called.append(True))
    with pytest.raises(ValueError,match='frozen source predictions'):
        probe.score(Path('unused'))
    assert not called
