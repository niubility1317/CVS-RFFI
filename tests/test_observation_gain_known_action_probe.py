import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import OVERLAP_NOISE_RUN,TRIALS,recipe_for


class IdentityAction:
    def __init__(self):
        self.applies=0;self.adjoints=0;self.channel=SimpleNamespace(rotation=None)
    def apply(self,x):
        self.applies+=1;return x
    def adjoint(self,x):
        self.adjoints+=1;return x


def test_same_known_action_and_noise_reach_both_stages_transiently():
    torch.set_num_threads(2)
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    model=ObservationGainRestorer(recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])['model']).eval()
    for length in (256,8192):
        raw=torch.randn(2,length,dtype=torch.complex64);noise=.2*torch.randn_like(raw);action=IdentityAction()
        with torch.no_grad():
            before=model(raw)
            with patch.object(model,'receive_action',return_value=action):
                output=model._restore(raw,known_noise=noise)
            after=model(raw)
        assert action.applies>=2 and action.adjoints>=2
        for stage in output.stages:
            torch.testing.assert_close(stage.noise,noise,atol=1e-6,rtol=1e-5)
        assert output.restored.shape==raw.shape and output.restored.isfinite().all()
        torch.testing.assert_close(before,after)
