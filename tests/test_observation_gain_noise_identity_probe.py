import json
from pathlib import Path
import torch
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import OVERLAP_NOISE_RUN, TRIALS, recipe_for


def test_known_noise_intervention_is_transient_and_reaches_both_stages():
    torch.set_num_threads(2)
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    model=ObservationGainRestorer(recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])['model']).eval()
    for length in (256,8192):
        raw=torch.randn(2,length,dtype=torch.complex64);noise=.2*torch.randn_like(raw)
        with torch.no_grad():
            before=model(raw); known=model._restore(raw,known_noise=noise); after=model(raw)
        assert known.restored.shape==raw.shape and known.restored.isfinite().all()
        for stage in known.stages:
            torch.testing.assert_close(stage.noise,noise,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(before,after)
