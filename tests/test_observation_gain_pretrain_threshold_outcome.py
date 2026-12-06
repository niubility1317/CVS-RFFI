import copy
import json
from pathlib import Path
import torch
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import PRETRAIN_TIMING_RUN, TRIALS, recipe_for
from experiments.pamf_lora_main.observation_gain_pretrain_threshold_outcome import hard_timing_output


def test_fixed_threshold_override_matches_same_checkpoint_configuration_and_is_removed():
    torch.set_num_threads(2)
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    model=ObservationGainRestorer(recipe_for(cfg,TRIALS[PRETRAIN_TIMING_RUN]['pretrain_frozen'])['model']).eval()
    alt=copy.deepcopy(model)
    with torch.no_grad():
        model.timing.net[-1].weight.zero_();model.timing.net[-1].bias.fill_(1.2)
        alt.load_state_dict(model.state_dict());alt.config['timing_hard_threshold']=.75
        for length in (256,8192):
            x=torch.randn(2,length,dtype=torch.complex64)
            before=model(x); result=hard_timing_output(model,x,.75)
            torch.testing.assert_close(result,alt(x))
            torch.testing.assert_close(model(x),before)
            assert not model.timing._forward_hooks
