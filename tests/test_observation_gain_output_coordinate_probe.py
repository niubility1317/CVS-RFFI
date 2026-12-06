import json
from pathlib import Path
import torch
from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
from experiments.pamf_lora_main.observation_gain_clean_source import OVERLAP_NOISE_RUN,TRIALS,recipe_for
from experiments.pamf_lora_main.observation_gain_output_coordinate_probe import coordinate_readouts


class IdentityAction:
    def apply(self,x):
        return x


def test_coordinate_readouts_share_final_state_and_leave_model_unchanged():
    torch.set_num_threads(2)
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    model=ObservationGainRestorer(recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])['model']).eval()
    for length in (256,8192):
        raw=torch.randn(2,length,dtype=torch.complex64)
        with torch.no_grad():
            before=model(raw); waves=coordinate_readouts(model,raw,IdentityAction());after=model(raw)
        assert set(waves)=={'trained_timing','canonical_state','estimated_action','known_action'}
        assert all(w.shape==raw.shape and w.isfinite().all() for w in waves.values())
        torch.testing.assert_close(waves['trained_timing'],before)
        torch.testing.assert_close(waves['known_action'],waves['canonical_state'])
        torch.testing.assert_close(after,before)
