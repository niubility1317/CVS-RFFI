import torch

from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer, rms
from experiments.pamf_lora_main.observation_gain_clean_source import TRIALS, LOCAL_STRUCTURE_RUN, original, read, recipe_for
from experiments.pamf_lora_main.observation_gain_local_coupling_probe import MODES, coupling_readouts, without_stage_gain


@torch.no_grad()
def test_one_stage_gain_intervention_and_equal_edit_on_both_native_lengths():
    torch.set_num_threads(2)
    torch.manual_seed(941)
    recipe = recipe_for(read(original.RECIPE), TRIALS[LOCAL_STRUCTURE_RUN]['local025'])
    model = ObservationGainRestorer(recipe['model']).eval()
    model.stage.direction.bias.copy_(torch.tensor([.15, -.1]))
    for length in (256, 8192):
        raw = torch.randn(2, length, dtype=torch.complex64)
        baseline = model._restore(raw, capture=True)
        first = without_stage_gain(model, raw, 0)
        second = without_stage_gain(model, raw, 1)
        torch.testing.assert_close(second.stages[0].trajectory[2], baseline.stages[0].trajectory[2])
        torch.testing.assert_close(first.stages[0].noise, torch.zeros_like(first.stages[0].noise))
        torch.testing.assert_close(second.stages[1].noise, torch.zeros_like(second.stages[1].noise))
        assert not torch.allclose(first.stages[1].trajectory[0], baseline.stages[1].trajectory[0])
        assert not torch.allclose(second.restored, baseline.restored)
        waves, transport, traces = coupling_readouts(model, raw)
        assert len(waves) == len(MODES) and all(wave.shape == raw.shape for wave in waves)
        assert transport.shape == (2, 2, 4) and traces.shape == (4, 2, 2, 5)
        torch.testing.assert_close(waves[0], baseline.restored)
        torch.testing.assert_close(rms(waves[-2] - raw), rms(waves[-1] - raw), atol=1e-6, rtol=1e-4)
