from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as oracle
from test_observation_gain_precision_gain import recipe


class SourceAction:
    def apply(self, wave):
        return (.83 + .19j) * wave + .04 * wave.conj()

    def adjoint(self, wave):
        return (.83 - .19j) * wave + .04 * wave.conj()


@pytest.mark.parametrize("length", (256, 8192))
def test_prior_and_action_are_changed_only_in_the_same_second_equation(length):
    torch.manual_seed(136)
    model = gain.ObservationGainRestorer(recipe("directional")["model"]).eval()
    true = .023 * torch.randn(2, length, dtype=torch.complex64)
    action = SourceAction()
    noiseless = action.apply(true)
    raw = noiseless + .015 * torch.randn_like(true)
    with torch.no_grad():
        model.phase[-1].bias[0] = .15
        model.stage.prior.bias.fill_(.19)
        off = model._restore(raw, solve_gain_mode="off", capture=True)
        with patch.object(gain, "proximal", wraps=gain.proximal) as calls:
            waves, metrics = oracle.prior_action_readouts(model, raw, noiseless, oracle.PriorReference(true, action))
    assert len(waves) == len(oracle.PRIOR_ACTION_MODES) and calls.call_count == 8
    observed = dict(zip(oracle.PRIOR_ACTION_MODES, waves, strict=True))
    torch.testing.assert_close(observed["off"], off.restored, atol=0, rtol=0)
    torch.testing.assert_close(observed["stage1"], off.timing.apply(off.stages[0].trajectory[-1]), atol=1e-7, rtol=1e-5)
    assert max(metrics["native_canonical_action_error"]) < 3e-7
    assert all(metrics["prior_equal_edit_dose_match"])
    baseline, matched, partial, swapped, combined = [call.args for call in calls.call_args_list[3:]]
    for arm in (matched,partial,swapped,combined):
        assert arm[1] is baseline[1] and arm[-1] is baseline[-1]
        assert arm[3:5] == (.7, 4)
    assert matched[2] is partial[2] is baseline[2]
    assert swapped[0] is baseline[0] and swapped[2] is combined[2] is action
    assert combined[0] is partial[0]
    for a,b in zip(metrics["partial_unsolved_reference_gap"],metrics["prior_reference_gap"],strict=True):
        assert a == pytest.approx(.75*b,rel=1e-6)
