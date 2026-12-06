from unittest.mock import patch

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as oracle
from test_observation_gain_precision_gain import recipe
from test_observation_gain_prior_action_probe import SourceAction


@pytest.mark.parametrize("length", (256, 8192))
def test_aligned_action_preserves_reprojection_and_real_adjoint(length):
    torch.manual_seed(137)
    source, v, y = (torch.randn(3, length, dtype=torch.complex128) for _ in range(3))
    phase = torch.tensor([.44, -.5, .8], dtype=torch.float64)
    alpha = torch.polar(torch.tensor([.3, 1.8, 3.], dtype=torch.float64), phase)[:, None]
    true = SourceAction()
    mapped = oracle.receiving_coordinates(source, source * alpha, true)
    torch.testing.assert_close(mapped.factor, alpha)
    torch.testing.assert_close(mapped.apply(source * alpha), true.apply(source))
    torch.testing.assert_close(gain.packet_inner(mapped.apply(v), y).real,
                               gain.packet_inner(v, mapped.adjoint(y)).real)


def test_only_second_stage_factorial_inputs_change():
    torch.manual_seed(137)
    model = gain.ObservationGainRestorer(recipe("directional")["model"]).eval()
    exact = SourceAction()
    clean = .023 * torch.randn(2, 256, dtype=torch.complex64)
    noisy = exact.apply(clean) + .009 * torch.randn_like(clean)
    noiseless = exact.apply(clean)
    ref = oracle.PriorReference(clean, exact)
    with torch.no_grad():
        model.phase[-1].bias[0] = .2
        model.stage.direction.bias.fill_(.2)
        earlier, _ = oracle.prior_action_readouts(model, noisy, noiseless, ref)
        with patch.object(gain, "proximal", wraps=gain.proximal) as calls:
            waves, metrics = oracle.action_gauge_readouts(model, noisy, noiseless, ref)
    now = dict(zip(oracle.ACTION_GAUGE_MODES, waves, strict=True))
    fixed = dict(zip(oracle.PRIOR_ACTION_MODES, earlier, strict=True))
    for key in ("raw", "learned", "off"):
        torch.testing.assert_close(now[key], fixed[key], rtol=0, atol=0)
    torch.testing.assert_close(now["native_action"], fixed["exact_action"], rtol=0, atol=0)
    assert calls.call_count == 9 and max(metrics["aligned_canonical_error"]) < 3e-7
    off, native, aligned, noise, native_both, aligned_both = [call.args for call in calls.call_args_list[3:]]
    assert native[1] is aligned[1] is off[1]
    torch.testing.assert_close(noise[1], noiseless / gain.rms(noisy), rtol=0, atol=0)
    assert noise[1] is native_both[1] is aligned_both[1]
    assert native[2] is native_both[2] is exact
    assert aligned[2] is aligned_both[2] and isinstance(aligned[2], oracle.RephasedSourceAction)
    assert noise[2] is off[2]
    for call in (native, aligned, noise, native_both, aligned_both):
        assert call[0] is off[0] and call[-1] is off[-1] and call[3:5] == (.7, 4)
