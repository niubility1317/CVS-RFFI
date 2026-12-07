from unittest.mock import patch

import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_joint_dose import config


def test_phase_aligned_target_and_operator_probes_share_one_training_coordinate():
    torch.manual_seed(181)
    control = config(source.CARRIED_NOISELESS_RUN, "carried_noiseless")
    trial = config(source.PHASE_ALIGNED_INVERSE_RUN, "phase_aligned")
    assert trial["optimizer"] == control["optimizer"]
    assert trial["model"] == {**control["model"], "raw_coordinate": False}
    assert trial["loss"] == {**control["loss"], "probe_native_coordinate": False}

    network = gain.ObservationGainRestorer(trial["model"])
    identical_network = gain.ObservationGainRestorer(control["model"])
    identical_network.load_state_dict(network.state_dict())
    clean = torch.randn(2, 256, dtype=torch.complex64)
    phase = torch.polar(torch.ones(2, 1), torch.tensor([[1.1], [-.65]]))
    reference = clean * phase
    probes = torch.randn_like(clean)
    signal = .93 * reference
    noise = .15 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=reference, signal=signal, noise=noise,
                 observed=signal[:, None] + noise, causal=torch.tensor([False, True]),
                 action_probe=probes, probe_forward_target=.93 * probes,
                 probe_adjoint_target=.93 * probes)
    with patch.object(network, "_restore", wraps=network._restore) as restore:
        loss, terms = objective(network, batch, trial["loss"])
        training = restore.call_args_list[0].kwargs
    torch.testing.assert_close(training["reference"], reference.repeat_interleave(2, dim=0))
    torch.testing.assert_close(training["action_probe"], probes.repeat_interleave(2, dim=0))
    assert training["probe_adjoint"] and "adjoint_action_probe" not in training
    assert torch.isfinite(loss) and torch.isfinite(terms["second_measurement"])
    torch.testing.assert_close(network(clean), identical_network(clean), rtol=0, atol=0)
