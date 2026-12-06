from types import SimpleNamespace
import torch

from experiments.pamf_lora_main.observation_gain_hard_timing_probe import deployed_delay


class Model:
    def __init__(self, threshold):
        self.config = {"timing_hard_threshold": threshold}
    def timing(self, iq):
        return SimpleNamespace(gate=torch.tensor([[.49], [.5], [.8]]))


def test_deployed_delay_reports_actual_hard_gate_not_soft_probability():
    iq = torch.ones(3, 256, dtype=torch.complex64)
    torch.testing.assert_close(deployed_delay(Model(.5), iq), torch.tensor([0.,24.,24.]))
    torch.testing.assert_close(deployed_delay(Model(.75), iq), torch.tensor([0.,0.,24.]))
    torch.testing.assert_close(deployed_delay(Model(None), iq), torch.tensor([11.76,12.,19.2]))
