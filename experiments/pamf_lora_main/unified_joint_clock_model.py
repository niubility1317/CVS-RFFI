"""Keep native timing or apply one complete timing, slope, and phase correction."""

import torch

from experiments.pamf_lora_main.unified_continuous_recovery_model import UnifiedContinuousRestorer
from experiments.pamf_lora_main.unified_sync_gain_model import advance, undo_ramp


JOINT_THRESHOLD = .55


class UnifiedJointClockRestorer(UnifiedContinuousRestorer):
    """Continuous spectral adjustment with two physically defined clock endpoints."""

    def initialize_from(self, other):
        self.load_state_dict(other.state_dict(), strict=True)
        with torch.no_grad():
            selector = self.strength.sync[-1]
            selector.weight[0].zero_()
            selector.bias[0] = -1.

    def endpoints(self, basis, local, global_strength):
        spectral = self.adjust_spectrum(basis, local)
        joint, phase_strength = global_strength.unbind(1)
        native = undo_ramp(spectral, torch.zeros_like(basis.cycles), phase_strength * basis.phase)
        synchronized = advance(undo_ramp(spectral, basis.cycles, basis.phase), basis.delay, keep=basis.received)
        return native, synchronized, joint

    def forward(self, received, *, return_endpoints=False):
        basis = self.basis(received)
        native, synchronized, joint = self.endpoints(basis, *self.strength(basis.profile, basis.sync_state))
        selected = torch.where(joint[:, None] > JOINT_THRESHOLD, synchronized, native)
        if return_endpoints:
            return selected, native, synchronized, joint
        return selected
