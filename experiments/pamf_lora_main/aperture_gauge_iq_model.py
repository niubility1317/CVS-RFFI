"""Match source/receiver gauges and compare single-lattice receiver writeback."""

import torch

from .factorized_iq_restore import power
from .source_pair_consistency_model import ConsistentRestorer, one_loss
from .supported_iq_model import CONTEXT, TAIL


ARMS = ("canonical_gauge", "canonical_transport")


class GaugeRestorer(ConsistentRestorer):
    def __init__(self, arm, delay):
        if arm not in ARMS:
            raise ValueError("Unknown aperture experiment")
        super().__init__("conservative_inverse", delay, transport=arm == "canonical_transport")
        self.gauge_arm = arm


def canonical_probes(clean, reference, probe, forward, adjoint):
    """Re-express both targets for B = A C, where reference = C clean."""
    cross = (clean.conj() * reference).mean(-1, keepdim=True)
    q = torch.where(cross.abs() > 1e-8, cross / cross.abs().clamp_min(1e-8), torch.ones_like(cross))
    return probe * q.conj(), forward, adjoint * q.conj()


def scoring_loss(model, result, observed, clean, reference, signal, active, packed, ends):
    return one_loss(model, result, observed, clean, clean, signal, active,
                    canonical_probes(clean, reference, *packed), ends)


def training_loss(model, y, _second, clean, reference, signal, active, probe, forward, adjoint, ends):
    state = model(y, details=True)
    return scoring_loss(model, state, y, clean, reference, signal, active,
                        (probe, forward, adjoint), ends)
