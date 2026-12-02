"""Average R07 forward operators in the packet's original phase coordinate."""

import torch

from experiments.pamf_lora_main.dura_real_gain_stage_echo import EchoAction


PHASES = (1j, -1., -1j)
START, END = .015, .35


class PhaseAveragedAction:
    """Apply a real-linear mixture with its matching real-inner-product adjoint."""

    def __init__(self, base, rotated, phases, amount):
        self.base = base
        self.rotated = rotated
        self.phases = phases
        self.amount = amount.reshape(-1, 1)

    def transport(self, value, rotated):
        # Both A and A* conjugate by the same unitary phase change.
        expanded = (self.phases * value.unsqueeze(0)).flatten(0, 1)
        returned = rotated(expanded).reshape(len(self.phases), *value.shape)
        return (self.phases.conj() * returned).sum(0)

    def blend(self, baseline, rotated_sum):
        return baseline + .25 * self.amount * (rotated_sum - 3. * baseline)

    def __call__(self, wave):
        return self.blend(self.base(wave), self.transport(wave, self.rotated))

    def adjoint(self, wave):
        return self.blend(self.base.adjoint(wave), self.transport(wave, self.rotated.adjoint))


def phase_averaged_action(physical, observed, coarse, action, amount):
    from experiments.pamf_restoration.models import complex_iq, pair

    phases = observed.new_tensor(PHASES).reshape(-1, 1, 1)
    received = pair((phases * observed.unsqueeze(0)).flatten(0, 1))
    initial = pair((phases * complex_iq(coarse).unsqueeze(0)).flatten(0, 1))
    rotations, _ = physical.estimator(received, initial, variance_from_minimum=physical.variance_from_minimum)
    return PhaseAveragedAction(action, rotations, phases, amount)


def trust_amount(trust):
    return ((trust - START) / (END - START)).clamp(0., 1.)


class PhaseActionRecovery:
    def observation_action(self, observed, coarse, local, action, sigma, trust):
        frozen = super().observation_action(observed, coarse, local, action, sigma, trust)
        averaged = phase_averaged_action(self.original.physical, observed, coarse, action, trust_amount(trust))
        # Retain the parent echo coefficients and change only the R07 forward map.
        return EchoAction(averaged, frozen.indices, frozen.coefficients)
