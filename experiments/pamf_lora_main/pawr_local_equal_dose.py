"""Compare signed local donor edits against equal-energy received-IQ controls."""

import torch

from . import pawr_local_candidates as local


ACTIONS = ("donor_amplitude", "donor_amplitude_reverse", "received_amplitude",
           "received_amplitude_reverse", "donor_phase", "donor_phase_reverse",
           "received_phase", "received_phase_reverse")
GEOMETRIES = ("zero_lag", "integer_lag")
DOSE = .003
AMP_CAP = .18
PHASE_CAP = .28


def power(x):
    return x.abs().square().mean(-1)


def unit_direction(x):
    return x / power(x).sqrt().clamp_min(1e-10)[..., None]


def fit_phase(reference, direction, dose):
    limit = PHASE_CAP/direction.abs().amax(-1).clamp_min(1e-10)
    high = limit
    low = torch.zeros_like(high)
    achievable = power(reference*torch.expm1(1j*direction*limit[..., None])).sqrt()
    supported = (achievable >= dose) & (dose > 0)
    for _ in range(25):
        step = (low+high)*.5
        energy = power(reference*torch.expm1(1j*direction*step[..., None])).sqrt()
        larger = energy >= dose
        low = torch.where(larger, low, step)
        high = torch.where(larger, step, high)
    rotation = torch.polar(torch.ones_like(direction), direction*((low+high)*.5)[..., None])
    return reference*rotation, supported


def signed_actions(y, ref, donor_gain, donor_phase, active, window):
    """Use one physical support and one RMS in each eligible window for all actions."""
    def windows(x):
        return x.unflatten(-1, (-1, window))

    received, a = windows(y), windows(ref)
    mask = windows(active)
    dose = DOSE*power(received).sqrt()
    raw_amp = (received.abs()-a.abs())*mask
    donor_amp = a.abs()*torch.expm1(windows(donor_gain))*mask
    raw_phase = torch.angle(received*a.conj())
    common = torch.angle((torch.polar(torch.ones_like(raw_phase), raw_phase)*mask).sum(-1))
    raw_phase = torch.angle(torch.polar(torch.ones_like(raw_phase), raw_phase-common[..., None]))*mask
    dono_phase = windows(donor_phase)*mask
    rad = torch.polar(torch.ones_like(a.real), torch.angle(a))
    amps = []
    eligible = mask.any(-1) & (dose > 0)
    for v in (donor_amp, raw_amp):
        step = dose[..., None]*unit_direction(v)
        eligible = eligible & (power(v) > 1e-14) & ((step.abs() <= AMP_CAP*a.abs()+1e-9).all(-1))
        amps.extend((a+step*rad, a-step*rad))
    phases = []
    for v in (dono_phase, raw_phase):
        phase, feasible = fit_phase(a, v, dose)
        inverse = a*torch.polar(torch.ones_like(a.real), -torch.angle(phase*a.conj()))
        phases.extend((phase, inverse))
        eligible = eligible & feasible
    waves = torch.stack((*amps, *phases), 1)
    waves = torch.where(eligible[:, None, :, None], waves, a[:, None])
    return waves.flatten(-2), eligible


def proposals(y, endpoints, anchor):
    n = y.shape[-1]
    width = 32 if n == 256 else 128
    if n not in (256, 8192):
        raise ValueError("Expected one of the supported IQ sampling lengths")
    idx = torch.arange(len(y), device=y.device)
    ref = endpoints[idx, anchor]
    signal = power(y).sqrt().clamp_min(1e-7)[:, None]
    waves, supports = [], []
    radius = 2 if n == 256 else 4
    for search in (0, radius):
        gain, phase, _, _ = local.local_alignment(endpoints, width, search)
        local_gain, local_phase = gain[idx, anchor], phase[idx, anchor]
        active = (ref.abs() > .06*signal) & (y.abs() > .06*signal) & (local_gain.abs() > 1e-6) & (local_phase.abs() > 1e-6)
        x, support = signed_actions(y, ref, local_gain, local_phase, active, width)
        waves.append(x)
        supports.append(support)
    return ref, torch.cat(waves, 1), torch.stack(supports, 1)
