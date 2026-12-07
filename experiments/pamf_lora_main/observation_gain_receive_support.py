"""Apply the frozen normal operator's resolution to the learned part of the joint RHS."""

import torch

from .observation_gain import rms
from .shared_iq_restorer import apply_precision, power, solve_receive_increment


INTERVENTIONS = ("supported", "same_dose", "same_direction_norm")
MODES = ("raw", "learned", "off", *INTERVENTIONS)
CONTRASTS = (
    ("supported", "same_dose"), ("same_direction_norm", "learned"), ("same_dose", "learned"),
    ("supported", "learned"), ("supported", "off"), ("learned", "raw"),
    ("supported", "raw"), ("supported", "strongest"), ("same_direction_norm", "strongest"),
)


def resolved_rhs(equation, learned_rhs):
    """Approximate beta A*WA [(1+d)I + beta A*WA]^-1 u using the registered CG steps."""
    action, precision, weight = equation.action, equation.precision, equation.weight
    latent = solve_receive_increment(learned_rhs, action, weight, equation.steps, precision,
                                     diagonal=equation.diagonal)
    return weight * action.adjoint(apply_precision(action.apply(latent), precision))


def rhs_readout(equation, gain_rhs, mode, *, target_norm=None):
    original = equation.prior_rhs + gain_rhs
    supported = resolved_rhs(equation, original)
    original_norm, supported_norm = power(original).sqrt(), power(supported).sqrt()
    tolerance = torch.finfo(original.real.dtype).tiny
    if mode == "supported":
        accepted = supported
        target_norm = supported_norm
        fallback = torch.zeros_like(original_norm, dtype=torch.bool)
    elif mode in ("same_dose", "same_direction_norm") and target_norm is not None:
        basis, norm = (original, original_norm) if mode == "same_dose" else (supported, supported_norm)
        fallback = (norm <= tolerance) & (target_norm > tolerance)
        if mode == "same_direction_norm":
            basis = torch.where(fallback, original, basis)
            norm = torch.where(fallback, original_norm, norm)
        scale = target_norm / torch.where(norm > tolerance, norm, 1.)
        accepted = basis * scale
    else:
        raise ValueError("Matched interventions require a registered RHS mode and frozen per-packet norm")

    magnitude = original_norm * supported_norm
    direction = (original.conj() * supported).real.mean(-1, keepdim=True) / magnitude.clamp_min(tolerance)
    stats = dict(original_norm=original_norm, supported_norm=supported_norm, target_norm=target_norm,
                 accepted_norm=power(accepted).sqrt(),
                 retention=supported_norm / original_norm.clamp_min(tolerance), direction=direction.clamp(-1., 1.),
                 fallback_dose_count=fallback)
    return accepted, stats


def readouts(model, raw, _noiseless, _reference):
    baseline = model._restore(raw, capture=True, capture_joint=True)
    outputs = [raw, baseline.restored, model._restore(raw, solve_gain_mode="off").restored]
    baseline_norms = []
    scale = rms(raw)
    for stage in baseline.stages:
        e = stage.equation
        gain_rhs = e.weight * e.action.adjoint(apply_precision(-stage.innovation_edit / scale, e.precision))
        baseline_norms.append(power(e.prior_rhs + gain_rhs).sqrt())
    supported_norms = []
    metrics = {f"baseline_stage_{i}_rhs_norm": norm.flatten().tolist() for i, norm in enumerate(baseline_norms, start=1)}
    for mode in INTERVENTIONS:
        reached = 0

        def transform(equation, gain_rhs):
            nonlocal reached
            index = reached
            reached += 1
            target = None
            if mode == "same_dose":
                target = supported_norms[index]
            elif mode == "same_direction_norm":
                target = baseline_norms[index]
            accepted, stats = rhs_readout(equation, gain_rhs, mode, target_norm=target)
            if mode == "supported":
                supported_norms.append(stats["accepted_norm"])
            metrics.update({f"{mode}_stage_{reached}_{key}": value.flatten().tolist() for key, value in stats.items()})
            return accepted

        outputs.append(model._restore(raw, joint_learned_transform=transform).restored)
        if reached != 2:
            raise ValueError("Each receiver-support intervention must reach both joint solves")
    return outputs, metrics
