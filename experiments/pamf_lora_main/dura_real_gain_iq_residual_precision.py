"""Use a bounded, packetwise I/Q precision matrix in the physical solve."""

import torch


MAX_CONJUGATE = .35
POWER_CLIP = 4.


def residual_coefficient(residual):
    """Shrink the pseudo-covariance when the packet halves disagree."""
    difference = residual[..., 1::2] - residual[..., ::2]
    halves = difference.unflatten(-1, (2, -1))
    power = halves.abs().square()
    cap = POWER_CLIP * power.mean(-1, keepdim=True)
    weight = (cap / power.clamp_min(1e-10)).clamp_max(1.)
    moment = (weight * halves.square()).sum(-1) / (weight * power).sum(-1).clamp_min(1e-10)
    left, right = moment.unbind(-1)
    consensus = (left * right.conj()).real / (left.abs() * right.abs()).clamp_min(1e-8)
    average = .5 * (left + right)
    average = average / average.abs().clamp_min(1.)
    return -MAX_CONJUGATE * consensus.clamp(0., 1.) * average


class QuadratureFactor:
    """Real-self-adjoint factor with unit mean squared eigenvalue."""

    def __init__(self, coefficient):
        self.conjugate = coefficient[:, None]
        self.scale = (1. + self.conjugate.abs().square()).rsqrt()

    def __call__(self, value):
        return self.scale * (value + self.conjugate * value.conj())


class WeightedQuadratureAction:
    def __init__(self, action, factor):
        self.action, self.factor = action, factor

    def __call__(self, value):
        return self.factor(self.action(value))

    def adjoint(self, value):
        return self.action.adjoint(self.factor(value))


class ResidualQuadraturePrecision:
    def solve_stage(self, action, observed, prior, variance, context, extra_prior, *, reuse):
        with torch.no_grad():
            coefficient = residual_coefficient(observed - action(context))
        factor = QuadratureFactor(coefficient)
        weighted = WeightedQuadratureAction(action, factor)
        return super().solve_stage(weighted, factor(observed), prior, variance, context, extra_prior, reuse=reuse)
