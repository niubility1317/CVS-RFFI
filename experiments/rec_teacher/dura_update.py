"""DURA reused_map from pamf_r65_inference/program.py with original scale and real dot.

Kept independent of the historical unaligned DURA checkpoint and loader.
"""
SCALE = .1169459182403555


def real_dot(left, right):
    return (left.conj()*right).real.sum(-1)


def reused_map(action, prior, initial, variance, raw_innovation, *, precision_shift=None, measurement_innovation=None):
    # variance is Bx1: one real scalar per observation, never a time-varying
    # diagonal. It therefore commutes with the per-observation real-linear A*.
    if variance.shape != (len(prior),1) or variance.is_complex():
        raise ValueError('One real variance scalar per window required')
    weight=variance.reciprocal()
    delta=initial-prior
    residual=weight*raw_innovation-delta/(SCALE**2)
    if precision_shift is not None:
        # Add the change in data precision in measurement coordinates, before the adjoint.
        change = weight * precision_shift
        residual = residual + action.adjoint(change * measurement_innovation)
        weight = weight + change
    direction=residual
    squared=real_dot(residual,residual)
    for step in range(2):
        normal=action.adjoint(weight*action(direction))+direction/(SCALE**2)
        alpha=squared/real_dot(direction,normal).clamp_min(1e-20)
        delta=delta+alpha[:,None]*direction
        if step == 0:
            residual=residual-alpha[:,None]*normal
            following=real_dot(residual,residual)
            direction=residual+(following/squared.clamp_min(1e-20))[:,None]*direction
            squared=following
    return prior+delta
