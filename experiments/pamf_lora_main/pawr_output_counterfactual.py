"""Training-only split of the *output* error under a matched source-noise reversal.

Each endpoint is evaluated independently on the same three inputs. Neither a
noiseless view nor its reversal is used by a deployed recovery branch.
"""
import torch


def _power(x):
    return x.abs().square().mean(-1, keepdim=True)


@torch.no_grad()
def training_triplet(observed, noiseless):
    """Use the factual simulator gain and time origin throughout: +n, -n, 0."""
    if observed.shape != noiseless.shape or observed.ndim != 2 or not observed.is_complex():
        raise ValueError("Expected paired native-rate complex packets")
    return torch.stack((observed, noiseless-(observed-noiseless), noiseless), 1)


@torch.no_grad()
def output_targets(response, clean):
    """Return native-frame even bias, noiseless residual and odd noise response.

    response is [packet, endpoint, noise sign (+, -, 0), time]. The same
    frozen endpoint and time origin must be used for all three responses.
    A single complex scalar per packet aligns each view to the zero-noise
    response; no local phase, frequency or timing shift is fitted.
    """
    if (response.ndim != 4 or response.shape[1:3] != (2, 3) or not response.is_complex()
            or clean.shape != (response.shape[0], response.shape[-1]) or not clean.is_complex()):
        raise ValueError("Expected two endpoints, three responses and paired clean IQ")
    base = response[:, :, 2:3]
    views = torch.cat((response[:, :, :2], clean[:, None, None].expand_as(base)), 2)
    correlation = (views.conj()*base).mean(-1, keepdim=True)
    product = (_power(views)*_power(base)).sqrt()
    if not ((correlation.abs() > 0) & (product > 0) & torch.isfinite(product)).all():
        raise ValueError("Undefined global alignment in output counterfactual")
    to_base = correlation/correlation.abs() * (_power(base)/_power(views)).sqrt()
    positive, negative, wanted = (views*to_base).unbind(2)
    even = base.squeeze(2) - (positive+negative)*.5
    shape = wanted-base.squeeze(2)
    odd = (negative-positive)*.5
    plus = torch.stack((even, shape, odd), 2)
    minus = torch.stack((even, shape, -odd), 2)
    native = torch.stack((plus, minus), 2) / to_base[:, :, :2, None]
    return native, (correlation.abs()/product).squeeze(-1)


def component_loss(prediction, target, reference):
    """Fit the two informative terms without naming a primary endpoint.

    Each head predicts from only its own *single observed* pass. Column zero
    learns the shared even term. For the two remaining columns, one assignment
    per physical packet must explain both signs and both reference choices.
    """
    if (prediction.shape != target.shape or prediction.shape[1:4] != (2, 2, 3)
            or reference.shape != prediction.shape[:3]+prediction.shape[-1:]):
        raise ValueError("Misaligned endpoint, sign or correction columns")
    signal = _power(reference.detach()).clamp_min(1e-12).unsqueeze(-2)
    target = target.detach()
    err = prediction-target
    joint = _power(err.sum(-2, keepdim=True))/signal
    # The floor is a normalization scale, not a required or maximum dose.
    scale = _power(target) + .003**2*signal
    direct = (_power(err)/scale).mean((1, 2, 4))
    swap_err = prediction[:, :, :, [2, 1]]-target[:, :, :, 1:]
    swap = (_power(swap_err)/scale[:, :, :, 1:]).mean((1, 2, 4))
    assigned = torch.minimum(direct[:, 1:].sum(1), swap.sum(1))
    return joint.mean(), (direct[:, 0]+assigned).mean()/3
