"""Two independent recovery paths followed by a permutation-equivariant packet selector."""

import torch
from torch import nn
from torch.nn import functional as F

from . import packet_same_domain_dual as dual


MODES = ('iq_rank', 'shape_rank', 'guarded_shape')
FEATURES = 20


class EqualPaths(nn.Module):
    """The weights define input coordinates. Forward accepts IQ without a data-domain argument."""

    def __init__(self, frozen):
        super().__init__()
        self.dura = frozen.dura
        self.gain = frozen.gain
        self.gain.core.native_width = True

    def generic_gain(self, y):
        frames = y.unflatten(-1, (8, y.shape[-1] // 8))
        rms = frames.abs().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        obs = frames / rms
        coherence = (obs[..., 1:] * obs[..., :-1].conj()).mean(-1, keepdim=True).abs().clamp(0, 1)
        edges = torch.cat((frames[..., :24], frames[..., -24:]), -1)
        coarse = self.gain.core(obs, coherence, rms, edges)[-1]
        mid = obs + .5 * (coarse - obs)
        innovation = self.gain.core.innovation if hasattr(self.gain, 'tracker') else self.gain.innovation
        edit = innovation(obs, mid)
        return y + (.5 * (coarse - obs) * rms).flatten(-2), y + ((mid - obs + edit) * rms).flatten(-2)

    def forward(self, y):
        if y.ndim != 2 or not y.is_complex() or y.shape[-1] not in (256, 8192):
            raise ValueError('Expected one supported complex IQ packet per row')
        native_sync = hasattr(self.gain, 'tracker') and y.shape[-1] == 8192
        if native_sync:
            g_mid, g, (native, rot, rms) = dual.lora_gain(self.gain, y)
            z = native.reshape(-1, 256)
            d_mid, d, _, _, _ = dual.dura_forward(self.dura, z)
            d_mid = dual.complex_from_frames(y, d_mid.reshape_as(native) - native, rot, rms)
            d = dual.complex_from_frames(y, d.reshape_as(native) - native, rot, rms)
        else:
            g_mid, g = self.generic_gain(y)
            d_mid, d, _, _, _ = dual.dura_forward(self.dura, y.reshape(-1, 256))
            d_mid, d = d_mid.reshape_as(y), d.reshape_as(y)
        return torch.stack((d, g), 1), torch.stack((d_mid, g_mid), 1)


def power(y):
    return y.abs().square().mean(-1)


def blocks(y):
    return dual.net.block(y, 32 if y.shape[-1] == 256 else 128)


def safe_log(x):
    return x.clamp(1e-8, 1e6).log() / 8.


def observation_residual(x, y):
    """Fit a 3-tap forward response on even points and validate on the odd points."""
    taps = x.unfold(-1, 3, 1)
    target = y[..., 1:-1]
    fit = taps[..., ::2, :]
    diff = (target - x[..., 1:-1])[..., ::2]
    design = fit.conj().transpose(-1, -2)
    identity = torch.eye(3, device=x.device, dtype=x.dtype)
    gram = design @ fit + .03 * fit.shape[-2] * identity
    correction = torch.linalg.solve_ex(gram, design @ diff.unsqueeze(-1))[0]
    hold = taps[..., 1::2, :]
    prediction = x[..., 2:-1:2] + (hold @ correction).squeeze(-1)
    residual = prediction - target[..., 1::2]
    return power(residual), correction.squeeze(-1).abs().square().sum(-1)


def coherence(x, lag=1):
    ref = power(x).clamp_min(1e-8)
    return (x[..., lag:] * x[..., :-lag].conj()).mean(-1) / ref


def evidence(y, branches, intermediate):
    """Pair axes are interchangeable and neither branch identity is encoded."""
    scale = power(y).clamp_min(1e-8).sqrt()
    observed = blocks(y / scale[:, None])[:, None]
    x = blocks(branches / scale[:, None, None])
    mid = blocks(intermediate / scale[:, None, None])
    diff = observed - x
    candidate_power = power(x)
    change = power(diff)
    other = x.flip(1)
    disagreement = power(x - other)
    response, taps = observation_residual(x, observed)
    c1, c4 = coherence(x), coherence(x, 4)
    r1, r4 = coherence(observed), coherence(observed, 4)
    spectrum = torch.fft.fft(diff, norm='ortho').abs().square()
    n = spectrum.shape[-1]
    band = spectrum[..., n//4:3*n//4].mean(-1)
    peak = x.abs().amax(-1).square() / candidate_power.clamp_min(1e-8)
    feat = torch.stack((
        safe_log(power(observed)).expand_as(change),
        safe_log(candidate_power), safe_log(change), safe_log(disagreement),
        safe_log(power(x - mid)), safe_log(power(observed - mid)),
        safe_log(response), safe_log(taps), safe_log(band), safe_log(peak),
        ((diff * x.conj()).real.mean(-1)).clamp(-4, 4),
        ((diff * x.conj()).imag.mean(-1)).clamp(-4, 4),
        ((diff * (observed-other).conj()).real.mean(-1)).clamp(-4, 4),
        (c1-r1).real.clamp(-4, 4), (c1-r1).imag.clamp(-4, 4),
        (c4-r4).real.clamp(-4, 4), (c4-r4).imag.clamp(-4, 4),
        (c1-c1.flip(1)).abs().clamp(0, 4),
        (x.abs().mean(-1)-observed.abs().mean(-1)).clamp(-4, 4),
        (peak-peak.flip(1)).clamp(-4, 4),
    ), 2)
    return feat, change.mean(-1), response.mean(-1)


def targets(y, clean, branches):
    raw = blocks(y)
    common = dual.net.aligned_reference(raw, clean)
    x = blocks(branches)
    floor = .03 * power(y).clamp_min(1e-8)
    normalizer = power((raw-common).flatten(-2)) + floor
    iq = power((x-common[:, None]).flatten(-2)) / normalizer[:, None]
    scale = power(y)[:,None,None,None].clamp_min(1e-8)
    shape = dual.net.local_shape(x, scale)
    ref = dual.net.local_shape(common[:, None], scale)
    scatter = (shape-ref).abs().mean((-1,-2))
    fft = torch.fft.fft(x, norm='ortho').abs()
    fft_ref = torch.fft.fft(common, norm='ortho').abs()[:,None]
    spectral = (safe_log(fft + .02*scale.sqrt()) - safe_log(fft_ref + .02*scale.sqrt())).abs().mean((-1,-2))
    return iq.clamp_max(10.), (iq + 2.0*scatter + 1.25*spectral).clamp_max(10.)


class SharedRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv1d(FEATURES, 24, 5, padding=2), nn.SiLU(),
                                    nn.Conv1d(24, 24, 3, padding=1), nn.SiLU())
        self.attention = nn.Conv1d(24, 1, 1)
        self.readout = nn.Sequential(nn.Linear(72, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, features):
        batch, candidates = features.shape[:2]
        z = self.encode(features.flatten(0, 1))
        attended = (self.attention(z).softmax(-1)*z).sum(-1)
        summary = torch.cat((attended,z.mean(-1),z.amax(-1)), 1)
        return self.readout(summary).reshape(batch,candidates)


def loss(net, feat, expected):
    score = net(feat)
    diff = (expected[:,1]-expected[:,0]).clamp(-2,2)
    order = (diff/.12).sigmoid()
    margin = (score[:,1]-score[:,0]).clamp(-12,12)
    weight = .30 + diff.abs()
    rank = (F.binary_cross_entropy_with_logits(margin,order,reduction='none')*weight).mean()
    value = F.smooth_l1_loss(score,expected)
    return rank + .35*value


def waveform_order(branches):
    # This only resolves exact evidence ties and never uses branch identity.
    x = torch.view_as_real(branches.resolve_conj()).flatten(-2)
    difference = x[:,0] != x[:,1]
    first = difference.to(torch.int64).argmax(1,keepdim=True)
    return (x[:,1].gather(1,first) < x[:,0].gather(1,first)).squeeze(1).long()


def choose_measured(change, response, tie):
    score = response + .15*change
    return torch.where(score[:,0] == score[:,1], tie, score.argmin(1))


def select(scores, change, response, threshold, tie):
    checked = choose_measured(change,response,tie)
    return torch.where((scores[:,1]-scores[:,0]).abs()>threshold, scores.argmin(1), checked)


def selected_iq(branches, choice):
    return branches[torch.arange(len(branches),device=branches.device),choice]


@torch.no_grad()
def threshold(net, feat, change, response, shape, tie):
    scores = net(feat)
    margins = (scores[:,0]-scores[:,1]).abs()
    grid = torch.cat((margins.new_zeros(1), torch.quantile(margins, margins.new_tensor((.05,.1,.2,.35,.5)))))
    chosen = torch.stack([select(scores,change,response,x,tie) for x in grid],1)
    losses = shape.gather(1,chosen)
    # The lower-risk route gives excess weight to expensive wrong switches.
    worst = (losses-shape.min(1,keepdim=True).values).clamp_min(0.)
    cost = losses.mean(0) + .5*worst.square().mean(0)
    return float(grid[cost.argmin()])
