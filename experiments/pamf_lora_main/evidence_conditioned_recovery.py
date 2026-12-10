"""Receive-domain recovery with verified complex peers and optional forward-action refinement."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .conditioned_iq_recovery import adjoint, complex_wave, fir_indices, iq, receive
from .observation_window_probe import CONFIG, ScaleMatcher, part_masks


MODES = ('multires', 'peer', 'operator', 'joint')


def peer_evidence(y, side):
    spec = CONFIG[side]
    delay, n = spec['clean_offset'], len(y)
    observe = np.pad(y, (delay, 0), mode='reflect')[:n] if delay else y
    sizes = spec['scales'] if side == 'wisig' else (512,)
    match = [ScaleMatcher(observe, w, delay) for w in sizes]
    numerator = np.zeros(n, dtype=np.complex64)
    support = np.zeros(n, dtype=np.float32)
    for center in spec['centres']:
        donor, width, confidence = max((m.read(observe, center)[1] for m in match), key=lambda row: row[2])
        fit, held = part_masks(width)
        origin = center - width // 2 - delay
        reference = observe[donor-width//2:donor+width//2]
        query = y[origin:origin+width]
        if origin < 0 or len(query) != width or len(reference) != width:
            raise ValueError('Reflected alignment must not enter a source peer match')
        coeff = []
        for samples in (fit, held):
            r, q = reference[samples], query[samples]
            coeff.append(np.vdot(r, q) / max(np.vdot(r, r).real, 1e-9))
        a, b = coeff
        agreement = np.angle(a*b.conjugate())
        amplitude = abs(np.log((abs(a)+1e-5)/(abs(b)+1e-5)))
        trust = float(np.clip((confidence-.55)/.45, 0., 1.) * np.exp(-3.*agreement**2-1.5*amplitude**2))
        if trust > 0:
            if abs(a) > 2.:
                a *= 2. / abs(a)
            window = np.sin(np.pi*(np.arange(width)+.5)/width)**2 * trust
            numerator[origin:origin+width] += (a*reference*window).astype(np.complex64)
            support[origin:origin+width] += window.astype(np.float32)
    return numerator / np.maximum(support, 1e-6), np.clip(support, 0., 1.)


def power(wave):
    return wave.abs().square().mean(-1, keepdim=True)


def bounded(edit, magnitude):
    return edit * (magnitude / power(edit).clamp_min(1e-12).sqrt()).clamp_max(1.)


class Mask(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(8, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.Conv2d(width, width, 1), nn.SiLU(),
            nn.Conv2d(width, width, 5, padding=2, groups=width), nn.Conv2d(width, width, 1), nn.SiLU())
        self.gain = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)

    def forward(self, y, delta, peer, trust, variance, width):
        window = torch.hann_window(width, device=y.device)
        options = dict(n_fft=width, hop_length=width//2, window=window, onesided=False)
        yf, df, pf = (torch.stft(wave, **options, return_complex=True) for wave in (y, delta, peer))
        yn = yf.abs().square()
        observed = (-(df*yf.conj()).real / yn.clamp_min(1e-6)).clamp(.002,.998)
        expected = variance[:, :, None] * window.square().sum()
        ratio = torch.log((yn+1e-5)/(expected+1e-5)).clamp(-9.,9.)
        local = yf.abs().clamp_min(1e-4)
        cross = pf*yf.conj() / (local*pf.abs().clamp_min(1e-4))
        frame_support = F.adaptive_avg_pool1d(trust[:, None], yn.shape[-1]).expand(-1, yn.shape[1], -1)
        inp = torch.stack((yn.add(1e-5).log(), observed, ratio, df.abs().square().add(1e-5).log(),
                           yn.mean(-1,keepdim=True).expand_as(yn).add(1e-5).log(), cross.real*frame_support,
                           cross.imag*frame_support, frame_support), dim=1)
        gain = (observed.logit() + self.gain(self.local(inp))[:,0]).sigmoid()
        return torch.istft(-gain*yf, **options, length=y.shape[-1], return_complex=True)


class PeerCorrection(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Conv1d(9, width, 7, padding=3)
        self.blocks = nn.ModuleList(nn.Sequential(nn.GroupNorm(8,width), nn.Conv1d(width,width,7,padding=3*d,
                  dilation=d,groups=width), nn.Conv1d(width,width,1),nn.SiLU()) for d in (1,2,4,8,16,4))
        self.gain = nn.Conv1d(width, 1, 1)
        nn.init.zeros_(self.gain.weight)
        nn.init.constant_(self.gain.bias,-3.)

    def forward(self, y, corrected, peer, trust, variance):
        relative = variance.log().clamp(-18.,3.)[:, :, None].expand(-1, -1, y.shape[-1])/8.
        features = self.inp(torch.cat((iq(y),iq(corrected),iq(peer),trust[:,None],relative,
                                      (corrected-peer).abs()[:,None]),dim=1))
        for block in self.blocks:
            features = features + block(features)
        return .8 * self.gain(features)[:,0].sigmoid() * trust * (peer-corrected)


class EvidenceRecovery(nn.Module):
    def __init__(self, mode, width=48):
        super().__init__()
        if mode not in MODES or width % 8:
            raise ValueError('Invalid mode or feature width')
        self.mode = mode
        self.mask = Mask(width)
        self.scales = nn.Sequential(nn.Linear(9*2+4+2,width),nn.SiLU(),nn.Linear(width,2))
        self.peers = PeerCorrection(width) if mode in ('peer','joint') else None
        if mode in ('operator','joint'):
            self.action = nn.Sequential(nn.Linear(9*2+4+2,width),nn.SiLU(),nn.Linear(width,width*2),nn.SiLU(),
                                        nn.Linear(width*2,33*2+3))
            nn.init.zeros_(self.action[-1].weight)
            nn.init.zeros_(self.action[-1].bias)
            self.action[-1].bias.data[-1] = -2.

    def forward(self, y, delta, h, state, peer, trust, reference=None):
        level = power(y).clamp_min(1e-10).sqrt()
        v = (state[:,:3] / level.square()).clamp_min(1e-9)
        if self.peers is None:
            peer, trust = torch.zeros_like(peer), torch.zeros_like(trust)
        row = torch.cat((h.real, h.imag, v.log().clamp(-18.,4.)/8., state[:,3:4],
                         trust.mean(-1,keepdim=True), trust.amax(-1,keepdim=True)), -1)
        yn, dn, pn = (wave/level for wave in (y,delta,peer))
        scales = (32,128) if y.shape[-1] <= 512 else (128,512)
        weights = self.scales(row).softmax(-1)
        masks = [self.mask(yn,dn,pn,trust,v[:,:1],w) for w in scales]
        edit = masks[0]*weights[:,:1] + masks[1]*weights[:,1:2]
        if self.peers is not None:
            edit = edit + self.peers(yn,yn+edit,pn,trust,v[:,:1])
        edit = bounded(edit*level, 1.15*state[:,:1].clamp_min(0.).sqrt())
        gate = state[:,3:4].bool()
        denoised = torch.where(gate, y+edit, y)
        candidate, response = denoised, None
        if self.mode in ('operator','joint'):
            params = self.action(row)
            complex_extra = torch.complex(params[:,:33].tanh(),params[:,33:66].tanh())
            taps = F.pad(h,(12,12)) + .08 * complex_extra
            time = torch.linspace(-1.,1.,y.shape[-1],device=y.device)[None]
            phase = torch.exp(1j*(params[:,66:67].tanh()*time + .5*params[:,67:68].tanh()*time.square()))
            ix = fir_indices(y.shape[-1], 16, y.device)
            norm = taps.abs().sum(-1,keepdim=True).square().clamp_min(1.)
            dx = adjoint((denoised - phase*receive(denoised,taps,ix))*phase.conj(),taps,ix)/norm
            # Preserve packet phase/scale. Only use the orthogonal shape update.
            common = (dx*denoised.conj()).mean(-1,keepdim=True)/power(denoised).clamp_min(1e-10)
            shape = bounded(dx-common*denoised,.45*state[:,:1].clamp_min(0.).sqrt())
            candidate = torch.where(gate,denoised+params[:,-1:].sigmoid()*shape,y)
            if reference is not None:
                response = phase*receive(reference,taps,ix)
        return candidate, denoised, response


def normalized_loss(estimate, truth, variance):
    return (power(estimate-truth)/variance).mean()
