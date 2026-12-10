"""Receive-domain recovery with verified complex peers and optional forward-action refinement."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .conditioned_iq_recovery import adjoint, complex_wave, fir_indices, iq, receive
from .observation_window_probe import CONFIG, ScaleMatcher, correlation, part_masks


MODES = ('multires', 'peer', 'operator', 'joint')
CONSENSUS_MODES = ('consensus','innovation')
ACTION_MODES = ('operator','joint')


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


def consensus_evidence(y, side):
    spec=CONFIG[side]; delay=spec['clean_offset']; n=len(y)
    lattice=np.pad(y,(delay,0),mode='reflect')[:n] if delay else y
    sizes=spec['scales'] if side=='wisig' else (512,)
    caches=[ScaleMatcher(lattice,w,delay) for w in sizes]
    evidence=np.zeros(n,dtype=np.complex64); support=np.zeros(n,dtype=np.float32)
    for center in spec['centres']:
        match=max(caches,key=lambda item:item.read(lattice,center)[1][2])
        width=match.width; offset=center-width//2; target=lattice[offset:offset+width]
        fit,held=match.query_parts
        eligible=np.flatnonzero(np.abs(match.start-offset)>=width)
        rfit=correlation(match.windows[0][eligible],target[fit])
        rheld=correlation(match.windows[1][eligible],target[held])
        confidence=np.minimum(rfit,rheld)
        used=[]; proposals=[]; weights=[]
        for i in np.argsort(-confidence,kind='stable'):
            start=int(match.start[eligible[i]])
            if confidence[i]<.62 or len(used)==5:
                break
            if any(abs(start-ref)<width for ref in used):
                continue
            candidate=lattice[start:start+width]
            a,b=(np.vdot(candidate[t],target[t])/max(1e-9,np.vdot(candidate[t],candidate[t]).real) for t in (fit,held))
            phase=np.angle(a*b.conjugate()); mag=np.abs(np.log((abs(a)+1e-5)/(abs(b)+1e-5)))
            weight=((confidence[i]-.62)/.38)**2*np.exp(-3.*phase**2-1.5*mag**2)
            if weight<1e-4:
                continue
            a=a*min(1.,2./max(abs(a),1e-7))
            used.append(start); proposals.append(a*candidate); weights.append(weight)
        if not proposals:
            continue
        proposals,weights=np.asarray(proposals),np.asarray(weights)
        average=np.average(proposals,axis=0,weights=weights)
        disagreement=(np.abs(proposals-average)**2).mean(1)/max(1e-9,float((np.abs(average)**2).mean()))
        weights*=np.exp(-2.*disagreement)
        if weights.sum()<1e-9:
            continue
        average=np.average(proposals,axis=0,weights=weights)
        effective=weights.sum()**2/np.square(weights).sum()
        power=float(np.clip(weights.max()*(.55+.25*np.log2(effective)),0.,1.))
        w=np.sin(np.pi*(np.arange(width)+.5)/width)**2*power
        sl=slice(offset-delay,offset-delay+width)
        evidence[sl]+=(average*w).astype(np.complex64)
        support[sl]+=w.astype(np.float32)
    return evidence/np.maximum(support,1e-7),np.clip(support,0.,1.)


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
    def __init__(self, width, complex_gate=False):
        super().__init__()
        self.complex_gate=complex_gate
        self.inp = nn.Conv1d(9, width, 7, padding=3)
        self.blocks = nn.ModuleList(nn.Sequential(nn.GroupNorm(8,width), nn.Conv1d(width,width,7,padding=3*d,
                  dilation=d,groups=width), nn.Conv1d(width,width,1),nn.SiLU()) for d in (1,2,4,8,16,4))
        self.gain = nn.Conv1d(width, 2 if complex_gate else 1, 1)
        nn.init.zeros_(self.gain.weight)
        nn.init.zeros_(self.gain.bias)
        with torch.no_grad(): self.gain.bias[0]=-3.

    def forward(self, y, corrected, peer, trust, variance):
        relative = variance.log().clamp(-18.,3.)[:, :, None].expand(-1, -1, y.shape[-1])/8.
        features = self.inp(torch.cat((iq(y),iq(corrected),iq(peer),trust[:,None],relative,
                                      (corrected-peer).abs()[:,None]),dim=1))
        for block in self.blocks:
            features = features + block(features)
        weights=self.gain(features)
        real=.8*weights[:,0].sigmoid()
        gain=torch.complex(real,.4*weights[:,1].tanh()) if self.complex_gate else real
        return gain*trust*(peer-corrected)


class EvidenceRecovery(nn.Module):
    def __init__(self, mode, width=48):
        super().__init__()
        if mode not in (*MODES,*CONSENSUS_MODES) or width % 8:
            raise ValueError('Invalid mode or feature width')
        self.mode = mode
        self.mask = Mask(width)
        self.scales = nn.Sequential(nn.Linear(9*2+4+2,width),nn.SiLU(),nn.Linear(width,2))
        self.peers = PeerCorrection(width,mode=='innovation') if mode in ('peer','joint',*CONSENSUS_MODES) else None
        if mode in ACTION_MODES:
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
        if self.mode in ACTION_MODES:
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
