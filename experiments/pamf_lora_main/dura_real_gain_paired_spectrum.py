"""Fit complementary spectral IQ edits from paired source observations and fixed R07 evidence."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import ROUTING
from experiments.pamf_lora_main.dura_real_gain_stage_trust import energy
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


BLOCKS = 4
BANDS = 16
DIRECTIONS = 8
EDIT_LIMIT = .25
RIDGE = .03
PAIR_WEIGHT = .35
CLEAN_WEIGHT = 2.


def spectral_blocks(wave):
    blocks = wave.unflatten(-1, (BLOCKS, 2, -1))
    spectrum = torch.fft.fft(blocks, norm='ortho')
    return spectrum.unflatten(-1,(BANDS,-1)).permute(0,2,4,3,5,1)


def from_spectral_blocks(spectrum):
    bins = spectrum.permute(0,1,3,2,4).flatten(3)
    return torch.fft.ifft(bins, norm='ortho').flatten(1)


def gram_rhs(design, target):
    inputs = design.permute(1,2,0,3,4,5).flatten(2,4)
    target = target.permute(1,2,0,3,4).flatten(2).unsqueeze(-1)
    return (inputs.mH @ inputs).real, (inputs.mH @ target).real.squeeze(-1)


def paired_terms(left, right, clean, target_left, target_right):
    terms = (gram_rhs(left,target_left), gram_rhs(right,target_right),
             gram_rhs(left-right,target_left-target_right), gram_rhs(clean,torch.zeros_like(target_left)))
    return tuple(sum(weight * term[i] for weight,term in zip((1.,1.,PAIR_WEIGHT,CLEAN_WEIGHT),terms,strict=True))
                 for i in (0,1))


def solve_gains(gram, rhs):
    diagonal = gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-8)
    penalty = RIDGE * diagonal[...,None,None] * torch.eye(DIRECTIONS,device=gram.device,dtype=gram.dtype)
    return torch.linalg.solve(gram+penalty,rhs).clamp(-.75,.75)


class PairedSpectrumRecovery(nn.Module):
    def __init__(self, original, anchor):
        super().__init__()
        original.eval().requires_grad_(False)
        self.anchor = anchor
        self.packet = original.packet
        physical = original.physical
        self.coarse, self.estimator = physical.coarse, physical.estimator
        self.priors = physical.priors if anchor == 'posterior' else None
        self.register_buffer('scale_exponent',torch.as_tensor(physical.scale_exponent).detach().clone())
        self.register_buffer('variance_from_minimum',torch.as_tensor(physical.variance_from_minimum).detach().clone())
        self.register_buffer('gains',torch.zeros(BLOCKS,BANDS,DIRECTIONS))
        self.register_buffer('clean_limit',torch.zeros(()))
        self.register_buffer('width',torch.ones(()))

    def observed(self, raw):
        scale = rms(raw).pow(self.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        coarse = self.coarse(received)
        action, variance = self.estimator(received,coarse,variance_from_minimum=self.variance_from_minimum)
        return scale, observed, received, coarse, action, variance

    @staticmethod
    def severity(observed, variance):
        return (variance / energy(observed)).log()

    def source_severity(self, raw):
        _, observed, _, _, _, variance = self.observed(raw)
        return self.severity(observed,variance)

    def cues(self, raw):
        local, _ = self.packet(raw)
        scale, observed, received, coarse, action, variance = self.observed(raw)
        initial = complex_iq(coarse)
        innovation = action.adjoint(observed - action(initial))
        early = reused_map(action,initial,initial,variance[:,None],innovation)
        if self.priors is None:
            anchor, alternate = local / scale, early
        else:
            current = initial
            noise = variance.log().clamp(-16.,4.)[:,None,None].expand(-1,1,initial.shape[-1]) / 8.
            for i,prior in enumerate(self.priors):
                if i:
                    innovation = action.adjoint(observed - action(current))
                feature = pair(innovation)
                feature = feature / (feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
                center = complex_iq(coarse + SCALE * prior(torch.cat((received,coarse,pair(current),feature,noise),dim=1)))
                current = reused_map(action,center,current,variance[:,None],innovation)
            anchor, alternate = current, early
        discrepancy = action.adjoint(observed - action(anchor))
        envelope = (anchor.abs().square() / energy(anchor)[:,None]).clamp_max(9.) - 1.
        waves = torch.stack((alternate-anchor,local/scale-anchor if self.priors is not None else observed-anchor,
                             discrepancy,anchor*envelope),dim=1) * scale[:,None]
        gate = ((self.severity(observed,variance)-self.clean_limit)/self.width).clamp(0.,1.)
        spectrum = spectral_blocks(waves) * gate[:,None,None,None,None,None]
        native_anchor = local if self.priors is None else anchor * scale
        return native_anchor, local, torch.cat((spectrum,1j*spectrum),dim=-1)

    def recover(self, raw):
        anchor, local, design = self.cues(raw)
        spectrum = (design * self.gains[None,:,:,None,None]).sum(-1)
        delta = from_spectral_blocks(spectrum)
        # Leave FP32 headroom for the norm reduction and recomputing (output - anchor).
        limit = EDIT_LIMIT * (1. - 32 * torch.finfo(anchor.real.dtype).eps)
        cap = limit * anchor.norm(dim=-1,keepdim=True)
        delta = delta * (cap/delta.norm(dim=-1,keepdim=True).clamp_min(1e-9)).clamp_max(1.)
        return anchor+delta, local, anchor, (delta.norm(dim=-1)/anchor.norm(dim=-1).clamp_min(1e-8))[:,None]

    def forward(self, received, *, return_parts=False, routing=ROUTING):
        paired = self.priors is not None
        if paired:
            if received.ndim!=3 or received.shape[1:]!=(2,256) or received.dtype!=torch.float32:
                raise ValueError('Expected native float32 WiSig IQ [B,2,256]')
            received = complex_iq(received)
        elif received.ndim!=2 or received.shape[-1]!=8192 or received.dtype!=torch.complex64:
            raise ValueError('Expected native complex64 LoRa IQ [B,8192]')
        if not len(received) or routing!=ROUTING:
            raise ValueError('Expected a nonempty registered native readout')
        output, local, anchor, dose = self.recover(received)
        waves = (output,local,anchor)
        if paired:
            waves = tuple(pair(w) for w in waves)
        return (*waves,dose) if return_parts else waves[0]
