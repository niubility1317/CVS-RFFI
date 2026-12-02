"""Learn a common correction of the finished native IQ, with an output trust radius."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.unified_inherited_fusion import rms
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_observable_repair import align_unit
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


WINDOW = 32
RMS_LIMIT = .04
DIRECTIONS = 4


class FinalFusionContext(NamedTuple):
    reference: torch.Tensor
    staged: torch.Tensor
    scale: torch.Tensor
    basis: torch.Tensor
    features: torch.Tensor


def block_mean(values):
    return values.unflatten(-1, (-1, WINDOW)).mean(-1)


def cap_output(reference, scale, normalized_edit):
    edit = normalized_edit * (RMS_LIMIT / rms(normalized_edit)).clamp_max(1.)
    return reference + scale*edit


class FinalResidualHead(nn.Module):
    """Combine four available directions without changing the timing or sample format."""

    def __init__(self):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv1d(4+3*DIRECTIONS, 32, 3, padding=1), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv1d(32, 24, 3, padding=4, dilation=4), nn.SiLU(),
            zero_output(nn.Conv1d(24, 2*DIRECTIONS, 1)),
        )

    def prepare(self, received, reference, alternate, staged):
        scale = rms(reference)
        anchor, half = reference/scale, staged/scale
        aligned_other = align_unit(alternate,anchor)
        aligned_raw = align_unit(received,anchor)
        before = torch.cat((anchor[:,:1],anchor[:,:-1]),dim=-1)
        after = torch.cat((anchor[:,1:],anchor[:,-1:]),dim=-1)
        directions = torch.stack((half-anchor,aligned_other-anchor,aligned_raw-anchor,
                                  .5*(before+after)-anchor),dim=1)
        basis = directions/rms(directions).clamp_min(.10)
        relation = block_mean(basis*anchor[:,None].conj())
        powers = [block_mean(wave.abs().square()).log1p() for wave in (anchor,half,aligned_other,aligned_raw)]
        magnitude = block_mean(directions.abs().square()).log1p()
        features = torch.cat((torch.stack(powers,dim=1),magnitude,relation.real,relation.imag),dim=1).clamp(-8.,8.)
        return FinalFusionContext(reference,staged,scale,basis,features)

    def render(self, context):
        real,imag = (.15*self.mix(context.features).tanh()).chunk(2,dim=1)
        real = F.interpolate(real,size=context.reference.shape[-1],mode='linear',align_corners=False)
        imag = F.interpolate(imag,size=context.reference.shape[-1],mode='linear',align_corners=False)
        common = (torch.complex(real,imag)*context.basis).sum(1)
        reference = context.reference/context.scale
        amplitude = reference.abs()
        phase = reference/amplitude.clamp_min(1.e-8)
        radial = (common*phase.conj()).real.clamp(-.45*amplitude,.45*amplitude)*phase
        return (cap_output(context.reference,context.scale,radial),
                cap_output(context.reference,context.scale,common))


class NativeFinalResidualFusion(nn.Module):
    """Run the frozen native branches and learn only the final output correction."""

    def __init__(self, backbone, staged, anchor):
        super().__init__()
        if anchor not in (1,2):
            raise ValueError('Expected the lawful source-derived strong branch')
        self.backbone = backbone.eval().requires_grad_(False)
        self.staged = staged.eval().requires_grad_(False)
        self.head = FinalResidualHead()
        self.register_buffer('physical_reference',torch.tensor(anchor==2))

    def context(self, received, reference, alternate):
        staged,valid = self.staged.selected(received)
        return self.head.prepare(received,reference,alternate,staged),valid

    def cached_readouts(self, received, reference, alternate):
        context,valid = self.context(received,reference,alternate)
        radial,complex_edit = self.head.render(context)
        return radial,complex_edit,valid & radial.isfinite().all() & complex_edit.isfinite().all()

    def forward(self, received):
        validate_native_iq(received)
        paired = received.ndim==3
        raw = complex_iq(received) if paired else received
        branches,valid = self.backbone.accelerated_branches(raw)
        reference = torch.where(self.physical_reference,branches.posterior,branches.local)
        alternate = torch.where(self.physical_reference,branches.local,branches.posterior)
        _,restored,okay = self.cached_readouts(raw,reference,alternate)
        if not bool(valid & okay):
            raise FloatingPointError('Invalid final native IQ restoration')
        return pair(restored) if paired else restored
