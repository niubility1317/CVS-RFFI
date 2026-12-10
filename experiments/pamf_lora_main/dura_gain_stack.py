"""Stack frozen same-domain DURA and real-gain parents without changing their input contracts."""

from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from .dura_real_gain_fit import LORA_ACTION, LORA_GAIN, activate_wisig_archive, lora_prior, wisig_real_prior
from .dura_real_gain_screen import load_gain, packet_scale
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_restoration.models import complex_iq, pair

GAIN_RUN='20261128-phase1-dura-realgain-crossdata-s2026112845-r02'
RAW_NAMES=('raw','dura','real_gain','dura_then_gain','gain_then_dura','inside_fixed')
MODES=('tail','head','interleaved','agreement')
READOUTS=(*RAW_NAMES,*MODES)


def power(value):
    return value.abs().square().mean(-1,keepdim=True)


def shrink(change, observed, amount=.15):
    cap=amount*power(observed).clamp_min(1e-10).sqrt()
    return change*(cap/power(change).clamp_min(1e-10).sqrt()).clamp_max(1.)


class Parents:
    def __init__(self,project,side):
        from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
        from experiments.cric_dura_comparison.io import read

        self.side=side
        numerical_policy()
        rt=read(project/'releases'/f'{GAIN_RUN}-release'/'runtime.json')
        activate(rt)
        if side=='wisig':
            import experiments
            version=project/'releases'/'pamf_stage2_inference_20261021_r01'/'experiments'
            experiments.__path__.insert(0,str(version))
            from experiments.pamf_stage2_inference import design, runtime
            config=SimpleNamespace(parent_run=project/'runs'/design.PARENT_RUN,
                                   parent_action=project/'runs'/design.ACTION_RUN)
            runtime.validate_source(config)
            self.dura,self.proof=runtime.load_model(config,'cuda:0')
            self.packet=wisig_real_prior(project)
            self.amplitude=load_gain(project/'runs'/GAIN_RUN,'wisig',real=True)
        else:
            loc=project/'releases'/f'{LORA_GAIN}-release'
            activate_wisig_archive(loc)
            activate_wisig_archive(Path(read(loc/'runtime.json')['w24_release_root']))
            _,contract,self.amplitude=lora_prior(project)
            from . import w24_native_training as native
            self.dura=native.dura_model(project/'runs'/LORA_ACTION,contract,'cuda:0').eval().requires_grad_(False)

    def gain(self,y):
        if self.side=='lora':
            return self.amplitude(y)
        scale=packet_scale(y)
        measured,prior,group_scale=self.packet(y/scale)
        return ((prior+self.amplitude(measured,prior))*group_scale).flatten(-2)*scale

    def dura_stages(self,raw,insert=False):
        if self.side=='wisig':
            from experiments.pamf_r46_cuda_graph import program as original
            from experiments.pamf_r65_inference.program import reused_map
            scale=torch.ones_like(raw.real[:,:1])
            observed=raw
            received=pair(observed)
            coarse=self.dura.frozen.coarse(received)
            action,variance=original.estimate(self.dura.frozen.estimator,received,coarse)
            priors=self.dura.prior
            def solve(proposal,current,adjoint):
                return reused_map(action,proposal,current,variance[:,None],adjoint)
        else:
            from experiments.pamf_uncertainty_restore.models import weighted_map
            scale=power(raw).clamp_min(1e-12).sqrt()
            observed=raw/scale
            received=pair(observed)
            coarse,action,variance=self.dura.estimate(received)
            priors=self.dura.priors
            def solve(proposal,current,adjoint):
                return weighted_map(action,observed,proposal,variance[:,None].expand_as(observed.real),
                                    steps=2,initial=current)
        x=complex_iq(coarse)
        logvar=(variance.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,len(raw[0]))
        ordinary,modified=None,None
        for i,prior in enumerate(priors):
            residual=action.adjoint(observed-action(x))
            innovation=pair(residual)
            innovation=innovation/(innovation.square().mean((1,2),keepdim=True)+1e-6).sqrt()
            proposal=complex_iq(coarse+SCALE*prior(torch.cat((received,coarse,pair(x),innovation,logvar),1)))
            if insert and i+1==len(priors):
                native=x*scale
                correction=shrink(self.gain(native)-native,raw,.12)
                modified=solve(proposal+.5*correction/scale,x,residual)*scale
            x=solve(proposal,x,residual)
        ordinary=x*scale
        return ordinary,modified

    def branches(self,y):
        dura,inside=self.dura_stages(y,insert=True)
        gain=self.gain(y)
        return y,dura,gain,self.gain(dura),self.dura_stages(gain)[0],inside

    def check(self,y):
        from experiments.pamf_restoration.models import complex_iq,pair
        if self.side=='wisig':
            from experiments.pamf_stage2_inference.program import outputs
            expected=complex_iq(outputs(self.dura,pair(y),reuse=True)[0])
        else:
            expected=self.dura(y)
        actual=self.dura_stages(y)[0]
        torch.testing.assert_close(actual,expected,rtol=2e-5,atol=3e-6)
        if not all(bool(v.isfinite().all()) for v in self.branches(y)):
            raise FloatingPointError('Frozen cascades must return finite native IQ')


class Fusion(nn.Module):
    def __init__(self,side,mode,width=32):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.side=side
        self.mode=mode
        self.net=nn.Sequential(nn.Conv1d(10,width,7,padding=3,padding_mode='circular'),nn.SiLU(),
                               nn.Conv1d(width,width,9,padding=8,dilation=2,padding_mode='circular'),nn.SiLU(),
                               nn.Conv1d(width,1,3,padding=1,padding_mode='circular'))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias,-2.)

    def forward(self,y,dura,gain,tail,head,inside):
        if self.mode=='agreement':
            parent,alternate=(dura,gain) if self.side=='wisig' else (gain,dura)
            base_a=alternate-parent
            # Two separate orderings corroborate the proposed displacement.
            base_b=inside-dura if self.side=='wisig' else tail-gain
            direction,partner=base_a,base_b
        else:
            parent=dura
            direction={'tail':tail,'head':head,'interleaved':inside}[self.mode]-dura
            partner=gain-y
        n=y.shape[-1]//8
        norm=power(y).clamp_min(1e-8).sqrt()
        def spectrum(x):
            return torch.fft.fft((x/norm).unflatten(-1,(8,n)),norm='ortho')
        obs,anchor,delta,other=(spectrum(x) for x in (y,parent,direction,partner))
        local=tuple(v.abs().square() for v in (obs,anchor,delta,other))
        common=tuple(v.mean(1,keepdim=True).expand_as(v) for v in local[1:3])
        cross=delta*other.conj()/(delta.abs()*other.abs()).clamp_min(1e-6)
        frame=anchor*obs.conj()/(anchor.abs()*obs.abs()).clamp_min(1e-6)
        feats=torch.stack((*[z.log1p() for z in (*local,*common)],cross.real,cross.imag,frame.real,frame.imag),2)
        score=self.net(feats.flatten(0,1)).squeeze(1).unflatten(0,delta.shape[:2])
        gain=.70*score.sigmoid()
        if self.mode=='agreement':
            gain=gain*((cross.real-.15)/.85).clamp(0.,1.)
        change=torch.fft.ifft(gain*delta,norm='ortho').flatten(-2)*norm
        return parent+shrink(change,y,.10)


def objective(pred,parent,y,x,clean):
    ref_power=power(x).clamp_min(1e-8)
    cross=(x.conj()*parent).mean(-1,keepdim=True)
    align=torch.where(cross.abs()>1e-8,cross/cross.abs().clamp_min(1e-8),torch.ones_like(cross))
    target=x*align*(power(parent).clamp_min(1e-8)/ref_power).sqrt()
    delta=pred-parent
    noise=(power(y-target)+.05*ref_power).clamp_min(1e-8)
    residual=power(pred-target)/noise
    damage=power(delta)/noise
    fingerprint=torch.fft.fft(pred-target,norm='ortho').abs().square()
    denominator=.05*ref_power+torch.fft.fft(target,norm='ortho').abs().square()
    shape=(fingerprint/denominator).log1p().mean(-1,keepdim=True)
    return ((~clean)*(residual+.10*shape+.20*damage)+clean*(1.8*damage+.15*residual)).mean()
