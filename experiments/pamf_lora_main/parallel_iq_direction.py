"""Parallel physical and real-gain proposals on the same native receiver state."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .dura_gain_stack import GAIN_RUN, power, shrink
from .dura_real_gain_fit import LORA_ACTION, LORA_GAIN, activate_wisig_archive, lora_prior
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_restoration.models import complex_iq, pair

MODES=('rms_select','direction_select','benefit_mix','benefit_orth','benefit_select')
READOUTS=('raw','strong','fixed_mix','fixed_orth',*MODES,'benefit_guarded')
SIGNED_MODES=('signed_rms','signed_benefit')
SIGNED_READOUTS=('raw','strong','fixed_mix','fixed_orth',*SIGNED_MODES,'signed_guarded',
                 'signed_rms_matched','signed_benefit_matched')
ROBUST_MODES=('robust_floor','robust_shape')
ROBUST_READOUTS=('raw','strong','fixed_mix','fixed_orth','frozen_signed_guarded',
                 *ROBUST_MODES,'robust_floor_guarded','robust_shape_guarded')
DOSE_MODES=('dose_grid',)
DOSE_READOUTS=('raw','strong','fixed_mix','fixed_orth','frozen_signed_guarded',*DOSE_MODES,'dose_grid_guarded')
SHAPE_WEIGHT=.25


def signed_actions(proposals):
    a,b=proposals.unbind(1)
    return torch.stack((a,-a,b,-b),1)



def candidate_actions(proposals,profile):
    if profile=='unsigned':
        return proposals
    signed=signed_actions(proposals)
    if profile=='dose':
        return torch.cat((.25*signed,.625*signed,signed),1)
    return signed


class Fork:
    """WiSig retains original stage-two CG, LoRa retains its native in-phase gain."""
    def __init__(self,project,side):
        from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
        from experiments.cric_dura_comparison.io import read

        self.side=side
        numerical_policy()
        release=project/'releases'
        activate(read(release/f'{GAIN_RUN}-release'/'runtime.json'))
        if side=='wisig':
            import experiments
            experiments.__path__.insert(0,str(release/'pamf_stage2_inference_20261021_r01'/'experiments'))
            from experiments.pamf_stage2_inference import design, runtime
            settings=SimpleNamespace(parent_run=project/'runs'/design.PARENT_RUN,
                                     parent_action=project/'runs'/design.ACTION_RUN)
            runtime.validate_source(settings)
            self.dura,_=runtime.load_model(settings,'cuda:0')
        else:
            old=release/f'{LORA_GAIN}-release'
            activate_wisig_archive(old)
            activate_wisig_archive(type(project)(read(old/'runtime.json')['w24_release_root']))
            _,contract,self.gain=lora_prior(project)
            from . import w24_native_training as native
            self.r07=native.dura_model(project/'runs'/LORA_ACTION,contract,'cuda:0',stage='raw_r07').eval()
            self.r07.requires_grad_(False)

    @torch.no_grad()
    def __call__(self,y):
        if self.side=='wisig':
            from experiments.pamf_r46_cuda_graph import program as original
            from experiments.pamf_r65_inference.program import reused_map

            received=pair(y)
            coarse=self.dura.frozen.coarse(received)
            action,var=original.estimate(self.dura.frozen.estimator,received,coarse)
            cur=complex_iq(coarse)
            logvar=(var.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,y.shape[-1])
            for stage,net in enumerate(self.dura.prior):
                pred=action(cur)
                r=y-pred
                adj=action.adjoint(r)
                innovation=pair(adj)
                innovation=innovation/(innovation.square().mean((1,2),keepdim=True)+1e-6).sqrt()
                prior=complex_iq(coarse+SCALE*net(torch.cat((received,coarse,pair(cur),innovation,logvar),1)))
                final=reused_map(action,prior,cur,var[:,None],adj)
                if stage==0:
                    cur=final
            # The signed complex proposal is built from the stage-two measurement residual.
            # A positive Wiener-style frequency weight provides the starting spectral direction.
            sh=(8,y.shape[-1]//8)
            f=lambda w:torch.fft.fft(w.unflatten(-1,sh),norm='ortho')
            fs,fr=f(pred),f(r)
            w=fs.abs().square()/(fs.abs().square()+fr.abs().square()+var[:,None,None]).clamp_min(1e-8)
            r_gain=torch.fft.ifft(w*fr,norm='ortho').flatten(-2)
            target=cur+shrink(action.adjoint(r_gain),y,.13)
            return y,cur,final,target,r
        from experiments.pamf_uncertainty_restore.models import weighted_map
        # Both proposals start at the original LoRa gain model's native coarse waveform.
        cur=self.gain(y,coarse_only=True)
        final=self.gain(y)
        norm=power(y).clamp_min(1e-12).sqrt()
        observed=y/norm
        core=cur/norm
        _,action,var=self.r07.estimate(pair(observed))
        r=observed-action(core)
        physical=weighted_map(action,observed,core,var,steps=2,initial=core)*norm
        target=cur+shrink(physical-cur,y,.13)
        return y,cur,final,target,r*norm

    @torch.no_grad()
    def smoke(self,y):
        _,cur,reference,alternative,_=self(y)
        if self.side=='wisig':
            from experiments.pamf_stage2_inference.program import outputs
            expected=complex_iq(outputs(self.dura,pair(y),reuse=True)[0])
        else:
            expected=self.gain(y)
        torch.testing.assert_close(reference,expected,rtol=2e-5,atol=3e-6)
        if not all(bool(torch.isfinite(q).all()) for q in (cur,reference,alternative)):
            raise ValueError('Native parallel directions must be finite')


def product(a,b):
    return (a*b.conj()).real.mean(-1,keepdim=True)


def block(w,n):
    return w.unflatten(-1,(-1,n))


def geometry(data):
    y,cur,base,alt,r=data
    n=32 if y.shape[-1]<=512 else 128
    y,cur,base,alt,r=(block(q,n) for q in data)
    scale=power(y.flatten(-2)).clamp_min(1e-9).sqrt()[:,None]
    c=base-cur
    d=alt-cur
    cc=power(c).clamp_min(1e-10)
    agreement=product(c,d)/(cc*power(d).clamp_min(1e-10)).sqrt()
    orth=d-product(d,c)/cc*c
    pair=(alt-base,orth)
    # Match the two proposed edit doses before supervising direction preference.
    norms=tuple(power(q).sqrt() for q in pair)
    max_rms=.065*scale
    dose=torch.minimum(torch.minimum(*norms),max_rms)
    proposals=torch.stack([q*(dose/nrm.clamp_min(1e-10)) for q,nrm in zip(pair,norms,strict=True)],1)
    # Keep individual proposals available where their peer has no measurable update.
    paired_valid=(dose>1e-5*scale)[:,None]
    bounded=torch.stack([q*(max_rms/nrm.clamp_min(1e-10)).clamp_max(1) for q,nrm in zip(pair,norms,strict=True)],1)
    proposals=torch.where(paired_valid,proposals,bounded)
    spectral_r=torch.fft.fft(r,norm='ortho').abs().square()
    features=[(power(q)/scale.square()).clamp_min(1e-10).log().clamp(-23,8)/8
              for q in (y,base,cur,c,d,r,*pair)]
    features += [agreement, product(r,y)/(power(r).clamp_min(1e-10)*power(y).clamp_min(1e-10)).sqrt(),
                 (spectral_r[...,:4].mean(-1,keepdim=True)/power(r).clamp_min(1e-8)).clamp(0,6)/6,
                 (spectral_r[...,n//4:n//2].mean(-1,keepdim=True)/power(r).clamp_min(1e-8)).clamp(0,6)/6]
    return torch.cat(features,dim=-1).transpose(1,2),base,proposals


class Selector(nn.Module):
    def __init__(self,width=64,options=2):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(12,width,5,padding=2),nn.SiLU(),
            nn.Conv1d(width,width,5,padding=4,dilation=2),nn.SiLU(),
            nn.Conv1d(width,width,3,padding=1),nn.SiLU())
        self.logits=nn.Conv1d(width,options+1,1)
        self.utility=nn.Conv1d(width,options,1)
        nn.init.zeros_(self.logits.weight)
        with torch.no_grad():
            self.logits.bias.zero_()
            self.logits.bias[0]=2.

    def forward(self,features,proposals,mode):
        c=self.body(features)
        logits=self.logits(c)
        utility=self.utility(c)
        if mode=='benefit_mix':
            probs=logits[:,:2].softmax(1)[:,1:2]
            edit=.8*(probs[...,None]*proposals[:,:1]).sum(1)
        elif mode=='benefit_orth':
            probs=logits[:,(0,2)].softmax(1)[:,1:2]
            edit=.8*(probs[...,None]*proposals[:,1:]).sum(1)
        else:
            probs=logits.softmax(1)[:,1:]
            edit=.8*(probs[...,None]*proposals).sum(1)
        return edit,logits,utility


def rank_target(base,residuals,target,norm):
    # Positive score is the actual reduction in paired squared target error.
    need=target-base
    return (2*product(residuals,need[:,None])-power(residuals)).squeeze(-1)/norm[:,None]


def aligned_reference(base,x):
    n=base.shape[-1]
    ref=block(x,n)
    ref_power=power(ref.flatten(-2)).clamp_min(1e-9)[:,None]
    corr=(ref.flatten(-2).conj()*base.flatten(-2)).mean(-1,keepdim=True)
    rotation=torch.where(corr.abs()>1e-8,corr/corr.abs().clamp_min(1e-8),torch.ones_like(corr))
    return ref*rotation[:,None]*(power(base.flatten(-2)).clamp_min(1e-9)[:,None]/ref_power).sqrt()


def local_shape(w,level):
    magnitude=power(w).clamp_min(1e-9)
    covariances=[(w[...,lag:]*w[...,:-lag].conj()).mean(-1,keepdim=True)/magnitude
                 for lag in (1,4,8)]
    return torch.cat(((magnitude/level).clamp_min(1e-8).log().clamp(-12,8)*.25,
                      *(component for cov in covariances for component in (cov.real,cov.imag))),-1)


def shape_worsening(base,edit,target,level):
    reference=local_shape(target,level)
    before=(local_shape(base,level)-reference).square().mean(-1)
    after=(local_shape(base+edit,level)-reference).square().mean(-1)
    return F.relu(after-before)


def guarded_action(logits,utility,proposals,threshold,*,fixed_dose=False):
    allowed=utility>threshold
    best=utility.argmax(1,keepdim=True)
    ranks=torch.arange(proposals.shape[1],device=utility.device)[None,:,None]
    allowed=allowed&(ranks==best)
    weights=allowed if fixed_dose else logits.softmax(1)[:,1:]*allowed
    return .8*(weights[...,None]*proposals).sum(1),allowed.any(1)


def guarded_cost(head,data,mode,threshold):
    features,base,proposals,x,y,clean=data
    _,logits,utility=head(features,proposals,mode)
    edit,_=guarded_action(logits,utility,proposals,threshold,fixed_dose=mode=='dose_grid')
    target=aligned_reference(base,x)
    level=power(y).clamp_min(1e-8)[:,None]
    gain=rank_target(base,edit[:,None],target,(power(target-base)+.003*level).squeeze(-1)).squeeze(1)
    risk=-gain+.75*F.relu(-gain)
    if mode=='robust_shape':
        risk=risk+SHAPE_WEIGHT*shape_worsening(base,edit,target,level)
    keep=(power(edit)/(.01*level)).squeeze(-1)
    return torch.where(clean,.8*keep,risk).mean()


def objective(head,features,base,proposals,x,y,clean,mode,*,wave_only=False):
    target=aligned_reference(base,x)
    level=power(y).clamp_min(1e-8)[:,None]
    edit,logits,utility=head(features,proposals,mode)
    need=target-base
    norm=(power(need)+.003*level).clamp_min(1e-8)
    practical=(~clean).float()
    wave=(power(edit-need)/norm).mean(1)
    keep=(power(edit)/(.01*level)).mean(1)
    loss=(practical*wave+.8*clean*keep).mean()
    if mode in ('rms_select','signed_rms') or wave_only:
        return loss
    along=product(edit,need)
    need_power=power(need).clamp_min(1e-9)
    wrong_direction=F.relu(-along)/norm
    orthogonal=(power(edit)-along.square()/need_power).clamp_min(0)/norm
    delta=(2*along-power(edit))/norm
    nonbeneficial=F.relu(-delta)
    loss=loss+(practical*(1.25*wrong_direction+.9*orthogonal+.75*nonbeneficial).mean(1)).mean()
    if mode=='direction_select':
        return loss
    if mode=='robust_shape':
        loss=loss+SHAPE_WEIGHT*(practical*shape_worsening(base,edit,target,level).mean(1)).mean()
    with torch.no_grad():
        expected=rank_target(base,.8*proposals,target,norm.squeeze(-1)).clamp(-3,3)
        if mode=='robust_shape':
            degradation=shape_worsening(base[:,None],.8*proposals,target[:,None],level[:,None])
            expected=expected-SHAPE_WEIGHT*degradation
        expected=torch.where(clean[:,None],-power(.8*proposals).squeeze(-1)/(.01*level.squeeze(-1))[:,None],expected)
        allowed=(0,1) if mode=='benefit_mix' else ((0,2) if mode=='benefit_orth' else tuple(range(logits.shape[1])))
        logits_target=torch.cat((torch.full_like(expected[:,:1],.015),expected),1)
        choice=(logits_target[:,allowed]/.09).softmax(1)
    preference=-(choice*logits[:,allowed].log_softmax(1)).sum(1).mean()
    if mode=='robust_floor':
        error=expected-utility
        calibration=torch.maximum(.25*error,-.75*error).mean()
    else:
        calibration=F.smooth_l1_loss(utility,expected,beta=.15)
    loss=loss+.30*preference+.28*calibration
    if mode=='signed_benefit' or mode in (*ROBUST_MODES,*DOSE_MODES):
        # Separate the sign alternatives by their actual relative benefit,
        # including when their waveform average would simply cancel.
        margin=logits_target[:,:,None,:]-logits_target[:,None,:,:]
        predicted=logits[:,:,None,:]-logits[:,None,:,:]
        signal=(margin>.035).detach()
        ordering=(F.relu(.12-predicted)*signal).sum()/signal.sum().clamp_min(1)
        loss=loss+.2*ordering
    return loss
