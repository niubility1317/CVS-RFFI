"""Harmonic open-set training on complementary six-transmitter source galleries."""
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from .metrics import threshold
from .source import require
from .worker import array

PLANS = {f'{style}H{branch}{target}_e75':[branch=='View', target=='Role']
         for branch in ('','View') for style in ('tone','field') for target in ('Pool','Role')}
SCREENS = {k:['field' if k.startswith('field') else 'tone','Flip',1/16,16] for k in PLANS}
PARTS = ('t_proj','f_proj','pa_proj')
COEFFICIENTS = [.04,4.,.5]
COLUMNS = ['h_real_A','h_virtual_A','h_real_R','h_virtual_R','h_background_R',
           'h_pooled','h_measured','h_virtual','h_native_cost','h_branch_cost',
           'h_time_tau','h_frequency_tau','h_pa_tau','h_cost']


def harmonic(a,r):
    return 2*a*r/(a+r).clamp_min(1.e-12)


def loss_rates(real_a,virt_a,real_r,virt_r,background,role):
    a = (real_a+virt_a)/2
    # Six exact replacements (three of each kind) and 30 further absent radios.
    pooled = harmonic(a, ((real_r+virt_r)/2+5*background)/6)
    measured = harmonic(real_a, (real_r+background)/2)
    virtual = harmonic(virt_a, (virt_r+background)/2)
    cost = -.5*(measured.clamp_min(1.e-12).log()+virtual.clamp_min(1.e-12).log()) if role else -pooled.clamp_min(1.e-12).log()
    return cost, torch.stack((real_a,virt_a,real_r,virt_r,background,pooled,measured,virtual)).detach()


def one(z,tau,role):
    """Evaluate the same query both with its own entry and with that one entry replaced."""
    require(z.shape==(882,160) and -1<tau<1, 'Expected a full episode and a source threshold')
    scale = COEFFICIENTS[1]/max(1.-tau,.001)
    z = F.normalize(z,dim=1)
    rp = F.normalize(z[:30].reshape(6,5,160).mean(1),dim=-1).expand(12,-1,-1)
    vp = F.normalize(z[522:].reshape(12,6,5,160).mean(2),dim=-1)
    rq = z[30:48].reshape(6,3,160).transpose(0,1).repeat(4,1,1)
    vq = z[90:162].reshape(12,6,160)
    background = z[162:522].reshape(12,30,160)
    use = (torch.arange(12,device=z.device)[:,None]+torch.arange(6,device=z.device))%6 < 3
    ident = torch.eye(6,dtype=torch.bool,device=z.device)
    parts=[]
    for real in (use,~use):
        keep=real[...,None]
        gallery=torch.where(keep,rp,vp)
        alternate=torch.where(keep,vp,rp)
        query=torch.where(keep,rq,vq)
        own=(query*gallery).sum(-1)
        other=(query @ gallery.detach().transpose(1,2)).masked_fill(ident,-torch.inf).amax(-1)
        away=torch.maximum(other,(query*alternate.detach()).sum(-1))
        outsider=(background @ gallery.detach().transpose(1,2)).amax(-1)
        # An acceptance counts only if the correct device also beats the five competitors.
        a=torch.sigmoid(scale*(own-other.clamp_min(tau)))
        r=torch.sigmoid(scale*(tau-away))
        bg=torch.sigmoid(scale*(tau-outsider)).mean()
        parts.append(torch.stack(((a*real).sum()/36,(a*~real).sum()/36,
                                  (r*real).sum()/36,(r*~real).sum()/36,bg)))
    return loss_rates(*torch.stack(parts).mean(0).unbind(),role)


class Objective:
    def __init__(self,plan):
        require(plan in PLANS.values(),'Invalid source H objective')
        self.branch,self.role=plan
        self.tau=None
        self.history=[]

    def views(self,reader,iq,call):
        # The Phase1 training backbone returns a tensor in feature_only mode.
        # Capture the three projections directly, before the optional statistics residuals.
        outputs={k:[] for k in PARTS}
        with ExitStack() as stack:
            for name in PARTS:
                module=getattr(reader.core.id_backbone,name)
                stack.enter_context(module.register_forward_hook(
                    lambda _m,_i,value,key=name:outputs[key].append(value)))
            result=call()
        require(all(len(v)==1 and v[0].shape==(len(iq),160) for v in outputs.values()),
                'Expected one time, frequency and PA projection per source example')
        return result,tuple(outputs[name][0] for name in PARTS)

    @torch.no_grad()
    def calibrate(self,reader,clean):
        require(not reader.training and clean.shape==(6300,2,256), 'Threshold refresh requires ordered L only')
        pieces=[]
        for j in range(0,len(clean),128):
            x=torch.utils.dlpack.from_dlpack(clean[j:j+128]).to(next(reader.parameters()).device)
            _,v=self.views(reader,x,lambda:reader.features(x))
            pieces.append(v)
        self.tau=[threshold(array(torch.cat(v)).reshape(15,6,70,160)) for v in zip(*pieces)]
        require(all(-1<x<1 for x in self.tau),'Invalid L branch calibration')
        self.history.append(self.tau)

    def compute(self,native,tau,views):
        weight,_,fraction=COEFFICIENTS
        cost,values=one(native,tau,self.role)
        side=cost.new_zeros(())
        result=cost
        if self.branch:
            require(len(views)==3 and self.tau is not None, 'Missing side branches')
            side=torch.stack([one(v,t,self.role)[0] for v,t in zip(views,self.tau)]).mean()
            result=(1-fraction)*cost+fraction*side
        total=weight*result
        result_info=torch.stack([cost,side,*[cost.new_tensor(t) for t in (self.tau or [0.]*3)],total])
        return total,torch.cat((values,result_info.detach()))
