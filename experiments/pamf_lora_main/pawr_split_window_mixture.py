"""Train channel-evidence corrections and mix independently fitted branch updates per window."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_local_direction_refine as local


native, q = local.native, local.q
SEED, BRANCH_STEPS, MIX_STEPS = 2026121743, 1200, 1800
DOSES, RATES = (.003,.006), native.RATES
MIXES = ("observed", "paired", "complement")
ARMS = native.ARMS
FEATURES = 7


class ContextAdapter(nn.Module):
    """Bound each native update with local evidence and a wider context."""

    def __init__(self, inputs, outputs, *, circular=False):
        super().__init__()
        padding = "circular" if circular else "zeros"
        self.input = nn.Conv1d(inputs,24,5,padding=2,padding_mode=padding)
        self.short = nn.Conv1d(24,24,5,padding=2,padding_mode=padding)
        self.long = nn.Conv1d(24,24,5,padding=12,dilation=6,padding_mode=padding)
        self.gate = nn.Conv1d(48,24,1)
        self.output = nn.Conv1d(24,outputs,3,padding=1,padding_mode=padding)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        x = F.silu(self.input(x))
        short = F.silu(self.short(x))
        wide = F.silu(self.long(x))
        trust = self.gate(torch.cat((short,wide),1)).sigmoid()
        return self.output(trust * short + (1.-trust) * wide)


def adapters():
    return nn.ModuleDict({
        "dura_early": ContextAdapter(11,2),
        "dura_late": ContextAdapter(11,3),
        "gain_early": ContextAdapter(8,1,circular=True),
        "gain_late": ContextAdapter(8,2,circular=True),
    }).cuda()


def stage_basis(y, reference, end, mid, width):
    level = q.eq.power(y).sqrt().clamp_min(1e-7)
    ref = reference.unflatten(-1,(-1,width))
    phase = ref/ref.abs().clamp_min(1e-7)
    out = []
    for early_mode, late_mode in ((0,0),(1,2)):
        stages = []
        for branch in (0,1):
            early = q.stage.relative_stage(reference,y,mid[:,early_mode,branch],width,level)
            late = q.stage.relative_stage(reference,mid[:,late_mode,branch],end[:,late_mode,branch],width,level)
            stages.append(torch.stack((*local.projections(early,phase),*local.projections(late,phase)),dim=2))
        basis = torch.stack(stages,dim=2)
        usable = q.eq.power(basis).sqrt()>1e-5*level[:,None,None,None]
        out.append((q.eq.unit_direction(basis)*usable[...,None],usable))
    return out


def correlations(a,b):
    return (a.conj()*b).real.mean(-1)


def gram(basis):
    return (basis @ basis.conj().transpose(-1,-2)).real/basis.shape[-1]


def linear_measurement(basis, receiver):
    """Approximate the fitted receive operator by its within-window part."""
    h = receiver[:, :, None, None]
    left = F.pad(basis[..., :-1],(1,0))
    right = F.pad(basis[..., 1:],(0,1))
    length = basis.shape[1]*basis.shape[-1]
    time = torch.linspace(-1.,1.,length,device=basis.device).reshape(1,basis.shape[1],1,1,basis.shape[-1])
    return left*h[...,0]+basis*(h[...,1]+time*h[...,3])+right*h[...,2]


@torch.no_grad()
def features(y, reference, basis, usable):
    width = basis.shape[-1]
    h,error,drift = q.cg.cross.crossfit(y,reference,width)
    signal = q.eq.power(y.unflatten(-1,(-1,width))).sqrt().clamp_min(1e-5)
    residual = error.unflatten(-1,(-1,width))
    error_rms = q.eq.power(residual).sqrt().clamp_min(1e-5)
    measured = linear_measurement(basis,h.unflatten(1,(-1,width)))
    physical = correlations(measured,residual[:,:,None,None])/signal[:,:,None,None]
    sensitivity = q.eq.power(measured).sqrt().clamp_min(1e-5)
    normalized = physical/sensitivity/(error_rms/signal)[:,:,None,None]
    signed = normalized.clamp(-1.,1.)*usable
    smooth = F.avg_pool1d(signed.permute(0,2,3,1).flatten(1,2),3,stride=1,padding=1,count_include_pad=False)
    smooth = smooth.unflatten(1,(2,4)).permute(0,3,1,2)
    level = (error_rms/signal).log().clamp(-7.,4.)
    joined = torch.stack((signed,smooth,(sensitivity+.01).log().clamp(-5.,3.),signed.abs(),
        level[:,:,None,None].expand_as(signed),drift[:,None,None,None].expand_as(signed),usable.float()),-1)
    input_gram = gram(basis.flatten(2,3))
    received_gram = gram(measured.flatten(2,3))
    return joined, input_gram, received_gram, physical.flatten(2,3), signal


class Mixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.component = nn.Sequential(nn.LayerNorm(FEATURES),nn.Linear(FEATURES,24),nn.SiLU(),nn.Linear(24,2))
        nn.init.zeros_(self.component[-1].weight)
        nn.init.zeros_(self.component[-1].bias)

    def forward(self, value):
        return .36*self.component(value).tanh()


def qform(coeff, matrix):
    return ((coeff @ matrix)*coeff).sum(-1)


def norm_coeff(coeff, matrix):
    return coeff / qform(coeff,matrix).clamp_min(1e-10).sqrt()[...,None]


def coefficient(model,data):
    f,g,h,grad = data
    s = f[...,0]+.27*f[...,1]
    identity = torch.zeros_like(s)
    if model is not None:
        signed, identity = model(f).unbind(-1)
        s=s+signed
    available=f[...,-1]>.5
    score=(5.*s.abs()+identity).masked_fill(~available,-50.)
    within=(score.softmax(-1)*(7.*s).tanh())*available
    d, a = within.unbind(2)
    sub = torch.stack((F.pad(d,(0,4)),F.pad(a,(4,0))),2)
    sub = norm_coeff(sub,g)
    energy = sub @ h @ sub.transpose(-1,-2)
    evidence = (sub*grad[:,:,None]).sum(-1)
    ridge = .12*energy.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(.02)
    u,v = energy.diagonal(dim1=-2,dim2=-1).unbind(-1)
    u,v = u+ridge,v+ridge
    cross = energy[...,0,1]
    x,y = evidence.unbind(-1)
    denominator = (u*v-cross.square()).clamp_min(1e-8)
    beta = torch.stack(((v*x-cross*y)/denominator,(u*y-cross*x)/denominator),-1)
    weight = F.softplus(6.*beta.clamp(-3.,3.))/6.
    joint = norm_coeff((sub*weight[...,None]).sum(2,keepdim=True),g)
    return torch.cat((joint,sub),dim=2),weight/(weight.sum(-1,keepdim=True).clamp_min(1e-8))


@torch.no_grad()
def reception(y,state,adapted):
    end,mid = native.traces(state[0],adapted,y)
    refs,menu,_,_,s,a,clean=q.observe(y,lambda _: (end[:,0],mid[:,0]),*state[1:])
    ref=refs[:,1]
    width=y.shape[-1]//s.shape[-1]
    (old,_),(new,valid)=stage_basis(y,ref,end,mid,width)
    f,g,h,grad,scale=features(y,ref,new,valid)
    return refs,menu[:,2],old,new,(f,g,h,grad),scale,s,a[:,1],clean


@torch.no_grad()
def training_cache(project,side,bank,rows,state,adapted,batch):
    clean = bank["clean"][rows.tolist()]
    data = []
    for view,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        if view==0:
            continue
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            refs,_,_,basis,matrices,scale,mask,*_=reception(y,state,adapted)
            ref=refs[:,1]
            width=basis.shape[-1]
            target,quality=local.align_pair(clean[i:i+len(y)].cuda(),ref,width)
            need=(target-ref.unflatten(-1,(-1,width)))/scale[...,None]
            expected=correlations(basis.flatten(2,3),need[:,:,None]).clamp(-3.,3.)
            valid=matrices[0][...,-1].sum(-1).gt(0).all(2)
            weight=mask*valid*((quality-.16)/.49).clamp(0.,1.)
            data.append(tuple(t.cpu() for t in (*matrices,expected,weight)))
        print("PAWR_WINDOW_MIXTURE_FIT_CACHE",side,view,len(rows),flush=True)
    packed=tuple(torch.cat(v) for v in zip(*data,strict=True))
    active=(packed[-1]>0).any(1)
    if not bool(torch.isfinite(packed[-1]).all() and active.any()):
        raise ValueError("Expected valid window weights from the same-side training pairs")
    print("PAWR_WINDOW_MIXTURE_FIT_SUPPORTED",side,int(active.sum()),len(active),flush=True)
    return tuple(x[active] for x in packed)


def train_models(data,side):
    fits = nn.ModuleDict({key:Mixture() for key in MIXES[1:]}).cuda()
    for key, model in fits.items():
        optimizer = torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.01)
        rng = torch.Generator().manual_seed(SEED)
        for step in range(1,MIX_STEPS+1):
            ids = torch.randint(len(data[0]),(56,),generator=rng)
            f,g,h,grad,truth,weight=(a[ids].cuda() for a in data)
            c,_=coefficient(model,(f,g,h,grad))
            effect=(c*truth[:,:,None]).sum(-1)
            benefit=effect[:,:,0]
            safe=effect[:,:,1:].amax(2)
            rx=(c[:,:,0]*grad).sum(-1)-(max(DOSES)/2.)*qform(c[:,:,:1],h).squeeze(2)
            objective=F.softplus(-3.*benefit)+.32*F.softplus(-2.*rx)
            if key=="complement":
                objective=objective+.85*F.softplus(5.*(safe-benefit)+.09)
            loss=(objective*weight).sum()/weight.sum().clamp_min(1)+.08*model(f).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            if step in (1,600,1200,MIX_STEPS):
                if not bool(loss.isfinite()):
                    raise ValueError("Invalid window mixture loss")
                print("PAWR_WINDOW_MIXTURE_FIT",side,key,step,float(loss.detach()),flush=True)
    return fits.eval().requires_grad_(False)


def weighted_basis(coeff,basis):
    # A branch replacement uses identical mixing coefficients, then restores the shared dose.
    return (coeff[...,None]*basis.flatten(2,3)).sum(-2)


def branch_proposals(old,new,data,model):
    coeff,ratio=coefficient(model,data)
    both=coeff[:,:,0]
    waves=(weighted_basis(both,old),
        weighted_basis(both,torch.stack((new[:,:,0],old[:,:,1]),2)),
        weighted_basis(both,torch.stack((old[:,:,0],new[:,:,1]),2)),
        weighted_basis(both,new),weighted_basis(coeff[:,:,1],new),weighted_basis(coeff[:,:,2],new))
    return torch.stack(waves,1),ratio


@torch.no_grad()
def waveforms(refs,physical,old,new,data,scale,support,models):
    ref=refs[:,1]
    width=new.shape[-1]
    ref_block=ref.unflatten(-1,(-1,width))
    all_wave, ratios = [], []
    for name in MIXES:
        wave,ratio=branch_proposals(old,new,data,models[name] if name in models else None)
        all_wave.append(wave)
        ratios.append(ratio)
    basis=torch.stack(all_wave,1)
    units=q.eq.unit_direction(basis)
    normalized=(physical-ref).unflatten(-1,(-1,width))/(q.DOSE*scale[...,None])
    support=support&(q.eq.power(basis)>1e-12).all(2).all(1)
    cap=q.eq.AMP_CAP*ref_block.abs()+1e-8
    worst=max(DOSES)*scale
    safe=(units.abs()*worst[:,None,None,:,None]<=cap[:,None,None]).all(-1).all(2).all(1)
    safe=safe & (normalized.abs()*worst[...,None]<=cap).all(-1)
    common=support&safe
    doses=units.real.new_tensor(DOSES)
    radius=doses[None,:,None]*scale[:,None]*common[:,None]
    out=ref[:,None,None,None]+(units[:,None]*radius[:,:,None,None,:,None]).flatten(-2)
    split=ref[:,None]+(normalized[:,None]*radius[...,None]).flatten(-2)
    actual=q.eq.power((out-ref[:,None,None,None]).unflatten(-1,(-1,width))).sqrt()
    actual_split=q.eq.power((split-ref[:,None]).unflatten(-1,(-1,width))).sqrt()
    level=(scale.square().mean(-1).sqrt().clamp_min(1e-7))[:,None,None,None,None]
    if not bool(out.isfinite().all() and split.isfinite().all()):
        raise ValueError("Invalid rendered proposal")
    if ((actual-radius[:,:,None,None]).abs()/level).amax()>1e-6:
        raise ValueError("Unequal per-window dose across branch comparisons")
    if ((actual_split-radius).abs()/level[:,0,0]).amax()>1e-6:
        raise ValueError("Legacy residual split did not match write dose")
    return out,split,common,torch.stack(ratios,1)


def summarize(pane,threshold,clean_cut):
    hit,s,a,clean,ratio=pane
    raw,ref,native_hit,pawr=hit[:,:4].T
    split=hit[:,4:4+len(DOSES)]
    grid=hit[:,4+len(DOSES):].unflatten(1,(len(DOSES),len(MIXES),len(ARMS)))
    usable=s.any(1)
    all_rows=torch.ones_like(ref)
    cmp=q.ratio.residual.fixed.robust.compare
    wrong=~ref&usable
    both=grid[:,:,:,3]
    old=grid[:,:,:,0]
    only=~grid[:,:,:,(0,1,2,4,5)].flatten(2).any(2)&~split&both.any(2)
    result=dict(rows=len(hit),native=int(native_hit.sum()),pawr=int(pawr.sum()),ref=int(ref.sum()),
        support=int(usable.sum()),windows=int(s.sum()),oracle_old=(wrong[:,None]&old.any(2)).sum(0).tolist(),
        oracle_new=(wrong[:,None]&both.any(2)).sum(0).tolist(),oracle_unique=(wrong[:,None]&only).sum(0).tolist(),
        change={})
    for i,rate in enumerate(RATES):
        result["change"][str(rate)]=row={}
        for cover,write in (("matched",q.stage.ranked_write(usable,a,rate)),("fixed",usable&(a>threshold[i]))):
            page=row[cover]=dict(writes=int(write.sum()),doses={})
            fallback=torch.where(clean>=clean_cut,raw,ref)
            for d,dose in enumerate(DOSES):
                record=page["doses"][str(dose)]={}
                def contrasts(choice):
                    target=torch.where(write,choice,fallback)
                    return dict(vs_ref=cmp(choice,ref,write),vs_native=cmp(target,native_hit,all_rows),
                        vs_pawr=cmp(target,pawr,all_rows),vs_split=cmp(choice,split[:,d],write))
                record["split"]=contrasts(split[:,d])
                for j,name in enumerate(MIXES):
                    o,d0,g0,b,dura,gain=grid[:,d,j].T
                    selected=ratio[write,j][s[write]]
                    record[name]=contrasts(b)|dict(vs_old=cmp(b,o,write),
                        upgrade_dura=cmp(b,g0,write),upgrade_gain=cmp(b,d0,write),
                        vs_dura_only=cmp(b,dura,write),vs_gain_only=cmp(b,gain,write),
                        dura_mass=float(selected.mean()) if len(selected) else None,
                        both_active_fraction=float(((selected>=.1)&(selected<=.9)).float().mean()) if len(selected) else None)
    return result


@torch.no_grad()
def evaluate(project,side,bank,rows,state,adapted,models,reader,batch,threshold,clean_cut):
    clean=bank["clean"][rows.tolist()]
    label=torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    pa,amp,dose,limit=q.compact.teacher(project,side)
    result=[]
    for view,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        parts=[]
        for i in range(0,len(rows),batch):
            y=signals[i:i+batch].cuda()
            refs,physical,old,new,data,scale,mask,a,cl=reception(y,state,adapted)
            waves,split,s,ratio=waveforms(refs,physical,old,new,data,scale,mask,models)
            baseline=refs[:,2 if side=="wisig" else 3]
            fixed=q.compact.forward(pa,amp,dose,limit,y)
            first=torch.stack((y,refs[:,1],baseline,fixed),1)
            iq=torch.cat((first,split,waves.flatten(1,3)),1)
            logits=q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit=logits.argmax(2)==label[i:i+len(y),None]
            parts.append(tuple(t.cpu() for t in (hit,s,a,cl,ratio[...,0])))
        result.append(summarize(tuple(torch.cat(v) for v in zip(*parts,strict=True)),threshold,clean_cut))
        print("PAWR_WINDOW_MIXTURE_HELD",side,view,len(rows),flush=True)
    return result


def run(project,side,out,batch):
    start=time.perf_counter()
    paths,parent=q.prior.source_parent(project,side)
    reader=q.dual.identity.reader(project,side)
    q.study.smoke(paths,parent,reader,side)
    state=(paths,parent,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
           q.ratio.load_paths(project,side),q.m.frozen_gates(project,side),q.cg.cross.previous.cutoff(project,side))
    frozen=torch.load(project/"runs"/native.previous.audit.PARENT/side/"stage-selector.pt",map_location="cpu",weights_only=True)
    if frozen["side"]!=side or tuple(frozen["names"])!=q.NAMES or frozen["dose"]!=q.DOSE:
        raise ValueError("Expected the same-source write calibration")
    threshold=frozen["threshold"][:,q.ADOPT.index("clean_opportunity")]
    clean_cut=frozen["clean_cut"][0]
    torch.manual_seed(SEED)
    adapted=adapters()
    with torch.no_grad():
        y=torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
        endpoint,mid=paths(y)
        end,first=native.traces(paths,adapted,y)
        torch.testing.assert_close(end,endpoint[:,None].expand_as(end),atol=3e-6,rtol=3e-5)
        torch.testing.assert_close(first,mid[:,None].expand_as(first),atol=3e-6,rtol=3e-5)
        refs,p,old,new,data,scale,s,*_=reception(y,state,adapted)
        models={key:Mixture().cuda() for key in MIXES[1:]}
        waves,_,_,_=waveforms(refs,p,old,new,data,scale,s,models)
        if waves.shape!=(2,len(DOSES),len(MIXES),len(ARMS),y.shape[-1]):
            raise ValueError("Unexpected window mixture shape")
    print("PAWR_WINDOW_MIXTURE_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,_,held,panels=native.partition_roles(project,side,hold_seed=SEED,additional_exclusions=(((450,450),local.SEED),))
    order=fit[np.random.default_rng(native.SEED).permutation(len(fit))]
    branch_rows,mix_rows=order[:900],order[900:1500]
    losses=native.train(paths,adapted,native.fit_cache(project,side,paths,bank,branch_rows,batch),side,
                       objective=local.local_objective,steps=BRANCH_STEPS,seed=SEED)
    adapted.eval().requires_grad_(False)
    models=train_models(training_cache(project,side,bank,mix_rows,state,adapted,batch),side)
    counts={name:sum(p.numel() for p in model.parameters()) for name,model in (*adapted.items(),*models.items())}
    q.compact.save(out/"window-mixture.pt",dict(side=side,dose=DOSES,mixes=MIXES,adapters=adapted.state_dict(),
        models=models.state_dict(),threshold=threshold,clean_cut=clean_cut,counts=counts))
    values=[evaluate(project,side,held,rows,state,adapted,models,reader,batch,threshold,clean_cut) for rows in panels]
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,branch_fit=len(branch_rows),mix_fit=len(mix_rows),
        hold=[len(x) for x in panels],counts=counts,branch_loss=losses,doses=DOSES,mixes=MIXES,arms=ARMS,
        panel=values,elapsed_seconds=time.perf_counter()-start,
        claim="Independent source-U paired IQ branch and window mixture fitting; frozen source head readout; exposed LoRa replay."))
    print("PAWR_WINDOW_MIXTURE_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
