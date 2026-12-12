"""Same-stream weak perturbation pairs for two independent native-restoration increments."""

import argparse
from copy import deepcopy
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_timing_recovery as sync


q, base, power, rms, unit = sync.q, sync.base, sync.power, sync.rms, sync.unit
SEED = 2026121943
PARENT = "20261212-phase1-pawr-timing-recovery-lora-wisig-s2026121933-r01"
TAG = "PAWR_WEAK_TRANSFER"
STEPS, RANK_STEPS = 1450, 1300
BRANCHES = ("dura", "gain")
MODES = ("paired", "transfer", "amplitude", "peer", "double")
DOSES = (.006, .006, .006, .006, .012)
RATES = (.2, .5)
ARMS = ("original_dura", "original_gain", "timed_gain",
        "paired_dura", "paired_gain", "transfer_dura", "transfer_gain")
VARIANTS = ("joint", "only_d", "only_g", "equal_d", "equal_g", "whole_d", "whole_g")


def window(x):
    return x.unflatten(-1, (-1, 32 if x.shape[-1] == 256 else 128))


def weak_pair(x, seed):
    """Small, nonconstant AM/PM, local delay and conjugate leakage, before propagation."""
    gen = torch.Generator(device=x.device).manual_seed(seed)
    n = x.shape[-1]
    coarse = torch.randn(len(x), 3, n//32, device=x.device, generator=gen)
    fine = F.interpolate(coarse, size=n, mode="linear", align_corners=False)
    am, pm, delay = fine.unbind(1)
    leak = torch.randn(len(x), 1, dtype=x.dtype, generator=gen, device=x.device)
    dx = torch.cat((x[:,1:2]-x[:,:1], .5*(x[:,2:]-x[:,:-2]), x[:,-1:]-x[:,-2:-1]), 1)
    field = torch.complex(am-am.mean(-1,True), pm-pm.mean(-1,True))
    delta = field*x + .6*delay*dx + .45*leak*x.conj()
    return unit(x+.018*rms(x)[:,None]*unit(delta))*rms(x)[:,None]


def paired_views(project, side, bank, rows, seed):
    # Substitute IQ only, preserving row numbers, draw seed, physical IDs and channel settings.
    x = bank["clean"][rows.tolist()]
    twin = weak_pair(x,seed)
    alt = dict(bank, clean=bank["clean"].clone())
    alt["clean"][rows.tolist()] = twin
    streams = [q.prior.prev.source_views(project,side,b,rows) for b in (bank,alt)]
    for v, (y, yp) in enumerate(zip(*streams, strict=True)):
        if v == 0:
            torch.testing.assert_close(y,x)
            torch.testing.assert_close(yp,twin)
        yield v, x, twin, y, yp


def load_time(project, side):
    src = torch.load(project/"runs"/PARENT/side/"timing.pt",map_location="cpu",weights_only=True)
    if src["side"] != side or src["steps"] != sync.SYNC_STEPS:
        raise ValueError("Expected the same-domain fully trained IQ timing model")
    net = sync.Timing()
    net.load_state_dict(src["state"], strict=True)
    return net.cuda().eval().requires_grad_(False)


@torch.no_grad()
def stages(paths,timer,y):
    """Keep both full original waves. Do not time-compensate DURA twice."""
    raw, middle = paths(y)
    lag = timer.predict(y)
    obs = sync.shift(y,lag,complete=False)
    early, end = middle[:,1].clone(), raw[:,1].clone()
    ix = lag.ne(0)
    if bool(ix.any()):
        z = obs[ix]
        u, m, rotation, scale, innovation = base.native.gain_input(paths,z)
        first, last = base.native.gain_branch(u,m,innovation)
        early[ix] = z+((first-u)*rotation*scale).flatten(-2)
        end[ix] = z+((last-u)*rotation*scale).flatten(-2)
    return raw, middle, torch.stack((obs,middle[:,0],raw[:,0],early,end),1), lag


def local_features(s,m,z):
    u, w = s-z, z-m
    a = z*z.roll(1,-1).conj()
    return base.stacked(z, m, u, w, a/(1.+a.abs()), z.abs(), u.abs(), w.abs())


def to_field(change,z):
    return change*z.conj()/(z.abs().square()+.03)


class TimeIncrement(nn.Module):
    """Learn the two-stage update and first/second-order temporal response in the DURA coordinates."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(base.stack(13,48,(1,2,4,8)),base.erase_last(nn.Conv1d(48,8,1)))

    def forward(self, s, m, z):
        h = self.body(local_features(s,m,z)).tanh()
        a,b,c,d = (base.iq(u) for u in h.split(2,1))
        edge = torch.cat((z[:,1:2],z,z[:,-2:-1]),1)
        dx = .5*(edge[:,2:]-edge[:,:-2])
        d2 = edge[:,2:]+edge[:,:-2]-2.*z
        return .035*a + to_field(.20*b*(z-m)+.04*c*dx+.012*d*d2,z)


class FrequencyIncrement(nn.Module):
    """Re-estimate complex gain on overlapping bands of the two native spectral stages."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(base.stack(13,48,(1,2,4,6),periodic=True),
                                  base.erase_last(nn.Conv1d(48,6,1)))

    def forward(self, s, m, z):
        k = window(z).shape[-1]
        win = torch.hann_window(2*k,device=z.device).sqrt()
        def fft(x):
            v = torch.cat((x[:,1:k+1].flip(-1),x,x[:,-k-1:-1].flip(-1)),1)
            return torch.fft.fft((v.unfold(-1,2*k,k)*win).flatten(0,1),norm="ortho")
        y, mid, out = (fft(t) for t in (s,m,z))
        params = self.body(local_features(y,mid,out)).tanh()
        a,b,c = (base.iq(t) for t in params.split(2,1))
        diff = .05*a*out + .22*b*(out-mid) + .035*c*(y-out)
        delta = (torch.fft.ifft(diff,norm="ortho")*win).reshape(len(z),-1,2,k)
        return to_field((delta[:,1:,0]+delta[:,:-1,1]).flatten(1),z)


def predict(net, s, m, z):
    norm = rms(z)[:,None].clamp_min(1e-6)
    h = net(s/norm,m/norm,z/norm)
    # Invertible once the field is given. Prevent a learned bulk gain/phase rotation.
    avg = (h*z.abs().square()).mean(-1,True)/norm.square()
    h = h-avg
    h = torch.complex(.055*torch.tanh(h.real/.055), .045*torch.tanh(h.imag/.045))
    return z*torch.exp(h),h


def local_reference(x,z):
    # One nuisance phase per window and a single packet gain. Use this very same
    # map on both clean packets so the known AM/PM difference is not fitted away.
    a,b = window(x),window(z)
    fit = (b*a.conj()).mean(-1,True)
    rot = fit/fit.abs().clamp_min(1e-10)
    rot = torch.where(fit.abs()>1e-10,rot,torch.ones_like(rot))
    ratio = rms(z)[:,None,None]/rms(x)[:,None,None].clamp_min(1e-7)
    return rot*ratio


def transfer_stats(dz,dx):
    norm = power(dx).clamp_min(1e-10)
    slope = (dz*dx.conj()).real.mean(-1)/norm
    orth = power(dz-slope[:,None]*dx)/norm
    return torch.stack((slope,(slope-1.).square(),orth),1)


def loss_pair(x,z,out,clean,stable):
    # Input ordering is [factual,twin] for every physical packet.
    x0,x1 = x.unbind(1)
    z0,z1 = z.unbind(1)
    o0,o1 = out.unbind(1)
    ref = local_reference(x0,z0)
    truth = (window(x)*ref[:,None]).flatten(-2)
    norm = power(z).clamp_min(1e-7)
    before = power(truth-z)/norm
    after = power(truth-out)/norm
    increase = (after-before)/(before+.012)
    step = power(out-z)/norm
    amp = ((out.abs()-truth.abs()).square()-(z.abs()-truth.abs()).square()).mean(-1)/norm
    spec = lambda t: torch.fft.fft(window(t),norm="ortho").abs()
    a,b,c = spec(out),spec(z),spec(truth)
    band = ((a-c).square()-(b-c).square()).mean((-1,-2))/norm
    shape = (amp+.35*band)/(before+.012)
    weight = torch.where(clean,12.,.6)[:,None]
    objective = (increase+1.5*increase.relu()+.5*shape+weight*step/(before+.012)).mean()
    dx = truth[:,1]-truth[:,0]
    old = transfer_stats(z1-z0,dx)
    new = transfer_stats(o1-o0,dx)
    err = lambda v: v[:,1]+.7*v[:,2]
    excess = (err(new)-err(old))/(err(old)+.08)
    regular = ((excess+1.5*excess.relu())*stable).sum()/stable.sum().clamp_min(1)
    return objective,regular


@torch.no_grad()
def twins_cache(project,side,bank,train,paths,timer,batch):
    cache = []
    for v,x,twin,y,yp in paired_views(project,side,bank,train,SEED):
        p = []
        for u,w in zip(y.split(batch),yp.split(batch),strict=True):
            z,lag = stages(paths,timer,torch.cat((u,w)).cuda())[2:]
            p.append((torch.stack(z.chunk(2),1).cpu(),torch.stack(lag.chunk(2),1).cpu()))
        t,l = base.parent.pack_cache(p)
        cache.append((torch.stack((x,twin),1),t,(l[:,0]==l[:,1]),torch.full((len(x),),v==0)))
        print(TAG+"_PAIR_CACHE",side,v,len(x),int(cache[-1][2].sum()),flush=True)
    return base.parent.pack_cache(cache)


def fit_adapter(side,k,data):
    torch.manual_seed(SEED+BRANCHES.index(k))
    model = (TimeIncrement() if k=="dura" else FrequencyIncrement()).cuda()
    nets = nn.ModuleList((model,deepcopy(model)))
    opt = torch.optim.AdamW(nets.parameters(),lr=.0004,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=8e-6)
    gen = torch.Generator().manual_seed(SEED+20)
    steps = []
    j = 1 if k=="dura" else 3
    for i in range(1,STEPS+1):
        idx = torch.randint(len(data[0]),(32 if side=="wisig" else 6,),generator=gen)
        x,t,stable,clean = (v[idx].cuda() for v in data)
        s,m,z = (t[:,:,a].flatten(0,1) for a in (0,j,j+1))
        opt.zero_grad(set_to_none=True)
        stats = []
        for r,net in enumerate(nets):
            out,h = predict(net,s,m,z)
            plain,regular = loss_pair(x,z.reshape_as(x),out.reshape_as(x),clean,stable)
            loss = plain+(.09*regular if r else 0.)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            if i==1 or i%400==0 or i==STEPS:
                stats.append([float(t.detach()) for t in (plain,regular,grad,h.abs().mean())])
        opt.step()
        sched.step()
        if stats:
            steps.append((i,stats))
            print(TAG+"_FIT",side,k,i,stats,flush=True)
    return nets.eval().requires_grad_(False),steps


def peer_field(ref,h):
    """Slope-agnostic peer weights fitted on the opposite half of each frame."""
    r = ref.unflatten(-1,(8,-1))
    source = h.unflatten(-1,(8,-1))
    even = torch.arange(r.shape[-1],device=r.device).remainder(2)==0
    mask = torch.eye(8,device=r.device,dtype=torch.bool)
    def weights(held):
        u = unit(r[...,~held])
        coh = ((u@u.mH)/u.shape[-1]).abs().masked_fill(mask,0.).clamp(0.,1.)
        a = (9.*coh).masked_fill(mask,-torch.inf).softmax(-1)
        confidence = (coh.square()*a).sum(-1,True)
        return .7*confidence*a
    def adjust(w):
        return source + w.to(source.dtype)@source-w.sum(-1,True)*source
    return torch.where(even,adjust(weights(even)),adjust(weights(~even))).flatten(-2)


def from_stages(models, states):
    fields, outputs = [], []
    for j,key in zip((1,3),BRANCHES,strict=True):
        results = [predict(net,states[:,0],states[:,j],states[:,j+1]) for net in models[key]]
        output,field = zip(*results,strict=True)
        fields.append(torch.stack(field,1))
        outputs.append(torch.stack(output,1))
    return torch.stack(fields,2),torch.stack(outputs,2)


def proposals(ref,fields):
    paired, transfer = fields.unbind(1)
    amp = torch.complex(transfer.real,torch.zeros_like(transfer.real))
    peers = torch.stack([peer_field(ref,z) for z in transfer.unbind(1)],1)
    return torch.stack((paired,transfer,amp,peers,transfer),1)


def render(y,ref,fields,bases):
    """Keep the identical reference, support and window power in direction ablations."""
    u = window(ref[:,None,None]*(fields.exp()-1.))
    d,g = unit(u).unbind(2)
    avg = .5*(d+g)
    size = rms(avg)
    valid = (rms(u)>.000001).all(2) & (size>.15)
    dose = y.real.new_tensor(DOSES)[None,:,None]
    scale = dose*rms(window(y))[:,None]*valid
    target = scale[...,None]
    both = unit(avg)*target
    solo = (.5*target/size.clamp_min(.15)[...,None])
    edits = torch.stack((both,solo*d,solo*g,d*target,g*target),2)
    if (rms(edits[:,:,(0,3,4)])-scale[:,:,None]).abs().amax()>3e-6:
        raise ValueError("Matched arms have different local energy")
    waves = ref[:,None,None]+edits.flatten(-2)
    # Whole-path removal also drops the original endpoint and recomputes the update in
    # the surviving branch coordinates. The original reference is never forced here.
    own = window(bases[:,None]*(fields.exp()-1.))
    whole = bases[:,None]+(unit(own)*(dose[:,:,None,:,None]*rms(window(y))[:,None,None,:,None])).flatten(-2)
    return torch.cat((waves,whole),2), valid, u


def features(y,ref,ends,mids,wave,u,valid):
    def moments(x):
        p = rms(window(x))
        u = unit(x)
        a = (u[...,1:]*u[...,:-1].conj()).mean(-1)
        b = (u[...,8:]*u[...,:-8].conj()).mean(-1)
        return torch.stack((p.mean(-1).log1p(),p.std(-1),u.abs().amax(-1),
                            a.real,a.imag,b.real,b.imag),-1)
    one = torch.cat([moments(t) for t in (y,ref,ref-y)],-1)
    shared = torch.cat((moments(ends-y[:,None]),moments(ends-mids)), -1)
    common = torch.cat((one,shared.mean(1),shared.amax(1)),1)
    change = wave[:,:,0]-ref[:,None]
    c = (unit(u[:,:,0])*unit(u[:,:,1]).conj()).real.mean(-1)
    power_u = rms(u)
    stats = torch.stack((valid.float().mean(-1),c.mean(-1),c.std(-1),
                         power_u.mean((2,3)),power_u.amax((2,3)),
                         (power_u[:,:,0]-power_u[:,:,1]).abs().mean(-1)),2)
    return torch.cat((common[:,None].expand(-1,len(MODES),-1),moments(change),stats),2).clamp(-15.,15.)


@torch.no_grad()
def observe(y,paths,timer,parent,models):
    raw,middle,t,lag = stages(paths,timer,y)
    ix = q.study.parent_index(y,raw,middle,parent)
    ref = raw[torch.arange(len(y),device=y.device),ix]
    fields,outputs = from_stages(models,t)
    single = torch.cat((raw,t[:,4:5],outputs.flatten(1,2)),1)
    menu = proposals(ref,fields)
    w,ok,u = render(y,ref,menu,t[:,(2,4)])
    f = features(y,ref,raw,middle,w,u,ok)
    return ref,ix,single,w,f,ok,lag


class Utility(nn.Module):
    """IQ-only action utility. The frozen teacher labels source training comparisons only."""
    def __init__(self,dim):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.cost = nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,10))
    def forward(self,x):
        a = self.shared(x)
        return self.cost(torch.cat((a,a.mean(1,True).expand_as(a)),2))


def labels(logits,truth):
    correct = logits.argmax(2)==truth[:,None]
    diff = logits.gather(2,truth[:,None,None].expand(-1,logits.shape[1],1)).squeeze(-1)
    competitors = logits.scatter(2,truth[:,None,None].expand(-1,logits.shape[1],1),-torch.inf)
    return correct,diff-competitors.amax(-1)


@torch.no_grad()
def calibration_data(project,side,bank,rows,stack,reader,batch):
    x = bank["clean"][rows.tolist()]
    teach = torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    parts = []
    for view,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            ref,_,_,wave,f,ok,_ = observe(y,*stack)
            pred = torch.cat((ref[:,None],wave[:,:,(0,3,4)].flatten(1,2)),1)
            logits = q.study.classified(reader,pred,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit,margin = labels(logits,teach[i:i+len(y)])
            def effects(z):
                both,d,g = z[:,1:].reshape(len(z),len(MODES),3).unbind(2)
                return torch.stack((both-z[:,:1],both-g,both-d),2)
            delta = effects(hit.float())
            value = (effects(margin)/.18).asinh().clamp(-4.,4.)
            clean = torch.full((len(y),),view==0,device=y.device)
            parts.append(tuple(z.cpu() for z in (f,delta,value,clean,ok.any(2))))
        print(TAG+"_UTILITY_CACHE",side,view,len(rows),flush=True)
    return base.parent.pack_cache(parts)


def scores(z):
    costs = z[...,:9].unflatten(-1,(3,3))
    pos,neg,margin = costs.unbind(-1)
    goodness = (pos-3.).sigmoid()-1.4*(neg-3.).sigmoid()+.05*margin
    main,d,g = goodness.unbind(2)
    return main+.25*d.minimum(g)+.1*(d+g)-.5*z[...,9].sigmoid()


def fit_utility(side,data):
    f,delta,value,clean,ok = (x.cuda() for x in data)
    train = torch.arange(len(f),device=f.device).remainder(1200)<960
    mu,sd = f[train].mean((0,1)), f[train].std((0,1)).clamp_min(1e-5)
    features = ((f-mu)/sd).clamp(-8.,8.)
    net = Utility(f.shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.02)
    eligible = train.nonzero().flatten()
    events = (delta.ne(0)&train[:,None,None]).sum((0,1)).tolist()
    for step in range(1,RANK_STEPS+1):
        idx = eligible[torch.randint(len(eligible),(64,),device=f.device)]
        result = net(features[idx])
        pos,neg,m = result[...,:9].unflatten(-1,(3,3)).unbind(-1)
        losses = [F.binary_cross_entropy_with_logits(logit,target.float(),pos_weight=logit.new_tensor(20.))
                  for logit,target in ((pos,delta[idx]>0),(neg,delta[idx]<0))]
        guard = F.binary_cross_entropy_with_logits(result[...,9],clean[idx,None].float().expand_as(result[...,9]))
        loss = sum(losses)+.12*F.smooth_l1_loss(m,value[idx])+.45*guard
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step in (1,600,RANK_STEPS):
            print(TAG+"_UTILITY",side,step,float(loss.detach()),events,flush=True)
    net.eval().requires_grad_(False)
    merit = scores(net(features)).masked_fill(~ok,-100.)
    val = ~train & ~clean
    if int(val.sum())!=480 or not bool(merit.isfinite().all()):
        raise ValueError("Expected exactly 240 disjoint calibration pairs")
    all_scores = torch.cat((merit,merit.max(1,True).values),1)
    thresholds = torch.stack([torch.quantile(all_scores[val],1.-r,dim=0) for r in RATES])
    return net,mu,sd,thresholds,events


def compare(h,b):
    return [int((h&~b).sum()),int((~h&b).sum())]


def analyze(h,ref_index,score):
    # All predictions are fixed before touching the paired clean-reference decisions.
    raw,pawr,ref = h[:,:3].unbind(1)
    single = h[:,3:3+len(ARMS)]
    wave = h[:,3+len(ARMS):].reshape(len(h),len(MODES),len(VARIANTS))
    selector = score.argmax(1)
    ids = torch.arange(len(h))
    top = wave[ids,selector]
    reference = single[ids,ref_index]
    if not torch.equal(reference,ref):
        raise ValueError("IQ reference predictions differ from the selected endpoint")
    return raw,pawr,ref,single,wave,top,selector


def summarize_pane(side,h,idx,merit,ok,cut,*,arm_names=ARMS,mode_names=MODES,phases=("paired","transfer")):
    raw,pawr,ref,single,wave,top,selector = analyze(h,idx,merit)
    native = single[:,0 if side=="wisig" else 1]
    old = single[:,:2].any(1)
    def count(z):
        return dict(count=int(z.sum()),native=compare(z,native),pawr=compare(z,pawr),ref=compare(z,ref))
    rows = {k:{**count(a),"own":compare(a,single[:,int(k.endswith("gain"))]),
               "novel":int((a & ~old).sum())} for k,a in zip(arm_names,single.T,strict=True)}
    both = {}
    for name,start in (("timed",2),(phases[0],3),(phases[1],5)):
        d,g = (single[:,0],single[:,2]) if start==2 else single[:,start:start+2].unbind(1)
        both[name] = dict(union=int((d|g).sum()),change=compare(d|g,old),
                          d_only=int((d&~g).sum()),g_only=int((g&~d).sum()))
    selected = torch.cat((wave,top[:,None]),1)
    available = ok.any(-1)
    valid = torch.cat((available,available.any(1,True)),1)
    all_merit = torch.cat((merit,merit.max(1,True).values),1)
    result = {}
    for j,name in enumerate((*mode_names,"learned")):
        data = {}
        for target,limit in (("all",None),*((str(r),cut[k,j]) for k,r in enumerate(RATES))):
            adopt = valid[:,j] if limit is None else (valid[:,j] & (all_merit[:,j]>=limit))
            waves = torch.where(adopt[:,None],selected[:,j],ref[:,None])
            main,d,g,dm,gm,da,ga = waves.unbind(1)
            data[target] = {**count(main),"writes":int(adopt.sum()),"natural":[compare(main,g),compare(main,d)],
                "matched":[compare(main,gm),compare(main,dm)],"whole_on_writes":[compare(main,ga),compare(main,da)],
                "whole":[compare(main,torch.where(adopt,ga,single[:,1])),
                         compare(main,torch.where(adopt,da,single[:,0]))],
                "exclusive":int((main&~ref&~dm&~gm).sum()),
                "missed":int(((ref|dm|gm)&~main).sum()),"vs_old_union":compare(main,old)}
        result[name] = data
    return dict(rows=len(h),native=int(native.sum()),pawr=int(pawr.sum()),old_union=int(old.sum()),
        raw=int(raw.sum()),reference=count(ref),reference_usage=torch.bincount(idx,minlength=2).tolist(),
        arms=rows,opportunity=both,readouts=result,selected=torch.bincount(selector,minlength=len(MODES)).tolist(),
        supported_windows=ok.sum((0,2)).tolist(),windows=ok.shape[-1]*len(ok))


@torch.no_grad()
def held(project,side,bank,rows,stack,fit,reader,batch,control):
    net,mu,sd,cut,_ = fit
    comp,amp,dose,cap = control
    x = bank["clean"][rows.tolist()]
    teacher = torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    panes = []
    for v,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        parts = []
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            ref,idx,single,wave,f,ok,lag = observe(y,*stack)
            merit = scores(net(((f-mu)/sd).clamp(-8.,8.))).masked_fill(~ok.any(2),-100.)
            fixed = q.compact.forward(comp,amp,dose,cap,y)
            iq = torch.cat((torch.stack((y,fixed,ref),1),single,wave.flatten(1,2)),1)
            if not bool(merit.isfinite().all() and iq.isfinite().all()):
                raise ValueError("Nonfinite recovery or IQ ranking")
            logits = q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit = logits.argmax(2)==teacher[i:i+len(y),None]
            parts.append(tuple(z.cpu() for z in (hit,idx,merit,ok)))
        panes.append(summarize_pane(side,*base.parent.pack_cache(parts),cut.cpu()))
        print(TAG+"_HELD",side,v,len(rows),panes[-1]["native"],panes[-1]["pawr"],flush=True)
    return panes


@torch.no_grad()
def transfer_audit(project,side,bank,rows,stack,batch):
    paths,timer,_,models = stack
    stats = []
    for v,x,xp,y,yp in paired_views(project,side,bank,rows,SEED+900):
        parts = []
        for i in range(0,len(y),batch):
            a = slice(i,i+batch)
            t,lag = stages(paths,timer,torch.cat((y[a],yp[a])).cuda())[2:]
            fields,outs = from_stages(models,t)
            z = torch.cat((t[:,(2,4)],outs.flatten(1,2)),1)
            z0,z1 = z.chunk(2)
            x0 = x[a].cuda()
            dx = xp[a].cuda()-x0
            truth = torch.stack([(window(dx)*local_reference(x0,w)).flatten(-2)
                                for w in z0[:,:2].unbind(1)],1)
            values = torch.stack([transfer_stats(z1[:,j]-z0[:,j],truth[:,j%2]) for j in range(6)],1)
            if not bool(values.isfinite().all()):
                raise ValueError("Invalid weak response")
            p,s = lag.chunk(2)
            parts.append((values.cpu(),p.eq(s).cpu()))
        numbers,same = base.parent.pack_cache(parts)
        stats.append(dict(rows=len(numbers),unchanged_lag=int(same.sum()),
            mean=numbers.mean(0).tolist(),median=numbers.median(0).values.tolist(),
            p90=torch.quantile(numbers,.9,dim=0).tolist()))
        print(TAG+"_TWIN_AUDIT",side,v,len(rows),int(same.sum()),flush=True)
    return stats


def roles(project,side):
    if side=="wisig":
        bank,train,joined,fit,groups = base.replay_roles(project,side)
    elif side=="lora":
        bank,train,joined,fit,held,panels = base.sample_roles(project,side)
        groups = [(held,r) for r in panels]
    else:
        raise ValueError("Expected exactly one source domain")
    seen = set()
    for handle,idx,size in [(bank,train,1800),(joined,fit[:960],960),(joined,fit[960:],240),
                            *((a,b,450) for a,b in groups)]:
        physical = set(handle["physical_u_rows"][idx].tolist())
        if len(physical)!=size or seen.intersection(physical):
            raise ValueError("Overlap between branch, utility, calibration or held physical groups")
        seen.update(physical)
    return bank,train,joined,fit,groups


@torch.no_grad()
def smoke(side,paths,timer,selector):
    y = torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    raw,mid,t,_ = stages(paths,timer,y)
    i = q.study.parent_index(y,raw,mid,selector)
    j = q.study.parent_index(y,raw.flip(1),mid.flip(1),selector)
    torch.testing.assert_close(i,1-j)
    ref = raw[torch.arange(len(y),device=y.device),i]
    for net,k in ((TimeIncrement(),1),(FrequencyIncrement(),3)):
        z,field = predict(net.cuda(),t[:,0],t[:,k],t[:,k+1])
        torch.testing.assert_close(z,t[:,k+1])
    b = t[:,(2,4)]
    fields = proposals(ref,torch.randn(len(y),2,2,y.shape[-1],dtype=y.dtype,device=y.device)*.015)
    w,s,u = render(y,ref,fields,b)
    rev,rs,ru = render(y,ref,fields.flip(2),b.flip(1))
    torch.testing.assert_close(w[:,:,0],rev[:,:,0],rtol=1e-5,atol=3e-6)
    torch.testing.assert_close(w[:,:,(1,3,5)],rev[:,:,(2,4,6)],rtol=1e-5,atol=3e-6)
    f = features(y,ref,raw,mid,w,u,s)
    torch.testing.assert_close(f,features(y,ref,raw.flip(1),mid.flip(1),rev,ru,rs),atol=2e-5,rtol=3e-5)
    print(TAG+"_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def run(project,side,out):
    start = time.perf_counter()
    paths,selector = q.prior.source_parent(project,side)
    timer = load_time(project,side)
    torch.manual_seed(SEED)
    smoke(side,paths,timer,selector)
    bank,train,joined,fit,groups = roles(project,side)
    batch = 40 if side=="wisig" else 7
    data = twins_cache(project,side,bank,train,paths,timer,batch)
    models,logs = nn.ModuleDict(),{}
    for k in BRANCHES:
        models[k],logs[k] = fit_adapter(side,k,data)
        q.compact.save(out/(k+"-increments.pt"),dict(side=side,name=k,state=models[k].state_dict(),steps=STEPS))
        print(TAG+"_FROZEN",side,k,flush=True)
    del data
    stack = paths,timer,selector,models
    reader = q.dual.identity.reader(project,side)
    utility = calibration_data(project,side,joined,fit,stack,reader,batch)
    net,mu,sd,cut,events = fit_utility(side,utility)
    del utility
    q.compact.save(out/"iq-utility.pt",dict(side=side,state=net.state_dict(),mean=mu,scale=sd,cut=cut,
                   steps=RANK_STEPS,rates=RATES,modes=MODES,doses=DOSES))
    print(TAG+"_UTILITY_FROZEN",side,cut.tolist(),flush=True)
    diagnostic = transfer_audit(project,side,*groups[0],stack,batch)
    control = q.compact.teacher(project,side)
    results = [held(project,side,h,r,stack,(net,mu,sd,cut,events),reader,batch,control) for h,r in groups]
    params = {k:sum(p.numel() for p in models[k][0].parameters()) for k in BRANCHES}
    params["utility"] = sum(p.numel() for p in net.parameters())
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(train),gate_fit=960,calibrate=240,
        hold=[len(r) for h,r in groups],events=events,arms=ARMS,modes=MODES,variants=VARIANTS,parameters=params,
        thresholds=cut.tolist(),training=logs,panels=results,transfer_audit=diagnostic,elapsed_seconds=time.perf_counter()-start,
        claim="Previously exposed source U replay. IQ-only branch training. Source clean pseudo-labels for utility only."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    out = args.run/args.side
    if any(out.glob("*.pt")) or (out/"source-u.json").exists():
        raise FileExistsError("Weak transfer output already exists")
    run(args.project,args.side,out)
