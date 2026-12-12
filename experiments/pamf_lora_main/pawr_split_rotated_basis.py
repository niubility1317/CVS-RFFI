"""Train temporal and spectral increments for marginal utility in an orthogonal local IQ frame."""
import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_weak_transfer as weak

q, base, window = weak.q,weak.base,weak.window
power,rms,unit = weak.power,weak.rms,weak.unit
SEED, INDEPENDENT, JOINT = 2026121953, 720, 1380
TAG = "PAWR_ROTATED_BASIS"
MODES = ("free", "d_radial", "g_radial", "rotated", "peer_rotated")
DOSE = .006
PROBES = ("ordinary","stress")


class Basis(nn.Module):
    """Choose a phase axis within each window from the measured waveform only."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(10,32,3,padding=1),nn.SiLU(),
                                 nn.Conv1d(32,32,3,padding=1),nn.SiLU(),nn.Conv1d(32,1,1))

    def forward(self,y):
        z = unit(window(y))
        a = (z[...,1:]*z[...,:-1].conj()).mean(-1)
        b = (z[...,4:]*z[...,:-4].conj()).mean(-1)
        c = torch.fft.fft(z,norm="ortho").abs()
        band = c.unflatten(-1,(4,-1)).mean(-1)
        stats = torch.stack((a.real,a.imag,b.real,b.imag,z.abs().mean(-1),
                             z.abs().amax(-1),*band.unbind(-1)),1)
        angle = torch.pi*.5*self.net(stats).squeeze(1).tanh()
        return torch.polar(torch.ones_like(angle),angle)


def field_axes(h,axis,observed):
    """Split by carrier-relative log-amplitude/phase; I and Q are real-orthogonal."""
    z = window(h)
    p = (z*axis[:,None,:,None].conj())
    proj_d = p[:,0].real*axis[...,None]
    proj_g = (1j*p[:,1].imag)*axis[...,None]
    rot = torch.stack((proj_d,proj_g),1)
    radial = torch.stack((z[:,0].real,1j*z[:,1].imag),1)
    tangent = torch.stack((1j*z[:,0].imag,z[:,1].real),1)
    peer = torch.stack([weak.peer_field(observed,r) for r in h.unbind(1)],1)
    a = window(peer)*axis[:,None,:,None].conj()
    projected = torch.stack((a[:,0].real*axis[...,None],(1j*a[:,1].imag)*axis[...,None]),1)
    return torch.stack((z,radial,tangent,rot,projected),1)


def edits(y,ref,h,axis,*,training=False):
    # Entries B x method x physical branch x window x samples.
    v = field_axes(h,axis,y)*window(ref)[:,None,None]
    scale = rms(window(y)).clamp_min(1e-6)[:,None,None,:,None]
    v = v/scale
    base_power = power(v)
    norm = base_power.clamp_min(1e-14).sqrt()
    direct = v/norm[...,None]
    joint = direct.sum(2)
    denom = power(joint).clamp_min(1e-14).sqrt()
    valid = (base_power>1e-13).all(2) & (denom>1e-4)
    # Equalize branch energy before applying the joint window budget.
    amount = DOSE*scale*valid[:,:,None,:,None]
    shared = amount/denom[:,:,None,:,None]
    partial = direct*shared
    equal = direct*amount
    full = partial.sum(2)
    if not training:
        mismatch = (rms(equal)-rms(full)[:,:,None]).abs().amax()
        dot = (direct[:,1:,0]*direct[:,1:,1].conj()).real.mean(-1).abs().amax()
        if mismatch>3e-6 or dot>3e-5 or not bool(full.isfinite().all()):
            raise ValueError("Unexpected equal-dose or IQ-frame geometry")
    return full,partial,equal,valid,v


def modules():
    return nn.ModuleDict(dict(dura=weak.TimeIncrement(),gain=weak.FrequencyIncrement(),basis=Basis()))


def responses(model,t):
    values,fields = [],[]
    for k,j in (("dura",1),("gain",3)):
        z,h = weak.predict(model[k],t[:,0],t[:,j],t[:,j+1])
        values.append(z)
        fields.append(h)
    return torch.stack(values,1),torch.stack(fields,1)


def residual(x,z):
    return (window(x)*weak.local_reference(x,z)).flatten(-2)-z


def standalone(x,old,change,clean):
    target = residual(x,old)
    denominator = (power(target)+.018*power(old)).clamp_min(1e-8)
    energy = power(change)
    error = (energy - 2.*(change*target.conj()).real.mean(-1))/denominator
    difference = ((change+old).abs()-(target+old).abs()).square()-(old.abs()-(target+old).abs()).square()
    amplitude = difference.mean(1)/denominator
    penalty = torch.where(clean,8.,.3)*energy/denominator
    return (error+error.relu()+.55*amplitude+penalty).mean()


def matched_loss(y,ref,x,h,axis,clean):
    full,partial,equal,_,v = edits(y,ref,h,axis,training=True)
    signal = window(ref)
    goal = window(residual(x,ref))
    base = rms(window(y)).clamp_min(1e-5)
    norm = (power(goal)+.0025*base.square()).sqrt()*base
    def cost(delta):
        diff = power(delta)-2.*(delta*goal[:,None].conj()).real.mean(-1)
        envelope = (signal[:,None]+delta).abs()-signal[:,None].abs()
        want = (signal+goal).abs()-signal.abs()
        amp = power(envelope)-2.*(envelope*want[:,None]).mean(-1)
        return (diff+.38*amp)/(DOSE*norm[:,None].clamp_min(1e-8))
    score = cost(full)
    only_d,only_g = [cost(z) for z in equal.unbind(2)]
    # The comparisons have no gradient. The objective cannot improve by making
    # either single-branch counterfactual worse.
    regret = (score-torch.minimum(only_d,only_g).detach()).relu()
    risk = score+.65*regret+.2*(only_d+only_g)+.7*score.relu()
    weight = torch.where(clean,.2,1.)[:,None,None]
    return (weight*risk).mean()


@torch.no_grad()
def feed(paths,timer,parent,y):
    e,m,t,lag = weak.stages(paths,timer,y)
    idx = q.study.parent_index(y,e,m,parent)
    reference = e[torch.arange(len(y),device=y.device),idx]
    return e,m,t,idx,reference


@torch.no_grad()
def cache(project,side,bank,rows,stack,batch):
    data=[]
    x = bank["clean"][rows.tolist()]
    for view,whole in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y = whole[i:i+batch].cuda()
            _,_,t,_,ref = feed(*stack,y)
            data.append((x[i:i+len(y)],y.cpu(),t.cpu(),ref.cpu(),torch.full((len(y),),view==0)))
        print(TAG+"_CACHE",side,view,len(rows),flush=True)
    return base.parent.pack_cache(data)


def optimize(side,model,data):
    from copy import deepcopy
    rng = torch.Generator().manual_seed(SEED)
    history=[]
    for phase,steps,lr in (("solo",INDEPENDENT,.0004),("joint",JOINT,.00016)):
        opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=6e-6)
        for i in range(1,steps+1):
            idx = torch.randint(len(data[0]),(32 if side=="wisig" else 6,),generator=rng)
            x,y,t,ref,clean = (a[idx].cuda() for a in data)
            new,h = responses(model,t)
            a,b = [standalone(x,t[:,k],new[:,j]-t[:,k],clean) for j,k in enumerate((2,4))]
            if phase=="joint":
                marginal = matched_loss(y,ref,x,h,model.basis(t[:,0]),clean)
                loss = a+b+.032*marginal
            else:
                marginal = a.new_zeros(())
                loss = a+b
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if i in (1,steps) or i%400==0:
                record = [phase,i,*[float(z.detach()) for z in (a,b,marginal,norm)]]
                history.append(record)
                print(TAG+"_FIT",side,*record,flush=True)
        if phase=="solo":
            warm = deepcopy(model).eval().requires_grad_(False)
    return warm,model.eval().requires_grad_(False),history


def candidates(y,ref,h,axis,bases):
    joint,partials,equal,ok,v = edits(y,ref,h,axis)
    # Re-evaluate surviving solo directions in the surviving endpoint coordinates.
    native = field_axes(h,axis,y)*window(bases)[:,None]
    amount = DOSE*rms(window(y))[:,None,None,:,None]
    solo = bases[:,None]+(unit(native)*amount).flatten(-2)
    moves = torch.cat((joint[:,:,None],partials,equal),2).flatten(-2)
    w = torch.cat((ref[:,None,None]+moves,solo),2)
    return w,ok,v


@torch.no_grad()
def observe(y,stack,warm,model):
    e,m,t,idx,ref = feed(*stack,y)
    warm_out,_ = responses(warm,t)
    z,h = responses(model,t)
    axis = model.basis(t[:,0])
    w,ok,v = candidates(y,ref,h,axis,t[:,(2,4)])
    singles = torch.cat((e,t[:,4:5],warm_out,z),1)
    f = weak.features(y,ref,e,m,w,v,ok)
    # Directional information against the actual timelined observation, IQ only.
    a = window(w[:,:,0]-ref[:,None])
    b = window(t[:,0]-ref)[:,None]
    c = (unit(a)*unit(b).conj()).mean(-1)
    regularity = (unit(a)[...,1:]*unit(a)[...,:-1].conj()).mean(-1)
    extra = torch.stack([k for z0 in (c.real,c.imag,regularity.real,regularity.imag)
                         for k in (z0.mean(-1),z0.std(-1),z0.amin(-1),z0.amax(-1))],-1)
    phase = torch.stack((axis.real.mean(1),axis.imag.mean(1),axis.imag.abs().mean(1)),1)
    return ref,idx,singles,w,torch.cat((f,extra),2),ok,phase


def effects(hit,margin):
    def delta(z):
        both,d,g = z[:,1:].reshape(len(z),len(MODES),3).unbind(2)
        return torch.stack((both-z[:,:1],both-g,both-d),2)
    return delta(hit.float()),(delta(margin)/.18).asinh().clamp(-4.,4.)


@torch.no_grad()
def utility_samples(project,side,bank,rows,stack,warm,model,reader,batch):
    x = bank["clean"][rows.tolist()]
    refs = torch.cat([reader(a.cuda()).argmax(1) for a in x.split(batch)])
    pieces=[]
    for view,whole in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y = whole[i:i+batch].cuda()
            ref,_,_,w,f,ok,_ = observe(y,stack,warm,model)
            real = w[:,:,(0,3,4)].flatten(1,2)
            stress = ref[:,None]+4.*(real-ref[:,None])
            logits = q.study.classified(reader,torch.cat((ref[:,None],real,stress),1),batch,
                                       q.dual.identity.CLASSES_PER_SIDE[side])
            hit,margin = weak.labels(logits,refs[i:i+len(y)])
            width = real.shape[1]
            d,m = effects(hit[:,:width+1],margin[:,:width+1])
            change = [torch.cat((s[:,:1],s[:,width+1:]),1) for s in (hit,margin)]
            d2,m2 = effects(*change)
            clean = torch.full((len(y),),view==0,device=y.device)
            pieces.append(tuple(z.cpu() for z in (f,d,m,clean,ok.any(2),d2,m2)))
        print(TAG+"_GATE_CACHE",side,view,len(rows),flush=True)
    return base.parent.pack_cache(pieces)


def fit_gates(side,data):
    f,d,m,cl,ok,d2,m2 = data
    # Real flips take precedence. Challenge probes add evidence only to ties.
    augmented = (f,torch.where(d==0,d2,d),.7*m+.3*m2,cl,ok)
    result = {}
    for key,panes in zip(PROBES,(data[:5],augmented),strict=True):
        torch.manual_seed(SEED+1)
        result[key] = weak.fit_utility(side,panes)
        print(TAG+"_GATE",side,key,result[key][-1],flush=True)
    return result


ARMS = ("original_dura","original_gain","timed_gain","warm_dura","warm_gain","joint_dura","joint_gain")


@torch.no_grad()
def held(project,side,bank,rows,stack,warm,model,gates,reader,batch,control):
    comp,amp,dose,cap = control
    x = bank["clean"][rows.tolist()]
    teacher = torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    panes = []
    for view,signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        parts = []
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            ref,idx,single,wave,f,ok,phase = observe(y,stack,warm,model)
            merits=[]
            for k in PROBES:
                net,mu,sd,cut,_ = gates[k]
                merits.append(weak.scores(net(((f-mu)/sd).clamp(-8.,8.))).masked_fill(~ok.any(2),-100.))
            scores = torch.stack(merits,1)
            fixed = q.compact.forward(comp,amp,dose,cap,y)
            iq = torch.cat((torch.stack((y,fixed,ref),1),single,wave.flatten(1,2)),1)
            if not bool(scores.isfinite().all() and iq.isfinite().all()):
                raise ValueError("Nonfinite prediction")
            logits = q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit = logits.argmax(2)==teacher[i:i+len(y),None]
            parts.append(tuple(z.cpu() for z in (hit,idx,scores,ok,phase)))
        hit,idx,scores,ok,phase = base.parent.pack_cache(parts)
        report = []
        matched = {}
        for j,key in enumerate(PROBES):
            report.append(weak.summarize_pane(side,hit,idx,scores[:,j],ok,gates[key][3].cpu(),
                                              arm_names=ARMS,mode_names=MODES,phases=("warm","joint")))
            # Identical affected packets and windows for all five methods. Use
            # only the frozen gate's maximum IQ score and calibration cutoff.
            common = scores[:,j].amax(1,True).expand(-1,len(MODES))
            valid = ok.flatten(1).all(1)[:,None,None].expand_as(ok)
            cut = gates[key][3].cpu()[:,-1:].expand(-1,len(MODES)+1)
            result = weak.summarize_pane(side,hit,idx,common,valid,cut,
                                         arm_names=ARMS,mode_names=MODES,phases=("warm","joint"))
            matched[key] = {k:result["readouts"][k] for k in MODES}
        ordinary,stress = report
        ordinary.update(stress=stress["readouts"],stress_selected=stress["selected"],
                        matched_support=matched,axis=phase.mean(0).tolist())
        panes.append(ordinary)
        print(TAG+"_HELD",side,view,len(rows),ordinary["native"],ordinary["pawr"],flush=True)
    return panes


@torch.no_grad()
def smoke(side,stack,model):
    weak.smoke(side,*stack)
    y = torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    raw,_,t,idx,ref = feed(*stack,y)
    z,h = responses(model,t)
    torch.testing.assert_close(z,t[:,(2,4)])
    axis = model.basis(t[:,0])
    mock = torch.randn_like(h)*.012
    w,ok,_ = candidates(y,ref,mock,axis,t[:,(2,4)])
    reversed_wave,rev_valid,_ = candidates(y,ref,mock.flip(1),axis*1j,t[:,(4,2)])
    order = (0,2,1,3,4)
    torch.testing.assert_close(ok,rev_valid[:,order])
    torch.testing.assert_close(w,reversed_wave[:,order][:,:,(0,2,1,4,3,6,5)],rtol=3e-5,atol=4e-6)
    if not bool(ok.all()):
        raise ValueError("Diagnostic has missing candidate support")
    print(TAG+"_FRAME_SMOKE",side,flush=True)


def run(project,side,out):
    start = time.perf_counter()
    paths,selector = q.prior.source_parent(project,side)
    stack = paths,weak.load_time(project,side),selector
    torch.manual_seed(SEED)
    model = modules().cuda()
    smoke(side,stack,model)
    bank,train,joined,fit,groups = weak.roles(project,side)
    batch = 40 if side=="wisig" else 7
    data = cache(project,side,bank,train,stack,batch)
    warm,model,history = optimize(side,model,data)
    q.compact.save(out/"basis.pt",dict(side=side,warm=warm.state_dict(),joint=model.state_dict(),
                   stages=(INDEPENDENT,JOINT),modes=MODES,dose=DOSE))
    print(TAG+"_FROZEN",side,flush=True)
    del data
    reader = q.dual.identity.reader(project,side)
    utility = utility_samples(project,side,joined,fit,stack,warm,model,reader,batch)
    gates = fit_gates(side,utility)
    del utility
    for key,(net,mu,sd,cut,events) in gates.items():
        q.compact.save(out/(key+"-utility.pt"),dict(side=side,state=net.state_dict(),mean=mu,scale=sd,
                       cut=cut,steps=weak.RANK_STEPS,rates=weak.RATES,modes=MODES,dose=DOSE))
    print(TAG+"_GATES_FROZEN",side,flush=True)
    control = q.compact.teacher(project,side)
    results = [held(project,side,h,r,stack,warm,model,gates,reader,batch,control) for h,r in groups]
    params = {k:sum(p.numel() for p in model[k].parameters()) for k in model}
    params["utility"] = sum(p.numel() for p in net.parameters())
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(train),gate_fit=960,calibrate=240,
        hold=[len(r) for h,r in groups],events={k:z[-1] for k,z in gates.items()},
        arms=ARMS,modes=MODES,variants=weak.VARIANTS,parameters=params,training=history,
        thresholds={k:z[3].tolist() for k,z in gates.items()},panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Exposed source-U mechanism replay. IQ-only restoration training. Teacher only for calibration of gate and evaluation."))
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
        raise FileExistsError("Rotated-basis output already exists")
    run(args.project,args.side,out)
