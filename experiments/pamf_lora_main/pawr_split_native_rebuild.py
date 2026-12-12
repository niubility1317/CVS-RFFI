"""Independent full-waveform recovery: physical inverse, two-scale gain and peer filtering."""

import argparse
from copy import deepcopy
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_orthogonal_evidence as prior


q, parent, native = prior.q, prior.parent, prior.parent.native
power, rms, unit = prior.power, prior.rms, prior.unit
SEED = 2026121923
TAG = "PAWR_NATIVE_REBUILD"
BRANCHES = ("dura","gain","peer")
STEPS = {"dura":(1200,3400), "gain":(1400,3800), "peer":(2000,5400)}
GATE_STEPS = 1500
ARMS = ("original_dura","original_gain","dura_warm","gain_warm","peer_warm",
        "dura_old_action","gain_old_update","dura","gain","peer")
FUSIONS = ("two_packet","two_local","three_packet","three_local")


def channel(x):
    return torch.stack((x.real, x.imag), -2)


def iq(x):
    return torch.complex(x.select(-2,0), x.select(-2,1))


def stacked(*signals):
    return torch.cat([channel(x) if x.is_complex() else x.unsqueeze(-2) for x in signals], -2)


def erase_last(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Block(nn.Module):
    def __init__(self, width, dilation, *, periodic=False):
        super().__init__()
        self.transform = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation,
                      padding_mode="circular" if periodic else "zeros"),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, width, 1))

    def forward(self, z):
        return z + .5*self.transform(z)


def stack(nin, width, dilations, *, periodic=False):
    return nn.Sequential(nn.Conv1d(nin,width,1), *(Block(width, d, periodic=periodic) for d in dilations),
                         nn.GroupNorm(8,width), nn.SiLU())


@torch.no_grad()
def acquisition(paths, y):
    raw = y.unflatten(-1, (8,-1))
    if y.shape[-1] == 8192 and hasattr(paths.gain, "tracker"):
        tracked, rot, quality, *_ = paths.gain.tracker.track(channel(raw))
        quality = quality.unsqueeze(-1)
    else:
        tracked, rot = raw, torch.ones_like(raw[..., :1])
        local = unit(tracked)
        quality = (local[..., 1:]*local[..., :-1].conj()).mean(-1,keepdim=True).abs().clamp(0,1)
    scale = rms(tracked).clamp_min(1e-4)[...,None]
    edges = torch.cat((raw[..., :24], raw[..., -24:]), -1)
    return tracked/scale, rot, scale, quality, edges


class PhysicalInverse(nn.Module):
    """Re-identify H, main/image trajectories and variance before both trainable priors."""
    def __init__(self, branch):
        super().__init__()
        from experiments.pamf_action_restore.models import KERNEL_LENGTH
        self.prior = deepcopy(branch.prior)
        self.encoder = stack(13,64,(1,2,4,8))
        self.slow = nn.Sequential(nn.Conv1d(128,64,5,padding=2), nn.SiLU(),
                                  erase_last(nn.Conv1d(64,4,3,padding=1)))
        self.fir = nn.Sequential(nn.Linear(128,128), nn.SiLU(), erase_last(nn.Linear(128,2*KERNEL_LENGTH+1)))

    def original(self):
        return self.prior.parameters()

    def response(self, y, coarse, action, variance, count):
        from experiments.pamf_r46_cuda_graph.program import StaticAction
        error = y-action(coarse)
        logv = (variance.clamp_min(1e-9).log()/10.)[:, None].expand_as(y.real)
        z = self.encoder(stacked(y,coarse,error,action.adjoint(error),action.main,action.image,logv))
        # Tile-local and full-packet context with identical weights for all lengths.
        local = F.avg_pool1d(z,16,stride=16)
        across = local.unflatten(0,(count,-1)).mean((1,3))
        broadcast = across[:,None].expand(count,len(y)//count,-1).flatten(0,1)
        data = torch.cat((local,broadcast[..., None].expand_as(local)),1)
        update = self.fir(data.mean(-1)).tanh()
        dh = iq(update[:,:-1].reshape(len(y),2,-1)) * (.085 / action.length**.5)
        kernel = F.normalize(action.kernel+dh, dim=1)
        paths = F.interpolate(self.slow(data), size=y.shape[-1], mode="linear", align_corners=False).tanh()
        m = action.main + .10*iq(paths[:,:2])
        image = action.image + .045*iq(paths[:,2:])
        response = StaticAction(kernel,m,image)
        var = variance*(.85*update[:,-1]).exp()
        return response, var

    def forward(self, paths, y, inputs, *, original=False):
        obs, rot, scale = inputs[:3]
        tiles = y if y.shape[-1]==256 else obs.reshape(-1,256)
        with torch.no_grad():
            coarse, action, var = native.dura_input(paths.dura, tiles)
        if not original:
            action, var = self.response(tiles, iq(coarse), action, var, len(y))
        stages = native.dura_branch(self, tiles, coarse, action, var)
        first, end = native.pack_dura(y, stages, obs, rot, scale)
        return first, end


class SpectralGain(nn.Module):
    """Modify the gain before synthesis in full-frame and overlapping subframe spectra."""
    def __init__(self, branch):
        super().__init__()
        self.core = deepcopy(branch.core)
        if not hasattr(self.core,"innovation"):
            self.innovation = deepcopy(branch.innovation)
        self.long = self.predictor()
        self.short = self.predictor()

    @staticmethod
    def predictor():
        return nn.Sequential(stack(10,48,(1,2,3),periodic=True),erase_last(nn.Conv1d(48,4,1)))

    def original(self):
        yield from self.core.parameters()
        if hasattr(self,"innovation"):
            yield from self.innovation.parameters()

    def update(self, net, y, x, strength):
        diff = y-x
        relative = x*y.conj()/(1.+y.abs()*x.abs())
        p = (diff.abs().square().mean(-1,keepdim=True)+1e-7).sqrt()
        feat = torch.cat((native.spectral_features(y,x,diff,relative.real),
                          torch.stack((relative.real,p.expand_as(y.real).log1p()), -2)),-2)
        h = net(feat.flatten(0,1)).unflatten(0,y.shape[:2]).tanh()
        # A complex residual multiplier and a small direct shape correction.
        return strength*(iq(h[:,:,:2])*diff + .12*iq(h[:,:,2:])*x)

    def short_update(self, y, x):
        length = y.shape[-1]
        width = min(128,length//2)
        hop = width//2
        window = torch.hann_window(width, periodic=True, device=y.device).sqrt()
        def analysis(v):
            padded = torch.cat((v[...,1:hop+1].flip(-1),v,v[...,-hop-1:-1].flip(-1)), -1)
            frames = padded.unfold(-1,width,hop)*window
            return torch.fft.fft(frames.flatten(1,2),norm="ortho")
        a,b = analysis(y), analysis(x)
        add = torch.fft.ifft(self.update(self.short,a,b,.26),norm="ortho")
        chunks = (add*window).reshape(len(y),8,-1,2,hop)
        # At 50% overlap the two squared Hann analysis/synthesis weights sum to one.
        return (chunks[:,:,1:,0]+chunks[:,:,:-1,1]).flatten(-2)

    def forward(self, paths, y, inputs, *, original=False):
        observed, rot, scale, quality, edges = inputs
        coarse = self.core(observed,quality,scale,edges)[-1]
        mid = observed+.5*(coarse-observed)
        innovation = self.core.innovation if hasattr(self.core,"innovation") else self.innovation
        if original:
            result = mid+innovation(observed,mid)
        else:
            a,b,error,gain,band = innovation.coefficients(observed,mid)
            before = .5*gain*band*error
            extra = self.update(self.long,a,b,.24)*band
            intermediate = mid+torch.fft.ifft(before+extra,norm="ortho")
            result = intermediate+self.short_update(observed,intermediate)
        pack = lambda z: y+((z-observed)*rot*scale).flatten(-2)
        return pack(mid), pack(result)


def independent_peers(x):
    """Fit complex frame relations on one half and apply them only to the other."""
    batch, frames, size = x.shape
    even = torch.arange(size,device=x.device).remainder(2)==0
    identity = torch.eye(frames,dtype=torch.bool,device=x.device)
    def other(fold):
        data = unit(x[...,fold])
        c = (data@data.mH)/data.shape[-1]
        strength = c.abs().masked_fill(identity,0.).clamp(0.,1.)
        weights = torch.softmax((9.*strength).masked_fill(identity,-torch.inf),-1)
        rotated = c/c.abs().clamp_min(1e-6)
        estimate = (weights*rotated)@x
        confidence = (weights*strength.square()).sum(-1,keepdim=True)
        return estimate, confidence
    a,qa = other(~even)
    b,qb = other(even)
    return torch.where(even,a,b), torch.where(even,qa,qb)


class RepeatedSubspace(nn.Module):
    """Raw IQ only. Learn a widely-linear spectral inverse and a time-varying filter."""
    def __init__(self):
        super().__init__()
        self.spectrum = nn.Sequential(stack(10,80,(1,2,4,6),periodic=True),erase_last(nn.Conv1d(80,6,1)))
        self.temporal = nn.Sequential(stack(12,80,(1,2,4,8,16)),erase_last(nn.Conv1d(80,10,1)))

    def original(self):
        return iter(())

    def forward(self, paths, y, inputs):
        raw = y.unflatten(-1,(8,-1))
        level = rms(raw).clamp_min(1e-5)[...,None]
        x = raw/level
        peer, agreement = independent_peers(x)
        a,b,c = (torch.fft.fft(z,norm="ortho") for z in (x,peer,x.conj()))
        mag = a.abs()
        z = stacked(a,b,a-b,mag.log1p(),b.abs().log1p(),
                    mag.mean(1,keepdim=True).expand_as(mag).log1p(),agreement.mean(-1,keepdim=True).expand_as(mag))
        s = self.spectrum(z.flatten(0,1)).unflatten(0,x.shape[:2]).tanh()
        equalized = a + .65*iq(s[:,:,:2])*a + .28*iq(s[:,:,2:4])*c + .55*iq(s[:,:,4:])*(b-a)
        mid = torch.fft.ifft(equalized,norm="ortho")
        dx = (mid.roll(-1,-1)-mid.roll(1,-1))*.5
        d2 = mid.roll(-1,-1) + mid.roll(1,-1) - 2.*mid
        f = stacked(x,mid,peer,dx,d2,x.abs(),agreement)
        z = self.temporal(f.flatten(0,1)).unflatten(0,x.shape[:2]).tanh()
        out = mid+.32*iq(z[:,:,:2])*mid+.15*iq(z[:,:,2:4])*mid.conj()+.40*iq(z[:,:,4:6])*dx
        out = out+.12*iq(z[:,:,6:8])*d2 + .38*iq(z[:,:,8:])*(peer-mid)*agreement
        return (mid*level).flatten(-2), (out*level).flatten(-2)


def models_new(paths):
    return nn.ModuleDict(dict(dura=PhysicalInverse(paths.dura),gain=SpectralGain(paths.gain),
                              peer=RepeatedSubspace()))


def sample_roles(project, side, hold_seed=SEED):
    previous = (parent.marginal.SEED, parent.patch.SEED, parent.axis.SEED, parent.cross.SEED,
                parent.targets.SEED, parent.previous.SEED, parent.SEED, prior.previous.SEED,
                prior.study.SEED, *prior.repeat.SEEDS, prior.SEED)
    earlier = previous if hold_seed==SEED else previous[:previous.index(hold_seed)]
    excluded = tuple(((450,450), p) for p in earlier)
    bank,train,joined,fit,_,held,panels = parent.marginal.source_roles(
        project, side, seed=hold_seed, extra_exclusions=excluded, full_branch_fit=True)
    train_ids = set(bank["physical_u_rows"][train].tolist())
    gate_ids = set(joined["physical_u_rows"][fit].tolist())
    if len(train_ids)!=1800 or len(gate_ids)!=1200 or train_ids & gate_ids:
        raise ValueError("Branch and mixer training require disjoint source packets")
    return bank, train, joined, fit, held, panels


def replay_roles(project, side):
    if side!="wisig":
        raise ValueError("The physical-panel replay is for WiSig only")
    groups, seen = [], set()
    for seed in (*prior.repeat.SEEDS, prior.SEED):
        bank, train, joined, fit, held, panels = sample_roles(project, side, seed)
        for rows in panels:
            ids = set(held["physical_u_rows"][rows].tolist())
            if len(ids)!=450 or seen & ids:
                raise ValueError("The replay groups must be physically disjoint")
            seen.update(ids)
            groups.append((held,rows))
    if seen.intersection(bank["physical_u_rows"][train].tolist()) or seen.intersection(joined["physical_u_rows"][fit].tolist()):
        raise ValueError("Replay would overlap source training")
    return bank, train, joined, fit, groups


@torch.no_grad()
def training_bank(project, side, bank, rows, paths, batch):
    clean = bank["clean"][rows.tolist()]
    data = []
    for k, signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        baseline = [paths(y.cuda())[0].cpu() for y in signals.split(batch)]
        data.append((signals, torch.cat(baseline)))
        print(f"{TAG}_CACHE",side,k,len(rows),flush=True)
    return clean, torch.stack([x[0] for x in data],1), torch.stack([x[1] for x in data],1)


def pair_target(y, x):
    return native.net.aligned_reference(y[:,None], x).squeeze(1)


def waveform_risk(z, target):
    level = power(target).clamp_min(1e-7)
    wave = power(z-target)/level
    # Local normalized covariance retains phase increments and relative envelope.
    width = 32 if z.shape[-1]==256 else 128
    block = z.unflatten(-1,(-1,width))
    truth = target.unflatten(-1,(-1,width))
    norm = level[:,None]
    def signature(value):
        energy = power(value).clamp_min(1e-7)
        lags = [prior.mean_product(value[...,k:],value[...,:-k])/energy for k in (1,4,8)]
        return torch.stack((.25*(energy/norm).clamp_min(1e-7).log(),
                            *[c for lag in lags for c in (lag.real,lag.imag)]),-1)
    a, b = signature(block), signature(truth)
    shape = (a-b).square().mean((1,2))
    x, t = (torch.fft.fft(s,norm="ortho").abs() for s in (block,truth))
    magnitude = (x-t).square().mean((1,2))/level
    return wave+.20*magnitude+.15*shape


def paired_loss(y, first, out, target, old, clean):
    risk = waveform_risk(out,target)
    before = waveform_risk(old,target)
    change = power(out-old)/power(y).clamp_min(1e-7)
    base = power(y-target)/power(y).clamp_min(1e-7)
    after = risk+.15*waveform_risk(first,target)+1.5*(risk-before).relu()
    return ((after + torch.where(clean, .10, .025)*change)/(base+.02)).mean()


def fit_branch(paths, model, name, data, side, batch, *, objective=None, timer=None):
    clean, signals, teacher = data
    warm, total = STEPS[name]
    old = list(model.original())
    known = {id(p) for p in old}
    new = [p for p in model.parameters() if id(p) not in known]
    for p in old:
        p.requires_grad_(False)
    for p in new:
        p.requires_grad_(True)
    generator = torch.Generator().manual_seed(SEED)
    logs = []
    for step in range(1,total+1):
        if step in (1,warm+1):
            groups = [dict(params=new, lr=(.00038 if step==1 else .00016))]
            if old and step>warm:
                for p in old:
                    p.requires_grad_(True)
                groups.append(dict(params=old,lr=.000018))
            optimizer = torch.optim.AdamW(groups,weight_decay=.008)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,warm if step==1 else total-warm,eta_min=2e-6)
        idx = torch.randint(len(clean),(batch,),generator=generator)
        x = clean[idx].cuda()
        if step%5==0:
            y, _ = prior.study.synthesized(x, SEED+step*37, 1+(step//5)%2)
            with torch.no_grad():
                if timer is not None:
                    y = timer(y)
                baseline = y if name=="peer" else paths(y)[0][:, BRANCHES.index(name)]
            identity = torch.zeros(len(y),dtype=torch.bool,device=y.device)
        else:
            view = torch.randint(5,(batch,),generator=generator)
            view = torch.where(view>2,view-2,view)
            y = signals[idx,view].cuda()
            baseline = y if name=="peer" else teacher[idx,view,BRANCHES.index(name)].cuda()
            identity = (view==0).cuda()
        inputs = None if name=="peer" else acquisition(paths,y)
        first,out = model(paths,y,inputs)
        loss = (paired_loss(y,first,out,pair_target(y,x),baseline,identity) if objective is None
                else objective(y,first,out,x,baseline,identity))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1,warm,warm+1,total) or step%500==0:
            if not bool(loss.isfinite() and norm>0):
                raise ValueError("Invalid full branch optimization")
            logs.append([step,float(loss.detach()),float(norm)])
            print(f"{TAG}_FIT",side,name,*logs[-1],flush=True)
        if step==warm:
            snapshot = deepcopy(model).eval().requires_grad_(False)
    model.eval().requires_grad_(False)
    return snapshot,logs


def window_features(y, candidates):
    width = 32 if y.shape[-1]==256 else 128
    x = y.unflatten(-1,(-1,width))[:,None]
    z = candidates.unflatten(-1,(-1,width))
    e = z-x
    xpower = power(x).clamp_min(1e-8)
    corr = prior.mean_product(unit(z),unit(x))
    def shape(t):
        z = unit(t)
        spec = torch.fft.fft(z,norm="ortho").abs().log1p()
        lags = [prior.mean_product(z[...,j:],z[...,:-j]) for j in (1,2,4,8)]
        return torch.stack(((power(t)/xpower).log1p(),spec.mean(-1),spec.std(-1),z.abs().amax(-1),
                            *[f for lag in lags for f in (lag.real,lag.imag)]),-1)
    return torch.cat((shape(z),shape(e),shape(x).expand(-1,len(BRANCHES),-1,-1),
                      torch.stack((corr.real,corr.imag),-1)), -1).clamp(-10.,10.)


class WaveformRisk(nn.Module):
    """One score function across unordered full IQ reconstructors."""
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(38,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU())
        self.out = nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self, features):
        h = self.mlp(features)
        global_h = h.mean(2,keepdim=True).expand_as(h)
        return self.out(torch.cat((h,global_h),-1)).squeeze(-1)


@torch.no_grad()
def gate_data(project,side,bank,rows,paths,models,batch):
    parts = []
    for v, signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            x = bank["clean"][rows[i:i+len(y)].tolist()].cuda()
            inputs = acquisition(paths,y)
            waves = torch.stack([models[k](paths,y,inputs)[1] for k in BRANCHES],1)
            f = window_features(y,waves)
            width = y.shape[-1]//f.shape[2]
            target = pair_target(y,x)
            error = power((waves-target[:,None]).unflatten(-1,(-1,width)))
            norm = power(target.unflatten(-1,(-1,width))).clamp_min(1e-6)
            risk = (error/norm[:,None]+.0005).log().clamp(-9.,5.)
            parts.append((f.cpu(),risk.cpu()))
        print(f"{TAG}_GATE_CACHE",side,v,len(rows),flush=True)
    return parent.pack_cache(parts)


def fit_risk(net,data,side):
    opt = torch.optim.AdamW(net.parameters(),lr=.0009,weight_decay=.01)
    gen = torch.Generator().manual_seed(SEED+20)
    trace = []
    for step in range(1,GATE_STEPS+1):
        idx = torch.randint(len(data[0]),(32,),generator=gen)
        feature, target = (v[idx].cuda() for v in data)
        pred = net(feature)
        prob = (-target/.45).softmax(1)
        loss = F.smooth_l1_loss(pred,target) - .5*(prob*F.log_softmax(-pred/.45,1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        if step in (1,500,1000,GATE_STEPS):
            trace.append(float(loss.detach()))
            print(f"{TAG}_RISK",side,step,trace[-1],flush=True)
    net.eval().requires_grad_(False)
    return trace


def packet_weights(score):
    cost = score.mean(-1)
    best = cost.eq(cost.amin(1,keepdim=True)).float()
    return best/best.sum(1,keepdim=True)


def fuse(y,candidates,score,keep,packet):
    z = candidates[:,keep]
    s = score[:,keep]
    width = y.shape[-1]//s.shape[-1]
    if packet:
        return (z*packet_weights(s)[...,None]).sum(1)
    w = (-s/.20).softmax(1)
    return (z.unflatten(-1,(-1,width))*w[...,None]).sum(1).flatten(-2)


def fusion_menu(y, candidates, score):
    options, removals, matched, unavailable = [], [], [], []
    width = y.shape[-1]//score.shape[-1]
    for keep in ((0,1),(0,1,2)):
        for packet in (True,False):
            joint = fuse(y,candidates,score,keep,packet)
            single = [fuse(y,candidates,score,tuple(i for i in keep if i!=j),packet) for j in keep]
            if len(keep)==2:
                single.append(joint)
            others = torch.stack(single,1)
            change = (others-y[:,None]).unflatten(-1,(-1,width))
            norm = power((joint-y).unflatten(-1,(-1,width))).sqrt()
            valid = (power(change)>1e-16).all(1)
            unavailable.append((~valid & (norm>1e-8)).sum(1))
            shared = norm*valid
            comparison = unit(change)*shared[:,None,:,None]
            if (power(comparison).sqrt()-shared[:,None]).abs().amax()>3e-6:
                raise ValueError("A matched ablation changed local power")
            restricted = torch.where(valid[...,None],joint.unflatten(-1,(-1,width)),y.unflatten(-1,(-1,width)))
            options.append(joint)
            removals.append(others)
            matched.append(torch.cat((restricted.flatten(-2)[:,None],y[:,None]+comparison.flatten(-2)),1))
    return torch.stack(options,1),torch.stack(removals,1),torch.stack(matched,1),torch.stack(unavailable,1)


@torch.no_grad()
def full_outputs(paths, y, models, warm, risk):
    original, _ = paths(y)
    inputs = acquisition(paths,y)
    early = [warm[k](paths,y,inputs)[1] for k in BRANCHES]
    removed = [models[k](paths,y,inputs,original=True)[1] for k in BRANCHES[:2]]
    current = torch.stack([models[k](paths,y,inputs)[1] for k in BRANCHES],1)
    score = risk(window_features(y,current))
    joint, singles, matched, unavailable = fusion_menu(y,current,score)
    waves = torch.cat((original,torch.stack(early+removed,1),current,joint,
                       singles.flatten(1,2),matched.flatten(1,2)),1)
    return waves,score,unavailable


def summarize(side, hit, metrics, score, unavailable):
    valid = torch.ones(len(hit),dtype=torch.bool)
    cmp = q.ratio.residual.fixed.robust.compare
    n,m = len(ARMS),len(FUSIONS)
    singles = hit[:,:n]
    native_hit = singles[:,0 if side=="wisig" else 1]
    raw, pawr = hit[:,-2:].T
    joint = hit[:,n:n+m]
    without = hit[:,n+m:n+4*m].unflatten(1,(m,3))
    matched = hit[:,n+4*m:-2].unflatten(1,(m,4))
    old, current = singles[:,:2],singles[:,7:10]
    out = dict(rows=len(hit), raw=int(raw.sum()), native=int(native_hit.sum()), pawr=int(pawr.sum()),
               original_union=int(old.any(1).sum()), new_union=int(current.any(1).sum()),
               new_only=int((current.any(1)&~old.any(1)).sum()),lost=int((~current.any(1)&old.any(1)).sum()),
               arms={},fusions={})
    for i, name in enumerate((*ARMS,*FUSIONS)):
        value = hit[:,i]
        row = dict(correct=int(value.sum()),vs_native=cmp(value,native_hit,valid),vs_pawr=cmp(value,pawr,valid),
                   vs_dura=cmp(value,old[:,0],valid),vs_gain=cmp(value,old[:,1],valid),
                   error_sum=float(metrics[:,i].double().sum()))
        if i<n:
            if 7<=i<=9:
                j = i-7
                row["vs_warm"] = cmp(value,singles[:,2+j],valid)
                if j<2:
                    row["vs_bypass"] = cmp(value,singles[:,5+j],valid)
                row["unique"] = int((value & (current.sum(1)==1)).sum())
                row["novel"] = int((value & (current.sum(1)==1) & ~old.any(1)).sum())
            out["arms"][name] = row
            continue
        k=i-n
        count=2 if k<2 else 3
        available = current[:,:count]
        s = score[:,:count]
        weights = packet_weights(s) if k%2==0 else (-s/.20).softmax(1).mean(2)
        row.update(weights=weights.sum(0).tolist(),joint_only=int((value&~available.any(1)).sum()),
                   missed=int((~value&available.any(1)).sum()),
                   vs_single={b:cmp(value,current[:,j],valid) for j,b in enumerate(BRANCHES[:count])},
                   unmatched_windows=int(unavailable[:,k].sum()),
                   natural={b:cmp(value,without[:,k,j],valid) for j,b in enumerate(BRANCHES[:count])},
                   matched={b:cmp(matched[:,k,0],matched[:,k,j+1],valid) for j,b in enumerate(BRANCHES[:count])})
        out["fusions"][name]=row
    return out


@torch.no_grad()
def evaluate(project, side, bank, rows, paths, models, warm, risk, reader, batch):
    clean = bank["clean"][rows.tolist()]
    labels = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    comp, amp, dose, cap = q.compact.teacher(project, side)
    results=[]
    for v, signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        cache=[]
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            waves,score,unavailable = full_outputs(paths,y,models,warm,risk)
            fixed = q.compact.forward(comp,amp,dose,cap,y)
            all_iq = torch.cat((waves,torch.stack((y,fixed),1)),1)
            logits = q.study.classified(reader,all_iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            hit=logits.argmax(2)==labels[i:i+len(y),None]
            target = pair_target(y,clean[i:i+len(y)].cuda())
            cost = power(waves[:,:len(ARMS)+len(FUSIONS)]-target[:,None])/power(target).clamp_min(1e-7)[:,None]
            if not bool(cost.isfinite().all() and score.isfinite().all()):
                raise ValueError("Nonfinite source measurements")
            cache.append((hit.cpu(),cost.cpu(),score.cpu(),unavailable.cpu()))
        results.append(summarize(side,*parent.pack_cache(cache)))
        print(f"{TAG}_HELD",side,v,len(rows),flush=True)
    return results


@torch.no_grad()
def smoke(side,paths,models,risk):
    y = torch.randn(3,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    inputs = acquisition(paths,y)
    original = paths(y)[0]
    values = torch.stack([models[k](paths,y,inputs)[1] for k in BRANCHES],1)
    torch.testing.assert_close(values[:,:2],original,atol=5e-6,rtol=5e-5)
    torch.testing.assert_close(values[:,2],y,atol=4e-6,rtol=4e-5)
    demo = torch.cat((original,(y*.97).unsqueeze(1)),1)
    scores = risk(window_features(y,demo))
    other = risk(window_features(y,demo.flip(1)))
    torch.testing.assert_close(scores.flip(1),other,atol=2e-6,rtol=1e-5)
    ties = torch.zeros_like(scores)
    torch.testing.assert_close(fuse(y,demo,ties,(0,1,2),True),demo.mean(1),rtol=1e-5,atol=2e-6)
    fusion_menu(y,demo,scores)
    print(f"{TAG}_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def run(project,side,out,*,wisig_replay=False):
    start = time.perf_counter()
    paths,_ = q.prior.source_parent(project,side)
    torch.manual_seed(SEED)
    models = models_new(paths).cuda().eval()
    risk = WaveformRisk().cuda()
    smoke(side,paths,models,risk)
    if wisig_replay:
        bank,train,joined,fit,groups = replay_roles(project,side)
    else:
        bank,train,joined,fit,held,panels = sample_roles(project,side)
        groups = [(held,rows) for rows in panels]
    print(f"{TAG}_ROLES",side,len(train),len(fit),len(groups),flush=True)
    batch = 40 if side=="wisig" else 8
    data = training_bank(project,side,bank,train,paths,batch)
    logs,warm = {},nn.ModuleDict()
    for j,k in enumerate(BRANCHES):
        size = (48,48,48)[j] if side=="wisig" else (4,8,8)[j]
        warm[k],logs[k] = fit_branch(paths,models[k],k,data,side,size)
        q.compact.save(out/(k+"-branch.pt"),dict(side=side,name=k,state=models[k].state_dict(),
                       warm=warm[k].state_dict(),steps=STEPS[k]))
        print(f"{TAG}_FROZEN",side,k,flush=True)
    del data
    features = gate_data(project,side,joined,fit,paths,models,batch)
    logs["risk"] = fit_risk(risk,features,side)
    with torch.no_grad():
        f = features[0][-16:].cuda()
        torch.testing.assert_close(risk(f).flip(1),risk(f.flip(1)),rtol=1e-5,atol=3e-6)
    del features
    q.compact.save(out/"waveform-risk.pt",dict(side=side,state=risk.state_dict(),names=BRANCHES,steps=GATE_STEPS))
    print(f"{TAG}_SWAP_PASS",side,flush=True)
    # The frozen same-side recognizer is first loaded after every new IQ model is fixed.
    reader = q.dual.identity.reader(project,side)
    results = [evaluate(project,side,held,rows,paths,models,warm,risk,reader,batch) for held,rows in groups]
    params = {k:sum(p.numel() for p in net.parameters()) for k,net in models.items()}
    params["dura_frozen_front"] = sum(p.numel() for p in paths.dura.frozen.parameters())
    params["risk"] = sum(p.numel() for p in risk.parameters())
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(train),gate_fit=len(fit),
        hold=[len(r) for _,r in groups],wisig_replay=wisig_replay,arms=ARMS,fusions=FUSIONS,panels=results,training=logs,
        parameters=params,elapsed_seconds=time.perf_counter()-start,
        claim="Full packet single-domain branch rebuilding. No labels or recognizer gradients in any IQ training."))
    print(f"{TAG}_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--wisig-replay",action="store_true")
    args=p.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or (out/"source-u.json").exists():
        raise FileExistsError("Full-branch output already exists")
    run(args.project,args.side,out,wisig_replay=args.wisig_replay)
