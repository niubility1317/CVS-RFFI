"""Fix the paired signal coordinate and learn timing for the two direct spectral inverses."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_native_rebuild as base


q, power, rms, unit = base.q, base.power, base.rms, base.unit
SEED, SPAN, SYNC_STEPS = 2026121933, 32, 1900
TAG = "PAWR_TIMING_RECOVERY"
EXTRA = ("timing_only","timing_reflect","timing_old_dura","timing_old_gain","gain_unshifted","peer_unshifted")


def corr(x, y):
    return base.prior.mean_product(unit(x), unit(y))


@torch.no_grad()
def peak_lag(y, x):
    """Take only valid pairs, fixed center aperture for every competing delay."""
    n = y.shape[-1]
    clean = x[:,SPAN:-SPAN]
    core = F.pad(clean,(SPAN,SPAN))
    lags = torch.arange(-SPAN,SPAN+1,device=y.device)
    spectrum = torch.fft.fft(y)*torch.fft.fft(core).conj()
    dots = torch.fft.ifft(spectrum).index_select(-1,lags.remainder(n))
    energy = F.pad(y.abs().square().cumsum(-1),(1,0))
    measured = energy[:,n-SPAN+lags]-energy[:,SPAN+lags]
    scale = (measured*clean.abs().square().sum(-1,keepdim=True)).clamp_min(1e-8).sqrt()
    agreement = (dots.abs()/scale).clamp_max(1.)
    best = (agreement-.02*(lags!=0)).argmax(-1)
    return lags[best],agreement[:,SPAN],agreement.gather(1,best[:,None])[:,0]


def shift(y, lag, *, complete=True):
    """Advance the measured IQ. Fill only exposed ends, without wrapping the packet."""
    n = y.shape[-1]
    index = torch.arange(n,device=y.device)[None]+lag[:,None]
    reflected = (n-1-((index.abs()-(n-1)).abs())).long()
    simple = y.gather(1,reflected)
    if not complete:
        return simple
    # Estimate the repetition and complex ratio from the received packet only.
    offsets = torch.arange(SPAN,min(n//2,256)+1,device=y.device)
    auto = torch.fft.ifft(torch.fft.fft(y,n=2*n).abs().square())[...,offsets]
    energy = F.pad(y.abs().square().cumsum(-1),(1,0))
    norm = (energy[:,n-offsets]*(energy[:,-1:]-energy[:,offsets])).clamp_min(1e-7).sqrt()
    coherence = (auto.abs()/norm).clamp(0.,1.)
    best = coherence.argmax(-1,keepdim=True)
    confidence = ((coherence.gather(1,best)-.15)/.65).clamp(0.,1.)
    delay = offsets[best]
    selected = auto.gather(1,best)
    rotation = selected/selected.abs().clamp_min(1e-8)
    previous = y.gather(1,(index-delay).clamp(0,n-1))*rotation
    following = y.gather(1,(index+delay).clamp(0,n-1))*rotation.conj()
    peer = torch.where(index<0,following,previous)
    missing = (index<0)|(index>=n)
    return torch.where(missing,simple+confidence*(peer-simple),simple)


class Timing(nn.Module):
    """Predict a shift from one IQ only, without signal name or known simulator delay."""
    def __init__(self):
        super().__init__()
        self.encoder = base.stack(9,48,(1,2,4,8))
        self.out = nn.Sequential(nn.Linear(48*16,160),nn.SiLU(),nn.Linear(160,2*SPAN+1))

    def forward(self, y):
        z = unit(y)
        dx = z-z.roll(1,-1)
        duty = z*z.roll(1,-1).conj()
        x = base.stacked(z, dx, duty, z.abs(),dx.abs(),(z-z.roll(8,-1)).abs())
        # Use both the beginning and the whole packet. This limit also bounds long-frame memory.
        x = .5*x[...,:256]+.5*F.adaptive_avg_pool1d(x,256)
        return self.out(F.adaptive_avg_pool1d(self.encoder(x),16).flatten(1))

    def predict(self, y):
        return self(y).argmax(1)-SPAN


def fit_time(timer, data, side):
    raw, views, _ = data
    y = views.flatten(0,1)
    x = raw[:,None].expand_as(views).flatten(0,1)
    info = [peak_lag(y[i:i+64].cuda(),x[i:i+64].cuda()) for i in range(0,len(y),64)]
    lag, zero, best = (v.cpu() for v in base.parent.pack_cache(info))
    stats = []
    for k in range(3):
        ls = lag[k::3]
        row = dict(peak=torch.bincount(ls+SPAN,minlength=2*SPAN+1).tolist(),
                   zero=float(zero[k::3].mean()),best=float(best[k::3].mean()))
        stats.append(row)
        print(f"{TAG}_LAGS",side,k,int(ls.mode().values),int((ls==0).sum()),row["zero"],row["best"],flush=True)
    rng = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.AdamW(timer.parameters(),lr=.0008,weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,SYNC_STEPS,eta_min=1e-5)
    for step in range(1,SYNC_STEPS+1):
        idx = torch.randint(len(y),(48,),generator=rng)
        z, label = y[idx].cuda(), lag[idx].cuda()
        if step%5==0:
            extra = torch.randint(-8,9,(len(z),),generator=rng).cuda()
            extra = (label+extra).clamp(-SPAN,SPAN)-label
            z = shift(z,-extra,complete=False)
            label = label+extra
        logits = timer(z)
        loss = F.cross_entropy(logits,label+SPAN,label_smoothing=.005)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(timer.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in (1,500,1000,1500,SYNC_STEPS):
            print(f"{TAG}_TIMING",side,step,float(loss.detach()),flush=True)
    timer.eval().requires_grad_(False)
    return stats


@torch.no_grad()
def realigned_cache(paths, timer, data, batch):
    raw, signals, baseline = data
    values = []
    for y in signals.flatten(0,1).split(batch):
        y = y.cuda()
        values.append(shift(y,timer.predict(y)).cpu())
    aligned = torch.cat(values,0).reshape_as(signals)
    # Same-side clean is used only in the loss. The new branch starting point is
    # obtained on its own new timeline, without any other branch's output.
    gain = []
    for y in aligned.flatten(0,1).split(batch):
        y=y.cuda()
        obs,mid,rot,scale,innovation = base.native.gain_input(paths,y)
        restored = base.native.gain_branch(obs,mid,innovation)[1]
        gain.append((y+((restored-obs)*rot*scale).flatten(-2)).cpu())
    bank = baseline.clone()
    bank[:,:,1] = torch.cat(gain,0).reshape_as(signals)
    return raw,aligned,bank


def coordinate_loss(y, first, out, clean_iq, old, clean):
    # The reference chronology is the transmitted clean packet's. Fit nuisance
    # amplitude/phase against this branch's own unmodified output, not a delayed input.
    reference = base.pair_target(old,clean_iq)
    ref_power = power(reference).clamp_min(1e-7)
    risk = base.waveform_risk(out,reference)
    prior = base.waveform_risk(old,reference)
    change = power(out-old)/ref_power
    aux = base.waveform_risk(first,reference)
    protect = .20*change + 2.*(risk-prior).relu()
    shape = 1.-corr(out,clean_iq).abs().clamp_max(1.)
    stable = (risk+.05*aux+protect+.10*shape)/(prior+.015)
    return torch.where(clean,5.*(risk+.10*aux+change),stable).mean()


@torch.no_grad()
def prepared(paths, timer, y):
    lag = timer.predict(y)
    fixed = shift(y,lag)
    return fixed, lag, base.acquisition(paths,y), base.acquisition(paths,fixed)


def independent(paths, y, fixed, raw_inputs, fixed_inputs, models):
    return torch.stack((models.dura(paths,y,raw_inputs)[1],models.gain(paths,fixed,fixed_inputs)[1],
                        models.peer(paths,fixed,None)[1]),1)


def paired_nmse(outputs,x):
    target = x[:,None].expand_as(outputs)
    aligned = base.pair_target(outputs.flatten(0,1),target.flatten(0,1)).reshape_as(outputs)
    return power(outputs-aligned)/power(aligned).clamp_min(1e-7),aligned


@torch.no_grad()
def score_cache(project,side,bank,rows,paths,models,timer,batch):
    results = []
    for v, signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            x = bank["clean"][rows[i:i+len(y)].tolist()].cuda()
            fixed,_,raw_inputs,fixed_inputs = prepared(paths,timer,y)
            z = independent(paths,y,fixed,raw_inputs,fixed_inputs,models)
            f = base.window_features(fixed,z)
            _,target = paired_nmse(z,x)
            width = y.shape[-1]//f.shape[2]
            damage = power((z-target).unflatten(-1,(-1,width)))
            level = power(target.unflatten(-1,(-1,width))).clamp_min(1e-6)
            value = (damage/level+.0005).log().clamp(-9.,5.)
            results.append((f.cpu(),value.cpu()))
        print(f"{TAG}_RISK_CACHE",side,v,len(rows),flush=True)
    return base.parent.pack_cache(results)


@torch.no_grad()
def endpoints(paths, y, models, warm, risk, timer):
    fixed,lag,raw_inputs,fixed_inputs = prepared(paths,timer,y)
    original = paths(y)[0]
    early = independent(paths,y,fixed,raw_inputs,fixed_inputs,warm)
    removed = torch.stack((models.dura(paths,y,raw_inputs,original=True)[1],
                           models.gain(paths,fixed,fixed_inputs,original=True)[1]),1)
    current = independent(paths,y,fixed,raw_inputs,fixed_inputs,models)
    features = base.window_features(fixed,current)
    scores = risk(features)
    joint, singles, matched, unavailable = base.fusion_menu(y,current,scores)
    waves = torch.cat((original,early,removed,current,joint,singles.flatten(1,2),matched.flatten(1,2)),1)
    additional = torch.cat((fixed[:,None],shift(y,lag,complete=False)[:,None],paths(fixed)[0],
                models.gain(paths,y,raw_inputs)[1][:,None],models.peer(paths,y,None)[1][:,None]),1)
    return waves,additional,scores,unavailable,lag


@torch.no_grad()
def evaluate(project,side,bank,rows,paths,models,warm,risk,timer,reader,batch):
    clean = bank["clean"][rows.tolist()]
    labels = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    comp,amp,dose,cap = q.compact.teacher(project,side)
    panels = []
    for view, signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        parts = []
        for i in range(0,len(rows),batch):
            y = signals[i:i+batch].cuda()
            waves,extra,scores,missing,lag = endpoints(paths,y,models,warm,risk,timer)
            fixed = q.compact.forward(comp,amp,dose,cap,y)
            iq = torch.cat((waves, torch.stack((y,fixed),1),extra),1)
            logits = q.study.classified(reader,iq,batch,q.dual.identity.CLASSES_PER_SIDE[side])
            all_hit = logits.argmax(2)==labels[i:i+len(y),None]
            # Compute reference timing and paired errors only after freezing all waveform outputs.
            x = clean[i:i+len(y)].cuda()
            true,zero,best = peak_lag(y,x)
            timed = corr(extra[:,0],x).abs()
            readouts = torch.cat((waves[:,:len(base.ARMS)+len(base.FUSIONS)],extra),1)
            loss,_ = paired_nmse(readouts,x)
            old_target = base.pair_target(y,x)
            old_loss = power(readouts-old_target[:,None])/power(old_target).clamp_min(1e-7)[:,None]
            correlation = corr(readouts,x[:,None]).abs()
            evidence = torch.stack((zero,best,timed),1)
            if not all(bool(z.isfinite().all()) for z in (loss,old_loss,correlation,evidence,logits)):
                raise ValueError("Invalid prediction or timing diagnostic")
            parts.append(tuple(t.cpu() for t in (all_hit,loss,old_loss,correlation,scores,missing,true,lag,evidence)))
        all_hit,loss,old_loss,correlation,scores,missing,true,lag,evidence = base.parent.pack_cache(parts)
        hit, controls = all_hit[:,:-len(EXTRA)],all_hit[:,-len(EXTRA):]
        record = base.summarize(side,hit,loss,scores,missing)
        native = hit[:,0 if side=="wisig" else 1]
        pawr = hit[:,-1]
        cmp = q.ratio.residual.fixed.robust.compare
        all_rows = torch.ones_like(native)
        timing = dict(observed=torch.bincount(true+SPAN,minlength=2*SPAN+1).tolist(),
                      predicted=torch.bincount(lag+SPAN,minlength=2*SPAN+1).tolist(),
                      exact=int((true==lag).sum()),within_one=int(((true-lag).abs()<=1).sum()),
                      evidence=evidence.double().sum(0).tolist())
        extras = {}
        for k,name in enumerate(EXTRA):
            value = controls[:,k]
            extras[name] = dict(correct=int(value.sum()), vs_native=cmp(value,native,all_rows),
                                vs_pawr=cmp(value,pawr,all_rows), vs_gain=cmp(value,hit[:,1],all_rows),
                                error_sum=float(loss[:,k-len(EXTRA)].double().sum()))
        record["arms"]["gain"]["vs_unshifted"] = cmp(hit[:,8],controls[:,4],all_rows)
        record["arms"]["gain"]["vs_timed_old"] = cmp(hit[:,8],controls[:,3],all_rows)
        record["arms"]["peer"]["vs_unshifted"] = cmp(hit[:,9],controls[:,5],all_rows)
        record["arms"]["peer"]["vs_timed_input"] = cmp(hit[:,9],controls[:,0],all_rows)
        record.update(timing=timing,extras=extras,old_error_sums=old_loss.double().sum(0).tolist(),
                      correlations=correlation.double().sum(0).tolist())
        panels.append(record)
        print(f"{TAG}_HELD",side,view,len(rows),flush=True)
    return panels


def run(project,side,out):
    started = time.perf_counter()
    paths,_ = q.prior.source_parent(project,side)
    torch.manual_seed(base.SEED)
    models = base.models_new(paths).cuda().eval()
    risk = base.WaveformRisk().cuda()
    base.smoke(side,paths,models,risk)
    torch.manual_seed(SEED)
    timer = Timing().cuda()
    if side=="wisig":
        bank,train,joined,fit,groups = base.replay_roles(project,side)
    else:
        bank,train,joined,fit,held,panels = base.sample_roles(project,side)
        groups = [(held,r) for r in panels]
    batch = 40 if side=="wisig" else 8
    print(f"{TAG}_ROLES",side,len(train),len(fit),len(groups),flush=True)
    data = base.training_bank(project,side,bank,train,paths,batch)
    monitor = fit_time(timer,data,side)
    q.compact.save(out/"timing.pt",dict(side=side,state=timer.state_dict(),steps=SYNC_STEPS))
    q.dual.bench.write_json(out/"training-lags.json",dict(side=side,span=SPAN,training=monitor))
    logs,warm = {},nn.ModuleDict()
    for j,k in enumerate(base.BRANCHES):
        if k=="gain":
            data = realigned_cache(paths,timer,data,batch)
        size = 48 if side=="wisig" else (4,8,8)[j]
        align = None if k=="dura" else lambda z:shift(z,timer.predict(z))
        warm[k],logs[k] = base.fit_branch(paths,models[k],k,data,side,size,
                                          objective=coordinate_loss,timer=align)
        q.compact.save(out/(k+"-branch.pt"),dict(side=side,name=k,state=models[k].state_dict(),
                       warm=warm[k].state_dict(),steps=base.STEPS[k]))
        print(f"{TAG}_FROZEN",side,k,flush=True)
    del data
    features = score_cache(project,side,joined,fit,paths,models,timer,batch)
    logs["risk"] = base.fit_risk(risk,features,side)
    with torch.no_grad():
        f = features[0][-16:].cuda()
        torch.testing.assert_close(risk(f).flip(1),risk(f.flip(1)),rtol=1e-5,atol=3e-6)
    del features
    q.compact.save(out/"waveform-risk.pt",dict(side=side,state=risk.state_dict(),steps=base.GATE_STEPS))
    print(f"{TAG}_SWAP_PASS",side,flush=True)
    reader = q.dual.identity.reader(project,side)
    results = [evaluate(project,side,held,rows,paths,models,warm,risk,timer,reader,batch) for held,rows in groups]
    params = {k:sum(p.numel() for p in net.parameters()) for k,net in models.items()}
    params["dura_frozen_front"] = sum(p.numel() for p in paths.dura.frozen.parameters())
    params["risk"] = sum(p.numel() for p in risk.parameters())
    params["timing"] = sum(p.numel() for p in timer.parameters())
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,train=len(train),gate_fit=len(fit),
        hold=[len(r) for _,r in groups],arms=base.ARMS,fusions=base.FUSIONS,extras=EXTRA,
        panels=results,training=logs,parameters=params,elapsed_seconds=time.perf_counter()-started,
        claim="Source-U paired delay fit and independent full-branch recovery. Exposed replay only."))
    print(f"{TAG}_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("run",type=Path)
    args=p.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or (out/"source-u.json").exists():
        raise FileExistsError("Timing experiment output already exists")
    run(args.project,args.side,out)
