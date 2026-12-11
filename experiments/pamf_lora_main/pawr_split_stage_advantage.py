"""Learn benefit over the same-packet physical fusion and validate a bounded switch."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_stage_selector as q


SEED, STEPS = 2026121693, 3000
PARENT = "20261212-phase1-pawr-stage-selector-lora-wisig-s2026121681-r01"
REFERENCE = 2
WEIGHT = (3.,4.)
READOUTS = ("physical","early","old_paired","always_switch","net_switch","bounded_switch","calibrated_joint","calibrated_open")


def roles(project,side):
    ratio,cg = q.ratio,q.cg
    s = q.m.previous.spatial
    sym = ratio.residual.symmetric
    op = sym.opportunity
    before = ((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
              (cg.profile.SIZES,cg.profile.SEED),(cg.SIZES,cg.SEED))
    fit_bank,(fit,tune) = ratio.adoption.source(project,side,sizes=op.SIZES,seed=op.SEED,
        exclude_adoption=True,exclude_partitions=before,selected_roles=(0,1))
    tune = tune[::2]
    if side=="lora":
        hold_bank,(*_,a,b) = ratio.residual.source_roles(project,side,reuse_source_fit=True)
        hold = (a,b)
    else:
        used = before+((op.SIZES,op.SEED),(sym.SIZES,sym.SEED),(ratio.residual.SIZES,ratio.residual.SEED),
            ((450,450),ratio.SEED),((450,450),s.SEED),((450,450),q.m.previous.SEED),
            ((450,450),q.m.SEED),((450,450),q.stage.SEED),((450,450),q.SEED))
        hold_bank,hold = ratio.adoption.source(project,side,sizes=(450,450),seed=SEED,
                                               exclude_adoption=True,exclude_partitions=used)
    phys = hold_bank["physical_u_rows"][np.concatenate(hold)]
    if not set(fit_bank["physical_u_rows"].tolist()).isdisjoint(phys.tolist()):
        raise ValueError("Stage advantage evaluation overlaps fitting or tuning packets")
    return fit_bank,fit,tune,hold_bank,hold


def expanded_fit(project,side,bank,rows):
    yield from q.prior.prev.source_views(project,side,bank,rows)
    replay = q.prior.prev.replay
    names = q.dual.bench.SCENES
    ids,groups = bank["physical_u_rows"],bank["source_group_rows"]
    clean = bank["clean"][rows.tolist()]
    wave = [np.asarray(x.tolist(),dtype=np.complex64) for x in clean]
    choices = np.random.default_rng(SEED).permutation(np.resize(np.arange(3),len(rows)))
    sim = replay.archive_channel(project/"releases"/replay.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py") if side=="wisig" else None
    for n,offset in enumerate((1,4),start=1):
        rendered = []
        for j,(i,packet) in enumerate(zip(rows.tolist(),wave,strict=True)):
            source = f"source-u-advantage-{int(groups[i])}"
            scene = names[int(choices[j])+offset]
            if side=="wisig":
                data,_ = replay.replay_wisig(packet,source,"fit",f"extra-{n}-{int(ids[i])}",scene,sim)
            else:
                data,_ = replay.replay_lora(packet,source,40_000_000+100_000*n+int(ids[i]),scene)
            rendered.append(np.asarray(data,dtype=np.complex64))
        yield q.dual.io.arr_tensor(np.stack(rendered),"cpu")


class Advantage(nn.Module):
    def __init__(self):
        super().__init__()
        self.window = nn.Sequential(nn.LayerNorm(76),nn.Linear(76,48),nn.SiLU(),nn.Linear(48,32))
        self.attention = nn.Linear(32,1)
        self.output = nn.Sequential(nn.LayerNorm(77),nn.Linear(77,48),nn.SiLU(),nn.Linear(48,5))

    def forward(self,f,c,s,adoption):
        physical = f[:,REFERENCE:REFERENCE+1]
        d,g = f[:,q.DURA],f[:,q.GAIN]
        features = torch.cat((f,f-physical,f-(d+g)*.5,(d-g).abs()),-1).clamp(-16.,16.)
        x = self.window(features)
        keep = s[:,None,:,None]
        avg = (x*keep).sum(2)/s.sum(1).clamp_min(1)[:,None,None]
        weight = self.attention(x).masked_fill(~keep,-1.e4).softmax(2)
        evidence = (x*weight*keep).sum(2)
        group = torch.cat((c,adoption,s.float().mean(1,keepdim=True)),1)[:,None].expand(-1,f.shape[1],-1)
        return self.output(torch.cat((avg,evidence,group),-1))


def merits(z):
    win,harm = (z[...,:2]-z.new_tensor(WEIGHT).log()).sigmoid().unbind(-1)
    marginal = z[...,3:5].amin(-1)
    raw = win-harm+.12*z[...,2]
    bounded = win-2.*harm+.16*z[...,2]+.065*marginal
    return raw,bounded


def fit_model(data,side,limit):
    f,c,s,adoption,_,hit,m = (torch.cat(a) for a in zip(*data,strict=True))
    supports = s.any(1)
    clean = len(data[0][0])
    yes = torch.arange(len(s))>=clean
    scope = supports&yes&(adoption[:,1]>limit)
    ix = torch.where(supports&yes)[0]
    focus = torch.where(scope)[0]
    if not len(ix) or not len(focus):
        raise ValueError("No supported source fit or expected admitted packets")
    h = hit[:,2:2+len(q.NAMES)]
    margin = m[:,2:2+len(q.NAMES)]
    y = h.long()-h[:,REFERENCE:REFERENCE+1].long()
    soft = ((margin-margin[:,REFERENCE:REFERENCE+1])/.20).asinh()
    paired = ((margin[...,None]-torch.stack((margin[:,q.DURA],margin[:,q.GAIN]),-1))/.20).asinh()
    challenge = torch.where(supports&yes&(y!=0).any(1))[0]
    mix = torch.where(scope,1.,.30)*(1.+.60/(1.+margin[:,REFERENCE].abs()))
    torch.manual_seed(SEED)
    model = Advantage().cuda()
    optim = torch.optim.AdamW(model.parameters(),lr=.00036,weight_decay=.012)
    rng = torch.Generator().manual_seed(SEED)
    for step in range(1,STEPS+1):
        regular = torch.cat((ix[torch.randint(len(ix),(48,),generator=rng)],
                             focus[torch.randint(len(focus),(40,),generator=rng)]))
        chosen = torch.cat((regular,challenge[torch.randint(len(challenge),(24,),generator=rng)])) if len(challenge) else regular
        z = model(f[chosen].float().cuda(),c[chosen].cuda(),s[chosen].cuda(),adoption[chosen].cuda())
        actual = y[chosen].cuda()
        label = torch.stack((actual>0,actual<0),-1).float()
        weights = mix[regular].cuda()
        k = len(regular)
        bce = F.binary_cross_entropy_with_logits(z[:k,:,:2],label[:k],pos_weight=z.new_tensor(WEIGHT),reduction="none")
        ce = (bce.mean((1,2))*weights).sum()/weights.sum()
        margin_error = F.smooth_l1_loss(z[:k,:,2],soft[regular].cuda(),reduction="none").mean(1)
        mg = (margin_error*weights).sum()/weights.sum()
        effect = F.smooth_l1_loss(z[:,q.JOINT,3:5],paired[chosen][:,q.JOINT].cuda())
        score = merits(z)[0]
        order = actual[:,:,None]>actual[:,None,:]
        contrast = (F.softplus(.05+score[:,None,:]-score[:,:,None])*order).sum()/order.sum().clamp_min(1)
        loss = ce+.55*mg+.35*effect+.55*contrast
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step in (1,1000,2000,STEPS):
            print("PAWR_STAGE_ADVANTAGE_FIT",side,step,int(scope.sum()),len(challenge),float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def predicted(model,pane,batch):
    features,context,s,ad,*_ = pane
    return torch.cat([model(x.float().cuda(),c.cuda(),m.cuda(),a.cuda()).cpu()
                      for x,c,m,a in zip(*(v.split(batch) for v in (features,context,s,ad)),strict=True)])


def best(score,ids):
    ix = torch.as_tensor(ids,device=score.device,dtype=torch.long)
    z,i = score[:,ix].max(1)
    return ix[i],z


def switch(score,ids,threshold):
    action,level = best(score,ids)
    return torch.where(level>threshold,action,REFERENCE),level


def tune(model,panes,batch,limit):
    stats = []
    groups = (tuple(i for i in q.JOINT if i!=REFERENCE),tuple(i for i in range(len(q.NAMES)) if i!=REFERENCE))
    for pane in panes[1:]:
        z = predicted(model,pane,batch)
        h = pane[5][:,2:2+len(q.NAMES)]
        ready = pane[2].any(1)&(pane[3][:,1]>limit)
        bounded = merits(z)[1][ready]
        stats.append((bounded,h[ready]))
    score,hit=(torch.cat(a) for a in zip(*stats,strict=True))
    if not len(score):
        raise ValueError("Independent switch tuning has no eligible source packets")
    reference = hit[:,REFERENCE]
    rows = torch.arange(len(score))
    thresholds,details = [],[]
    for ids in groups:
        index,number = best(score,ids)
        option = hit[rows,index]
        values = number.quantile(torch.tensor([.25,.5,.75,.9,.95])).clamp_min(0.)
        values = torch.cat((values,number.new_tensor((0.,)),number.amax()[None].clamp_min(0.)+.01)).unique(sorted=True)
        # Always retain physical fusion when no learned threshold has lower paired risk.
        best_key,best_info = None,None
        for cut in values:
            change = number>cut
            gain = int((option&~reference&change).sum())
            harm = int((~option&reference&change).sum())
            count = int(change.sum())
            key = (gain-2*harm,-harm,-count)
            if best_key is None or key>best_key:
                best_key,best_info = key,dict(cut=float(cut),gains=gain,harms=harm,switches=count,total=len(score))
        thresholds.append(best_info["cut"])
        details.append(best_info)
    return torch.tensor(thresholds),details


def act(z,old,cut):
    raw,bounded = merits(z)
    joint = tuple(i for i in q.JOINT if i!=REFERENCE)
    open_set = tuple(i for i in range(len(q.NAMES)) if i!=REFERENCE)
    best_joint,_ = best(raw,joint)
    net,_ = switch(raw,joint,0.)
    safe,_ = switch(bounded,joint,0.)
    calibrated,_ = switch(bounded,joint,cut[0])
    unrestricted,_ = switch(bounded,open_set,cut[1])
    zero = torch.zeros_like(net)
    return torch.stack((zero+REFERENCE,zero+6,old,best_joint,net,safe,calibrated,unrestricted),1)


def paired_advantage(pane,choices,threshold):
    support,score,h = pane[2],pane[3],pane[5]
    hits = h[:,2:2+len(q.NAMES)]
    num = torch.arange(len(hits))[:,None]
    output = hits[num,choices]
    ref = hits[:,REFERENCE]
    compare = q.ratio.residual.fixed.robust.compare
    result = {}
    for j,mode in enumerate(q.ADOPT):
        matched = q.stage.ranked_write(support.any(1),score[:,j],.20)
        fixed = support.any(1)&(score[:,j]>threshold[q.RATES.index(.20),j])
        result[mode] = {}
        for cover,writes in (("matched",matched),("fixed",fixed)):
            result[mode][cover] = {mode:dict(net=compare(output[:,k],ref,writes),
                switched=int((writes&(choices[:,k]!=REFERENCE)).sum())) for k,mode in enumerate(READOUTS)}
    return result


def run(project,side,out,batch):
    start = time.perf_counter()
    paths,parent = q.prior.source_parent(project,side)
    reader = q.dual.identity.reader(project,side)
    q.study.smoke(paths,parent,reader,side)
    state = (paths,parent,q.ratio.adoption.load_rank(project,side),q.ratio.residual.fixed.robust.frozen_raw(project,side),
             q.ratio.load_paths(project,side),q.m.frozen_gates(project,side))
    old = torch.load(project/"runs"/PARENT/side/"stage-selector.pt",map_location="cpu",weights_only=True)
    if old["side"]!=side or tuple(old["names"])!=q.NAMES or old["dose"]!=q.DOSE:
        raise ValueError("Expected the registered same-side selector and calibration")
    threshold,raw_cut = old["threshold"],old["clean_cut"]
    limit = float(threshold[q.RATES.index(.20),q.ADOPT.index("clean_opportunity")])
    old_rank = q.Selector().cuda()
    old_rank.load_state_dict(old["model"],strict=True)
    old_rank.eval().requires_grad_(False)
    torch.manual_seed(SEED)
    y = torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
    with torch.no_grad():
        _,wave,f,c,s,a,_ = q.observe(y,*state,q.cg.cross.previous.cutoff(project,side))
        z = Advantage().cuda().eval()(f.float(),c,s,a)
        choice = act(z,torch.zeros(len(y),dtype=torch.long,device="cuda"),z.new_zeros(2))
    if choice.shape!=(len(y),len(READOUTS)) or wave.shape!=(len(y),len(q.NAMES),y.shape[-1]) or not bool(z.isfinite().all()):
        raise ValueError("Invalid stage advantage no-query real-checkpoint smoke")
    print("PAWR_STAGE_ADVANTAGE_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,tune_rows,held,hold = roles(project,side)
    args = project,side,state,reader
    panes = q.cache(*args,bank,fit,batch,"fit",view_source=expanded_fit)
    fit_views = len(panes)
    model = fit_model(panes,side,limit)
    del panes
    cut,calibrated = tune(model,q.cache(*args,bank,tune_rows,batch,"tune"),batch,limit)
    q.compact.save(out/"stage-advantage.pt",dict(side=side,model=model.state_dict(),cut=cut,reference=REFERENCE,
        actions=q.NAMES,readouts=READOUTS,threshold=threshold,clean_cut=raw_cut,dose=q.DOSE))
    results = []
    for panel in hold:
        records = []
        for data in q.cache(*args,held,panel,batch,"held"):
            control = q.actions(old_rank,old["anchor"],old["prior"],data,batch)[:,4]
            actions = act(predicted(model,data,batch),control,cut)
            result = q.assess(data,actions,threshold,raw_cut,READOUTS)
            result["comparative"] = paired_advantage(data,actions,threshold)
            records.append(result)
        results.append(records)
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(fit),fit_views=fit_views,tune=len(tune_rows),
        hold=[len(x) for x in hold],readouts=READOUTS,actions=q.NAMES,adoptions=q.ADOPT,fit_ref=q.NAMES[REFERENCE],
        tuning=calibrated,panels=results,fresh_hold=side=="wisig",elapsed_seconds=time.perf_counter()-start,
        claim="Own-source U pseudo-class diagnosis. LoRa held panels repeat exposed 1613 roles."))
    print("PAWR_STAGE_ADVANTAGE_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=12)
    a=parser.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
