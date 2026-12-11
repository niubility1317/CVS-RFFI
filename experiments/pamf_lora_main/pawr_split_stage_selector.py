"""Learn a compact comparison of established branch fusions and protect the IQ reference."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_stage_transport as stage


m, cg, eq, study, prior, compact, dual = stage.m, stage.cg, stage.eq, stage.study, stage.prior, stage.compact, stage.dual
ratio = stage.ratio
SEED, STEPS, DOSE = 2026121681, 2500, stage.DOSE
GROUPS = ("physical", "early", "dura_early", "gain_early", "late")
ARMS = ("dura", "gain", "joint", "reverse")
NAMES = tuple(f"{g}_{a}" for g in GROUPS for a in ARMS)
OLD = (1,2,11,12)
STAGE = tuple(6*g+a for g in (4,2,3,1) for a in (0,1,5,4))
JOINT = tuple(i for i in range(len(NAMES)) if i % 4 >= 2)
SINGLE = tuple(i for i in range(len(NAMES)) if i % 4 < 2)
DURA = tuple(4*(i//4) for i in range(len(NAMES)))
GAIN = tuple(i+1 for i in DURA)
READOUTS = ("physical", "early", "fit_joint", "direct", "paired", "adaptive")
ADOPT = ("opportunity","clean_opportunity")
RATES = stage.RATES
WEIGHTS = (4.,6.)


def source_roles(project,side):
    if side == "lora":
        return m.source_roles(project,side)
    s = m.previous.spatial
    op = ratio.residual.symmetric.opportunity
    earlier = ((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
               (cg.profile.SIZES,cg.profile.SEED),(cg.SIZES,cg.SEED))
    pool,(fit,cal) = ratio.adoption.source(project,side,sizes=op.SIZES,seed=op.SEED,
        exclude_adoption=True,exclude_partitions=earlier,selected_roles=(0,2))
    used = earlier+((op.SIZES,op.SEED),(ratio.residual.symmetric.SIZES,ratio.residual.symmetric.SEED),
        (ratio.residual.SIZES,ratio.residual.SEED),((450,450),ratio.SEED),((450,450),s.SEED),
        ((450,450),m.previous.SEED),((450,450),m.SEED),((450,450),stage.SEED))
    held,panels = ratio.adoption.source(project,side,sizes=(450,450),seed=SEED,
                                       exclude_adoption=True,exclude_partitions=used)
    if not set(pool["physical_u_rows"].tolist()).isdisjoint(held["physical_u_rows"].tolist()):
        raise ValueError("Stage selector fit/calibration overlaps held physical packets")
    return pool,fit,cal,held,panels


@torch.no_grad()
def observe(y,paths,parent,rank,direction,members,gates,cutoff):
    end,mid = paths(y)
    _,ref,old,_,_,feature,context,support,se = m.previous.observe(
        y,lambda _: (end,mid),parent,rank,direction,members,cutoff)
    p,g = gates
    zz = p(feature.float(),context,support)
    b,r = g(feature.float(),context,support,zz,m.previous.policy(zz))
    opportunity,_,_,clean = g.values(b,r)
    stage_waves,valid = stage.proposals(y,end,mid,ref,old,support)
    waves = torch.cat((old[:,OLD],stage_waves[:,STAGE]),1)
    stage_ok = valid[:,(4,2,3,1)].repeat_interleave(4,1)
    present = torch.cat((support[:,None].expand(-1,4,-1),stage_ok),1)
    width = y.shape[-1]//support.shape[-1]
    h,error,drift = cg.cross.crossfit(y,ref,width)
    other = (end-ref[:,None]).abs().square().mean(-1).argmax(1)
    f = cg.cross.describe(y,waves,ref,end[torch.arange(len(y),device=y.device),other],h,error,drift,width)
    delta = (waves-ref[:,None]).unflatten(-1,(-1,width))
    e = eq.unit_direction(delta)
    agreement = (e[:,DURA]*e[:,GAIN].conj()).real.mean(-1)
    proximity = (e*e[:,2:3].conj()).real.mean(-1)
    rank_floor = f[:,DURA,:,12].minimum(f[:,GAIN,:,12])
    joint = (torch.arange(len(NAMES),device=y.device)%4>=2)[None,:,None].expand_as(present).float()
    extra = torch.stack((present.float(),agreement,proximity,rank_floor,joint),-1)
    f = torch.cat((f,extra),-1).clamp(-32.,32.).masked_fill(~support[:,None,:,None],0.).half()
    adoption = torch.stack((opportunity,opportunity-.30*clean),1)
    return torch.stack((y,ref,end[:,0],end[:,1]),1),waves,f,context,support,adoption,b[:,2]


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.window = nn.Sequential(nn.LayerNorm(38),nn.Linear(38,48),nn.SiLU(),nn.Linear(48,32))
        self.out = nn.Sequential(nn.LayerNorm(106),nn.Linear(106,56),nn.SiLU(),nn.Linear(56,8))

    def forward(self,f,c,s,a):
        x = self.window(torch.cat((f,(f-f[:,a:a+1]).clamp(-12.,12.)),-1))
        keep = s[:,None,:,None]
        avg = (x*keep).sum(2)/s.sum(1).clamp_min(1)[:,None,None]
        peak = x.masked_fill(~keep,-100.).amax(2)
        common = avg[:,JOINT].mean(1,keepdim=True).expand_as(avg)
        return self.out(torch.cat((avg,peak,common,c[:,None].expand(-1,len(NAMES),-1)),-1))


def utility(logits,cost):
    gain, harm = (logits[...,:2]-logits.new_tensor(WEIGHTS).log()).sigmoid().unbind(-1)
    return gain-cost*harm+.10*logits[...,2]


def merged(z):
    u = utility(z[...,:3],1.65)
    effect = utility(z[...,3:6],1.45)
    contribution = z[...,6:8].amin(-1)
    control = u + .16*effect + .10*contribution
    return u,effect,contribution,control


def train(panes,side):
    f,c,s,_,_,hit,margin = (torch.cat(t) for t in zip(*panes,strict=True))
    menu = hit[:,2:2+len(NAMES)]
    ref = hit[:,1:2]
    v = margin[:,2:2+len(NAMES)]
    eligible = s.any(1)
    # Fit the useful joint anchor to practical source packets only.
    disturbed = (torch.arange(len(s))>=len(panes[0][0]))&eligible
    used = disturbed.nonzero().squeeze(1)
    if not len(used):
        raise ValueError("No eligible disturbed source packets for selector")
    hit_gain = (menu[used].long()-ref[used].long()).float().mean(0)
    continuous = ((v[used]-margin[used,1:2])/.15).asinh().mean(0)
    risk = ((~menu[used])&ref[used]).float().mean(0)
    prior = hit_gain-.12*risk+.009*continuous
    anchor = JOINT[int(prior[list(JOINT)].argmax())]
    base = menu[:,anchor:anchor+1]
    vs_ref = menu.long()-ref.long()
    vs_anchor = menu.long()-base.long()
    ref_gap = ((v-margin[:,1:2])/.15).asinh()
    base_gap = ((v-v[:,anchor:anchor+1])/.15).asinh()
    drop = ((v[...,None]-torch.stack((v[:,DURA],v[:,GAIN]),-1))/.15).asinh()
    rare = (disturbed&(vs_anchor!=0).any(1)).nonzero().squeeze(1)
    rows = eligible.nonzero().squeeze(1)
    rng = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model = Selector().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00042,weight_decay=.01)
    weight = torch.tensor(WEIGHTS,device="cuda")
    for step in range(1,STEPS+1):
        common = rows[torch.randint(len(rows),(80,),generator=rng)]
        challenge = rare[torch.randint(len(rare),(20,),generator=rng)] if len(rare) else common[:0]
        ix = torch.cat((common,challenge))
        z = model(f[ix].float().cuda(),c[ix].cuda(),s[ix].cuda(),anchor)
        y0,y1 = vs_ref[ix].cuda(),vs_anchor[ix].cuda()
        event0 = torch.stack((y0>0,y0<0),-1).float()
        event1 = torch.stack((y1>0,y1<0),-1).float()
        ce = F.binary_cross_entropy_with_logits(z[:80,:,:2],event0[:80],pos_weight=weight)
        ce += F.binary_cross_entropy_with_logits(z[:80,:,3:5],event1[:80],pos_weight=weight)
        mg = F.smooth_l1_loss(z[:80,:,2],ref_gap[ix[:80]].cuda())+F.smooth_l1_loss(z[:80,:,5],base_gap[ix[:80]].cuda())
        marginal = F.smooth_l1_loss(z[:,JOINT,6:8],drop[ix][:,JOINT].cuda())
        control = merged(z)[3]
        win = y1[:,:,None]>y1[:,None,:]
        pair = (F.softplus(.06+control[:,None,:]-control[:,:,None])*win).sum()/win.sum().clamp_min(1)
        loss = ce+.52*mg+.38*marginal+.46*pair
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,850,1700,STEPS):
            print("PAWR_STAGE_SELECTOR_FIT",side,step,NAMES[anchor],len(rare),float(loss.detach()),flush=True)
    return model.eval().requires_grad_(False),anchor,prior


@torch.no_grad()
def actions(model,anchor,prior,pane,batch):
    f,c,s,*_ = pane
    output = []
    for x,ct,mask in zip(f.split(batch),c.split(batch),s.split(batch),strict=True):
        z = model(x.cuda().float(),ct.cuda(),mask.cuda(),anchor)
        u,relative,both,control = merged(z)
        shrink = 3.*(prior-prior[anchor]).to(z.device)
        j = torch.tensor(JOINT,device=z.device)
        p = torch.tensor(SINGLE,device=z.device)
        joint = j[(control[:,JOINT]+shrink[j]).argmax(1)]
        single = p[u[:,SINGLE].argmax(1)]
        row = torch.arange(len(z),device=z.device)
        zero = torch.zeros_like(row)
        improved = (relative[row,joint]+.12*both[row,joint]+shrink[joint]>0.)
        choose = torch.where(improved,joint,zero+anchor)
        single_is_better = (relative[row,single]+shrink[single]>.025) & (u[row,single]>u[row,choose])
        adaptive = torch.where(single_is_better,single,choose)
        output.append(torch.stack((zero+2,zero+6,zero+anchor,u.argmax(1),choose,adaptive),1).cpu())
    return torch.cat(output)


@torch.no_grad()
def cache(project,side,state,reader,bank,rows,batch,role,view_source=prior.prev.source_views):
    cutoff = cg.cross.previous.cutoff(project,side)
    if role!="cal":
        label = torch.cat([reader(w.cuda()) for w in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if role=="held":
        pa,amp,dose,limit = compact.teacher(project,side)
    out = []
    for view,packets in enumerate(view_source(project,side,bank,rows)):
        parts = []
        for i in range(0,len(packets),batch):
            y = packets[i:i+batch].cuda()
            refs,menu,f,c,s,adopt,clean = observe(y,*state,cutoff)
            hit = torch.empty((len(y),0),dtype=torch.bool,device=y.device)
            margin = y.real.new_empty((len(y),0))
            if role!="cal":
                waves = torch.cat((refs[:,:2],menu),1)
                if role=="held":
                    native = refs[:,2 if side=="wisig" else 3]
                    fixed = compact.forward(pa,amp,dose,limit,y)
                    waves = torch.cat((waves,native[:,None],fixed[:,None]),1)
                val = study.classified(reader,waves,batch,dual.identity.CLASSES_PER_SIDE[side])
                ids = label[i:i+len(y)]
                hit = val.argmax(2)==ids[:,None]
                margin = cg.fusion.stage.target_margin(val,ids)
            parts.append(tuple(z.cpu() for z in (f,c,s,adopt,clean,hit,margin)))
        out.append(tuple(torch.cat(z) for z in zip(*parts,strict=True)))
        if not all(bool(z.isfinite().all()) for z in out[-1]):
            raise ValueError("Invalid source features or scores")
        print("PAWR_STAGE_SELECTOR_CACHE",side,role,view,len(rows),flush=True)
    return out


def assess(pane,chosen,threshold,clean_cut,readouts=READOUTS):
    _,_,s,adopt,clean,hit,_ = pane
    raw,ref = hit[:,:2].T
    waves = hit[:,2:2+len(NAMES)]
    native,pawr = hit[:,-2:].T
    allow = s.any(1)
    cmp = ratio.residual.fixed.robust.compare
    every = torch.ones_like(allow)
    row = torch.arange(len(allow))
    joint = torch.tensor(JOINT)
    dura,gain = torch.tensor(DURA),torch.tensor(GAIN)
    poss = ~ref&allow&waves.any(1)
    results = {}
    for k,rate in enumerate(RATES):
        options = results[str(rate)] = {}
        for j,gate_name in enumerate(ADOPT):
            modes = options[gate_name] = {}
            selected = (("matched",stage.ranked_write(allow,adopt[:,j],rate)),
                        ("fixed",allow&(adopt[:,j]>threshold[k,j])))
            for cover,write in selected:
                page = modes[cover] = {}
                for i,name in enumerate(readouts):
                    action = chosen[:,i]
                    selected_wave = waves[row,action]
                    both = write&torch.isin(action,joint)
                    final = torch.where(write,selected_wave,ref)
                    guards = page[name] = {}
                    for g,sw in (("original",torch.zeros_like(allow)),("strict",clean>=clean_cut[0]),
                                 ("relaxed",clean>=clean_cut[1])):
                        switch = ~write&sw
                        out = torch.where(switch,raw,final)
                        guards[g] = dict(writes=int(write.sum()),joint=int(both.sum()),raw=int(switch.sum()),
                            vs_ref=cmp(selected_wave,ref,write),raw_vs_ref=cmp(raw,ref,switch),
                            vs_native=cmp(out,native,every),vs_pawr=cmp(out,pawr,every),
                            vs_dura=cmp(selected_wave,waves[row,dura[action]],both),
                            vs_gain=cmp(selected_wave,waves[row,gain[action]],both),
                            rank_missed=int((poss&write&~selected_wave).sum()),
                            rejected_correct=int((poss&~write&selected_wave).sum()),
                            actions=torch.bincount(action[write],minlength=len(NAMES)).tolist())
    return dict(rows=len(s),support=int(allow.sum()),native=int(native.sum()),pawr=int(pawr.sum()),
                reference=int(ref.sum()),received=int(raw.sum()),oracle=int(poss.sum()),rates=results)


def run(project,side,out,batch):
    start = time.perf_counter()
    paths,parent = prior.source_parent(project,side)
    reader = dual.identity.reader(project,side)
    study.smoke(paths,parent,reader,side)
    state = (paths,parent,ratio.adoption.load_rank(project,side),ratio.residual.fixed.robust.frozen_raw(project,side),
             ratio.load_paths(project,side),m.frozen_gates(project,side))
    torch.manual_seed(SEED)
    y = torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
    with torch.no_grad():
        a,w,f,c,s,score,clean = observe(y,*state,cg.cross.previous.cutoff(project,side))
        test = Selector().cuda().eval()(f.float(),c,s,2)
    if w.shape!=(2,len(NAMES),y.shape[-1]) or test.shape!=(2,len(NAMES),8) or not bool(test.isfinite().all()):
        raise ValueError("Invalid stage selector real-checkpoint smoke")
    print("PAWR_STAGE_SELECTOR_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,cal,held,holds = source_roles(project,side)
    args = project,side,state,reader
    fit_data = cache(*args,bank,fit,batch,"fit")
    model,anchor,score = train(fit_data,side)
    del fit_data
    cal_data = cache(*args,bank,cal,batch,"cal")
    prior_cut = torch.load(project/"runs"/"20261211-phase1-pawr-marginal-fusion-lora-wisig-s2026121663-r01"/side/
                           "marginal-fusion.pt",map_location="cpu",weights_only=True)
    if prior_cut["side"]!=side or prior_cut["dose"]!=DOSE or tuple(prior_cut["gates"][1:])!=ADOPT:
        raise ValueError("Selector needs same-side frozen adoption thresholds")
    threshold = prior_cut["threshold"][:,1:]
    # Scale comes from frozen IQ clean logits. Use no class or identity to set raw protection.
    disturbed = torch.cat([z[4] for z in cal_data[1:]])
    clean = cal_data[0][4]
    cut = torch.maximum(disturbed.quantile(torch.tensor([.999,.99])),
                        clean.quantile(torch.tensor([.10,.025])))
    compact.save(out/"stage-selector.pt",dict(side=side,model=model.state_dict(),names=NAMES,anchor=anchor,
        prior=score,threshold=threshold,clean_cut=cut,dose=DOSE))
    results = [[assess(p,actions(model,anchor,score,p,batch),threshold,cut)
                for p in cache(*args,held,h,batch,"held")] for h in holds]
    dual.bench.write_json(out/"source-u.json",dict(side=side,names=NAMES,readouts=READOUTS,adoptions=ADOPT,
        fit=len(fit),cal=len(cal),hold=[len(x) for x in holds],fit_anchor=NAMES[anchor],prior=score.tolist(),
        clean_cut=cut.tolist(),fresh_hold=side=="wisig",panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Own-side source U pseudo-class diagnostic. LoRa uses exposed 1613 held packets."))
    print("PAWR_STAGE_SELECTOR_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=12)
    a=parser.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
