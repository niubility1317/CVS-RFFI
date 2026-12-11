"""Compare smooth fusion proposals and learn both matched single-branch effects."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import pawr_split_window_policy as previous


ratio, cg, eq, study = previous.ratio, previous.cg, previous.eq, previous.study
prior, compact, dual = previous.prior, previous.compact, previous.dual
SEED, STEPS = 2026121663, 2700
PARENT = "20261211-phase1-pawr-window-policy-lora-wisig-s2026121653-r01"
DOSE, RATES = previous.DOSE, previous.RATES
LAYOUTS = ("soft", "smooth", "dura_amplitude", "gain_amplitude")
NEW = tuple(f"{family}_{layout}" for family in ratio.FAMILIES for layout in LAYOUTS)
NAMES = previous.NAMES + NEW
N_OLD = len(previous.NAMES)
N = len(NAMES)
DURA = previous.DURA + (1,)*4 + (4,)*4
GAIN = previous.GAIN + (2,)*4 + (5,)*4
HALF = previous.REFERENCE + (3,)*4 + (6,)*4
JOINT = previous.JOINT + tuple(range(N_OLD,N))
SINGLE = (0, 1, 2, 4, 5)
RANKS = ("legacy", "physical_split", "guided_half", "old_rank", "direct",
         "joint_proposal", "marginal")
GATES = ("legacy", "opportunity", "clean_opportunity")
WEIGHT = (4., 6.)


def source_roles(project, side):
    if side == "lora":
        bank, (fit, _, cal), holds, panels = previous.source_roles(project, side)
        return bank, fit, cal, holds, panels
    sym = ratio.residual.symmetric
    op = sym.opportunity
    s = previous.spatial
    earlier = ((cg.cross.SIZES,cg.cross.SEED), (cg.fusion.SIZES,cg.fusion.SEED),
               (cg.profile.SIZES,cg.profile.SEED), (cg.SIZES,cg.SEED))
    roles = ratio.adoption
    bank, (fit, cal) = roles.source(project, side, sizes=op.SIZES, seed=op.SEED,
                                   exclude_adoption=True, exclude_partitions=earlier, selected_roles=(0,2))
    used = earlier + ((op.SIZES,op.SEED), (sym.SIZES,sym.SEED), (ratio.residual.SIZES,ratio.residual.SEED),
                      ((450,450),ratio.SEED), ((450,450),s.SEED), ((450,450),previous.SEED))
    held, panels = roles.source(project, side, sizes=(450,450), seed=SEED,
                                exclude_adoption=True, exclude_partitions=used)
    if not set(bank["physical_u_rows"].tolist()).isdisjoint(held["physical_u_rows"].tolist()):
        raise ValueError("Marginal fusion shares physical packets between fitting and holdout")
    return bank, fit, cal, held, panels


def projected(x, phase):
    rot = x * phase.conj()
    return rot.real * phase, (1j*rot.imag) * phase


def fade_weights(merit, support):
    count = support.sum(-1,keepdim=True).clamp_min(1)
    rank = merit.masked_fill(~support,-torch.inf).argsort(descending=True,stable=True).argsort(1)
    soft = (1. - 2.*(rank+.5)/count).clamp(-1.,1.).masked_fill(~support,0.)
    local = F.avg_pool1d((soft*support)[:,None],3,stride=1,padding=1).squeeze(1)
    norm = F.avg_pool1d(support.float()[:,None],3,stride=1,padding=1).squeeze(1).clamp_min(1/3)
    return .5+.4*soft, .5+.38*local/norm


def smooth_candidates(y, ref, old, features, support):
    width = y.shape[-1]//support.shape[-1]
    anchors = ref.unflatten(-1,(-1,width))
    unit_phase = anchors/anchors.abs().clamp_min(1e-7)
    norm = DOSE * eq.power(y.unflatten(-1,(-1,width))).sqrt()
    delta = (old-ref[:,None]).unflatten(-1,(-1,width))
    outputs, meta, measured = [], [], []
    for family, (dj,gj,hj) in enumerate(((1,2,3),(4,5,6))):
        d,g = delta[:,dj],delta[:,gj]
        soft,smooth = fade_weights((features[:,dj,:,12]-features[:,gj,:,12]).float(),support)
        da,dp = projected(d,unit_phase)
        ga,gp = projected(g,unit_phase)
        # Each component has the same intended energy. Test both allocations.
        lower = 1e-5*norm
        split_forward = (eq.power(da).sqrt()>lower)&(eq.power(gp).sqrt()>lower)
        split_reverse = (eq.power(ga).sqrt()>lower)&(eq.power(dp).sqrt()>lower)
        ratio_ok = torch.ones_like(split_forward)
        weights = torch.stack((soft,smooth,soft*0+.5,soft*0+.5),1)
        directions = torch.stack((soft[...,None]*d+(1.-soft[...,None])*g,
                                  smooth[...,None]*d+(1.-smooth[...,None])*g,
                                  eq.unit_direction(da)+eq.unit_direction(gp),
                                  eq.unit_direction(ga)+eq.unit_direction(dp)),1)
        shifts = eq.unit_direction(directions)*norm[:,None,:,None]
        good = (torch.stack((ratio_ok,ratio_ok,split_forward,split_reverse),1)
                & (eq.power(directions)>1e-14)
                & (shifts.abs()<=eq.AMP_CAP*anchors[:,None].abs()+1e-8).all(-1)
                & support[:,None])
        shifts = torch.where(good[...,None],shifts,delta[:,hj:hj+1])
        applied = torch.where(support[:,None,:,None],shifts,0.)
        outputs.append((anchors[:,None]+applied).flatten(-2))
        coherence = features[:,dj:dj+1,:,15].float().expand_as(weights)
        margin = (features[:,dj:dj+1,:,12]-features[:,gj:gj+1,:,12]).float().expand_as(weights)
        meta.append(torch.stack((weights,coherence,margin,weights*0+family,good.float()),-1))
        measured.append(good)
    candidates = torch.cat(outputs,1)
    actual = eq.power((candidates-ref[:,None]).unflatten(-1,(-1,width))).sqrt()
    err = (actual-norm[:,None]*support[:,None]).abs()/eq.power(y).sqrt().clamp_min(1e-7)[:,None,None]
    if not bool(candidates.isfinite().all()) or err.amax()>1e-6:
        raise ValueError("Smooth candidates changed physical write support or dose")
    return candidates, torch.cat(meta,1), torch.cat(measured,1)


class Marginal(previous.Position):
    def __init__(self):
        super().__init__()
        self.head[-1] = torch.nn.Linear(self.head[-1].in_features,9)

    def forward(self, f, context, support):
        return super().forward(f,context,support,HALF)


def scores(z, harm):
    repair, flip = (z[...,:2]-z.new_tensor(WEIGHT).log()).sigmoid().unbind(-1)
    return repair-harm*flip+.15*z[...,2]


def selection(model, f, context, support, old_rank):
    z = model(f.float(),context,support)
    row = torch.arange(len(z),device=z.device)
    base = scores(z[...,:3],1.6)
    effects = scores(z[...,3:].unflatten(-1,(2,3)),1.2)
    both = effects.amin(-1)
    joint_candidates = torch.as_tensor(JOINT,device=z.device)
    single_candidates = torch.as_tensor(SINGLE,device=z.device)
    joint = joint_candidates[(base[:,JOINT]+.35*both[:,JOINT]).argmax(1)]
    single = single_candidates[base[:,SINGLE].argmax(1)]
    promote = (both[row,joint]>0) & (base[row,joint]+.35*both[row,joint]>=base[row,single])
    zero = torch.zeros_like(joint)
    choice = torch.stack((zero,zero+11,zero+6,old_rank,base.argmax(1),joint,torch.where(promote,joint,single)),1)
    return choice


def train(panes, side):
    f,c,s,_,_,hit,m,_ = (torch.cat(items) for items in zip(*panes,strict=True))
    actions = hit[:,1:1+N]
    base = hit[:,:1].expand_as(actions)
    cmp = torch.stack((base, actions[:,DURA], actions[:,GAIN]),-1)
    outcomes = actions.long()[...,None]-cmp.long()
    margin = m[:,1:1+N]
    delta = ((margin[...,None]-torch.stack(
        (m[:,:1].expand_as(margin),margin[:,DURA],margin[:,GAIN]),-1))/.20).asinh()
    eligible = torch.where(s.any(1))[0]
    rare = torch.where(s.any(1)&(outcomes[:,JOINT,1:]!=0).flatten(1).any(1))[0]
    if not len(eligible):
        raise ValueError("No matched fusion windows in allowed fit packets")
    rng = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    model = Marginal().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00040,weight_decay=.006)
    for step in range(1,STEPS+1):
        regular = eligible[torch.randint(len(eligible),(64,),generator=rng)]
        extra = rare[torch.randint(len(rare),(32,),generator=rng)] if len(rare) else regular[:0]
        idx = torch.cat((regular,extra))
        z = model(f[idx].float().cuda(),c[idx].cuda(),s[idx].cuda()).unflatten(-1,(3,3))
        y = outcomes[idx].cuda()
        event = torch.stack((y>0,y<0),-1).float()
        target = delta[idx].cuda()
        loss_binary = F.binary_cross_entropy_with_logits(z[:64,...,:2],event[:64],
                                                        pos_weight=z.new_tensor(WEIGHT))
        loss_margin = F.smooth_l1_loss(z[:64,...,2],target[:64])
        realized = y[:,JOINT,1:].amin(-1)
        est = scores(z[:,JOINT,1:],1.2).amin(-1)
        pairs = realized[:,:,None]>realized[:,None,:]
        relative = (F.softplus(.08+est[:,None,:]-est[:,:,None])*pairs).sum()/pairs.sum().clamp_min(1)
        pair_fit = F.smooth_l1_loss(z[:,JOINT,1:,2],target[:,JOINT,1:])
        loss = loss_binary+.50*loss_margin+.42*relative+.30*pair_fit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1,900,1800,STEPS):
            print("PAWR_MARGINAL_FIT",side,step,float(loss.detach()),int(len(rare)),flush=True)
    return model.eval().requires_grad_(False)


def frozen_gates(project,side):
    d = torch.load(project/"runs"/PARENT/side/"window-policy.pt",map_location="cpu",weights_only=True)
    if d["side"]!=side or tuple(d["actions"])!=previous.NAMES or d["dose"]!=DOSE:
        raise ValueError("Expected same-side window policy as frozen adoption control")
    p,g = previous.Position().cuda(),previous.PassGate().cuda()
    p.load_state_dict(d["rank"],strict=True)
    g.load_state_dict(d["gate"],strict=True)
    return p.eval().requires_grad_(False),g.eval().requires_grad_(False)


@torch.no_grad()
def observe(y,paths,parent,rank,direction,members,gates,cutoff):
    end,ref,old,oracle,prior_wave,f,c,s,old_score = previous.observe(y,paths,parent,rank,direction,members,cutoff)
    p,g = gates
    z = p(f.float(),c,s)
    a = previous.policy(z)
    common,condition = g(f.float(),c,s,z,a)
    opportunity,_,_,clean = g.values(common,condition)
    candidates,meta,used = smooth_candidates(y,ref,old,f,s)
    width = y.shape[-1]//s.shape[-1]
    h,error,drift = cg.cross.crossfit(y,ref,width)
    other = (end-ref[:,None]).abs().square().mean(-1).argmax(1)
    f_new = cg.cross.describe(y,candidates,ref,end[torch.arange(len(y),device=y.device),other],h,error,drift,width)
    f_new = torch.cat((f_new,meta),-1).masked_fill(~s[:,None,:,None],0.).half()
    all_f = torch.cat((f,f_new),1)
    adoptions = torch.stack((old_score,opportunity,opportunity-.30*clean),1)
    return (end,ref,torch.cat((old,candidates),1),oracle,prior_wave,all_f,c,s,adoptions,a[:,-1],used)


@torch.no_grad()
def cache(project,side,state,reader,bank,rows,batch,role):
    cutoff = cg.cross.previous.cutoff(project,side)
    if role != "cal":
        labels = torch.cat([reader(x.cuda()) for x in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if role == "held":
        pa,amp,dose,limit = compact.teacher(project,side)
    out = []
    for view,packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        blocks = []
        for i in range(0,len(packets),batch):
            y = packets[i:i+batch].cuda()
            end,ref,candidates,oracle,prior_wave,f,c,s,a,old,used = observe(y,*state,cutoff)
            hit = torch.empty((len(y),0),dtype=torch.bool,device=y.device)
            margin = y.real.new_empty((len(y),0))
            if role != "cal":
                waves = torch.cat((ref[:,None],candidates),1)
                if role == "held":
                    native = end[:,0 if side=="wisig" else 1]
                    fixed = compact.forward(pa,amp,dose,limit,y)
                    waves = torch.cat((waves,torch.stack((native,fixed,prior_wave),1),oracle),1)
                logits = study.classified(reader,waves,batch,dual.identity.CLASSES_PER_SIDE[side])
                label = labels[i:i+len(y)]
                hit = logits.argmax(2)==label[:,None]
                margin = cg.fusion.stage.target_margin(logits,label)
            blocks.append(tuple(x.cpu() for x in (f,c,s,a,old,hit,margin,used)))
        panel = tuple(torch.cat(x) for x in zip(*blocks,strict=True))
        if not all(bool(x.isfinite().all()) for x in panel):
            raise ValueError("Nonfinite feature, score or source pseudo-label margin")
        print("PAWR_MARGINAL_CACHE",side,role,view,len(rows),flush=True)
        out.append(panel)
    return out


@torch.no_grad()
def choices(model,pane,batch):
    f,c,s,_,old,*_ = pane
    return torch.cat([selection(model,x.cuda(),ct.cuda(),m.cuda(),i.cuda()).cpu()
                      for x,ct,m,i in zip(*(z.split(batch) for z in (f,c,s,old)),strict=True)])


def evaluate(pane, selected, threshold):
    _,_,s,adoptions,_,hit,_,used = pane
    ref = hit[:,0]
    v = hit[:,1:N+1]
    native,pawr,old = hit[:,N+1:N+4].T
    available = s.any(1)
    indexes = torch.where(available)[0]
    seen = v[:,:N_OLD].any(1)|hit[:,N+4:].any(1)
    new = v[:,N_OLD:].any(1)
    wrong = available&~ref
    pair = ratio.residual.fixed.robust.compare
    all_rows = torch.ones_like(available)
    rows = torch.arange(len(v))
    joint_ids = torch.tensor(JOINT)
    d,g,h = torch.tensor(DURA),torch.tensor(GAIN),torch.tensor(HALF)
    result = {}
    for r,rate in enumerate(RATES):
        page = result[str(rate)] = {}
        for t,key in enumerate(GATES):
            score = adoptions[:,t]
            ordered = indexes[score[indexes].argsort(descending=True,stable=True)]
            matched = torch.zeros_like(available)
            matched[ordered[:round(rate*len(v))]] = True
            fixed = available&(score>threshold[r,t])
            outcomes = page[key] = {}
            for j,name in enumerate(RANKS):
                action = selected[:,j]
                preferred = v[rows,action]
                joint = torch.isin(action,joint_ids)
                local = (action>=N_OLD)&used[rows,(action-N_OLD).clamp_min(0)].any(1)
                arm = outcomes[name] = {}
                for cut,write in (("matched",matched),("fixed",fixed)):
                    final = torch.where(write,preferred,ref)
                    dual_write = write&joint
                    smooth = write&local
                    rescued = wrong&v.any(1)
                    count = int(write.sum())
                    arm[cut] = dict(writes=count,joint=int(dual_write.sum()),smooth=int(smooth.sum()),
                        vs_ref=pair(preferred,ref,write),vs_native=pair(final,native,all_rows),
                        vs_pawr=pair(final,pawr,all_rows),vs_previous=pair(final,old,all_rows),
                        vs_dura=pair(preferred,v[rows,d[action]],dual_write),
                        vs_gain=pair(preferred,v[rows,g[action]],dual_write),
                        vs_half=pair(preferred,v[rows,h[action]],dual_write),
                        successful_new=int((wrong&~seen&new&write&preferred).sum()),
                        selected_repairable=int((rescued&preferred).sum()),
                        missed_by_rank=int((rescued&write&~preferred).sum()),
                        good_below_cut=int((rescued&~write&preferred).sum()),
                        avoidable_harm=int((ref&write&~preferred&v.any(1)).sum()),
                        selected_counts=torch.bincount(action[write],minlength=N).tolist())
    return dict(rows=len(v),support=int(available.sum()),native=int(native.sum()),pawr=int(pawr.sum()),
                reference=int(ref.sum()),base_oracle=int((wrong&seen).sum()),
                new_oracle=int((wrong&(seen|new)).sum()),new_exclusive=int((wrong&~seen&new).sum()),
                valid_new_windows=used.sum((0,2)).tolist(),total_valid_windows=int(s.sum()),rates=result)


def run(project,side,out,batch):
    start = time.perf_counter()
    paths,parent = prior.source_parent(project,side)
    reader = dual.identity.reader(project,side)
    study.smoke(paths,parent,reader,side)
    state = (paths,parent,ratio.adoption.load_rank(project,side),
             ratio.residual.fixed.robust.frozen_raw(project,side),ratio.load_paths(project,side),frozen_gates(project,side))
    torch.manual_seed(SEED)
    y = torch.randn(2,256 if side=="wisig" else 8192,device="cuda",dtype=torch.complex64)
    with torch.no_grad():
        _,ref,v,_,_,f,c,s,a,old,used = observe(y,*state,cg.cross.previous.cutoff(project,side))
        action = selection(Marginal().cuda().eval(),f,c,s,old)
        if v.shape!=(2,N,y.shape[-1]) or used.shape!=(2,len(NEW),s.shape[-1]) or action.shape!=(2,len(RANKS)):
            raise ValueError("Invalid marginal fusion real-checkpoint smoke shape")
        if not bool(v.isfinite().all() and a.isfinite().all() and ref.isfinite().all()):
            raise ValueError("Invalid marginal fusion real-checkpoint smoke output")
    print("PAWR_MARGINAL_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    bank,fit,cal,held,panels = source_roles(project,side)
    args = project,side,state,reader
    model = train(cache(*args,bank,fit,batch,"fit"),side)
    cal_data = cache(*args,bank,cal,batch,"cal")
    practical = torch.cat([p[3][p[2].any(1)] for p in cal_data[1:]])
    clean = cal_data[0][3][cal_data[0][2].any(1),-1]
    if min(len(practical),len(clean))<1:
        raise ValueError("Empty eligible clean or disturbed source IQ calibration")
    threshold = practical.quantile(torch.tensor([1.-r for r in RATES]),dim=0)
    threshold[:,-1] = torch.maximum(threshold[:,-1],clean.quantile(.995))
    compact.save(out/"marginal-fusion.pt",dict(side=side,model=model.state_dict(),actions=NAMES,
                                              ranks=RANKS,gates=GATES,threshold=threshold,dose=DOSE))
    results = [[evaluate(p,choices(model,p,batch),threshold) for p in cache(*args,held,r,batch,"held")]
               for r in panels]
    dual.bench.write_json(out/"source-u.json",dict(side=side,fit=len(fit),cal=len(cal),hold=[len(r) for r in panels],
        new_actions=NEW,actions=NAMES,ranks=RANKS,gates=GATES,dose=DOSE,fresh_hold=side=="wisig",
        panels=results,elapsed_seconds=time.perf_counter()-start,
        claim="Own-source U pseudo-class diagnostic. LoRa replays known R1613 held packets."))
    print("PAWR_MARGINAL_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("root",type=Path)
    parser.add_argument("--batch",type=int,default=12)
    args=parser.parse_args()
    run(args.project,args.side,args.root/args.side,args.batch)
