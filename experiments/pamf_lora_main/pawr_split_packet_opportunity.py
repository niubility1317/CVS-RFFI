"""Train packet adoption from counterfactual opportunities separately from CG candidate rank."""

import argparse
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_split_donor_cg as cg


adoption, fixed, study, prior, compact, dual = cg.adoption, cg.fixed, cg.study, cg.prior, cg.compact, cg.dual
SEED = 2026121589
SIZES = (1800, 1440, 360, 450, 450)
RANK_STEPS, GATE_STEPS = 2600, 2600
PARENT = "20261211-phase1-pawr-donor-cg-lora-wisig-s2026121579-r01"
ACTIONS = tuple(cg.ACTIONS[k] for k in cg.LEARNABLE)
RANKS = ("legacy", "frozen_cg", "conditional", "guarded", "discount")
GATES = ("frozen", "opportunity", "risk_adjusted", "margin_bridge")
NUM_WITHOUT_GAIN = 3
DISCOUNT = ACTIONS.index("gain_discount")


def masks(hit):
    ref, candidate = hit[:, 0], hit[:, 1:1+len(ACTIONS)]
    opportunity = ~ref & candidate.any(1)
    return ref, candidate, opportunity


def odds_weight(target, keep):
    positive = (target & keep).sum(0).clamp_min(1)
    negative = (~target & keep).sum(0)
    return (negative / positive).sqrt().clamp(1., 24.)


def conditional_loss(logits, target, mask, odds):
    error = F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=odds, reduction="none")
    dims = tuple(range(error.ndim-1))
    return ((error * mask).sum(dims) / mask.sum(dims).clamp_min(1)).mean()


def extreme_pool(x, mask):
    total = mask.sum(-2).clamp_min(1)
    mean = (x * mask).sum(-2) / total
    peak = x.masked_fill(~mask, -100.).amax(-2).clamp_min(-32.)
    return torch.cat((mean, peak), -1)


class PacketGate(nn.Module):
    def __init__(self):
        super().__init__()
        width = cg.cross.FEATURES + cg.cross.PHYSICAL + cg.EXTRAS
        ctx = cg.group.FEATURES + 128
        self.window = nn.Sequential(nn.LayerNorm(2*width), nn.Linear(2*width, 48), nn.SiLU(),
                                    nn.Linear(48, 32), nn.SiLU())
        self.context = nn.Sequential(nn.LayerNorm(ctx), nn.Linear(ctx, 64), nn.SiLU())
        self.packet = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 80), nn.SiLU())
        self.common = nn.Linear(80, 3)
        self.each = nn.Sequential(nn.LayerNorm(144), nn.Linear(144, 72), nn.SiLU(), nn.Linear(72, 3))
        self.register_buffer("packet_log_odds", torch.zeros(2))
        self.register_buffer("option_log_odds", torch.zeros(2))

    def forward(self, x, context, support):
        centered = x - x.mean(1, keepdim=True)
        w = self.window(torch.cat((x, centered / cg.DOSE), -1).clamp(-32., 32.))
        c = extreme_pool(w, support[:, None, :, None])
        summary = torch.cat((c.mean(1), c.amax(1), self.context(context)), -1)
        h = self.packet(summary)
        return self.common(h), self.each(torch.cat((c, h[:, None].expand(-1,c.shape[1],-1)), -1))

    def values(self, packet, options, selected):
        ref_bad, opened = (packet[:, :2] - self.packet_log_odds).sigmoid().unbind(1)
        opportunity = ref_bad * opened
        completion, damage = (options[..., :2] - self.option_log_odds).sigmoid().unbind(-1)
        reward = opportunity[:, None] * completion - 2.25 * (1.-ref_bad[:, None])*damage
        row = torch.arange(len(packet), device=packet.device)[:, None]
        # This margin bridge estimates a clean-head boundary crossing using every fit pair.
        margin_bad = (-2. * packet[:, 2]).sigmoid()
        margin_good = (2. * options[..., 2]).sigmoid()
        bridge = (margin_bad[:, None] * margin_good
                  - 2.25 * (1.-margin_bad[:,None]) * (1.-margin_good))
        return opportunity, reward[row, selected], reward[row, selected] + .10*bridge[row, selected]


def packed(panels):
    x, c, support, _, _, hit, margin, _ = (torch.cat(v) for v in zip(*panels, strict=True))
    good = support.any(1)
    if not bool(good.any()):
        raise ValueError("No eligible same-dose source-U packets")
    return x[good][:,cg.LEARNABLE], c[good], support[good], hit[good], margin[good]


def train_gate(panels, side):
    x, c, support, hit, margin = packed(panels)
    ref, candidate, opportunity = masks(hit)
    ref_m = (margin[:,0] / 2.).asinh()
    option_m = (margin[:,1:1+len(ACTIONS)] / 2.).asinh()
    target = torch.stack((~ref, candidate.any(1)), 1)
    valid = torch.stack((torch.ones_like(ref), ~ref), 1)
    options = torch.stack((candidate, ~candidate), -1)
    option_mask = torch.stack((opportunity, ref), -1)[:,None].expand_as(options)
    packet_odds = odds_weight(target, valid).cuda()
    option_odds = odds_weight(options.flatten(0,1), option_mask.flatten(0,1)).cuda()
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = PacketGate().cuda()
    model.packet_log_odds.copy_(packet_odds.log())
    model.option_log_odds.copy_(option_odds.log())
    opt = torch.optim.AdamW(model.parameters(), lr=.00042, weight_decay=.008)
    for step in range(1, GATE_STEPS+1):
        ix = torch.randint(len(x), (96,), generator=rng)
        p, q = model(x[ix].float().cuda(), c[ix].cuda(), support[ix].cuda())
        opportunity_loss = conditional_loss(p[:,:2],target[ix].cuda(),valid[ix].cuda(),packet_odds)
        outcome_loss = conditional_loss(q[...,:2],options[ix].cuda(),option_mask[ix].cuda(),option_odds)
        bridge = F.smooth_l1_loss(p[:,2],ref_m[ix].cuda()) + F.smooth_l1_loss(q[...,2],option_m[ix].cuda())
        objective = opportunity_loss + outcome_loss + .50*bridge
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        if step in (1, 800, 1700, GATE_STEPS):
            print("PAWR_OPPORTUNITY_GATE_FIT", side, step, float(objective.detach()), flush=True)
    counts = dict(eligible=len(x), ref_wrong=int((~ref).sum()), opportunity=int(opportunity.sum()),
                  harm_candidates=(ref[:,None]&~candidate).sum(0).tolist())
    return model.eval().requires_grad_(False), counts


def train_rank(panels, side):
    x, c, support, hit, margin = packed(panels)
    ref, good, opportunity = masks(hit)
    risk_mask = (ref[:,None] & ~good).any(1) & good.any(1)
    useful = torch.where(opportunity & ~good.all(1))[0]
    risk = torch.where(risk_mask)[0]
    actual = good.long() - ref.long()[:,None]
    delta = ((margin[:,1:1+len(ACTIONS)] - margin[:,:1])/.20).asinh()
    # Uniform examples preserve the ordinary IQ-margin shape. The contrast sees
    # explicitly paired useful and harmful candidates from the same packet.
    torch.manual_seed(SEED+1)
    rng = torch.Generator().manual_seed(SEED+1)
    rank = cg.Rank().cuda()
    opt = torch.optim.AdamW(rank.parameters(), lr=.00042, weight_decay=.008)
    for step in range(1, RANK_STEPS+1):
        ordinary = torch.randint(len(x), (72,), generator=rng)
        matched = [p[torch.randint(len(p),(24,),generator=rng)] for p in (useful,risk) if len(p)]
        ix = torch.cat((ordinary, *matched))
        z = rank(x[ix].float().cuda(),c[ix].cuda(),support[ix].cuda())
        v = rank_value(z, False)
        target = good[ix].float().cuda()
        change = actual[ix].cuda()
        m = delta[ix].cuda()
        base = F.binary_cross_entropy_with_logits(z[:72,:,0],target[:72])
        margin_loss = F.smooth_l1_loss(z[:72,:,2],m[:72])
        better = change[:,:,None] > change[:,None,:]
        adverse = change[:,None,:] < 0
        pair_weight = better * (1. + 2.*adverse.float())
        comparison = F.softplus(.15 + v[:,None,:] - v[:,:,None])
        ranking = (comparison * pair_weight).sum() / pair_weight.sum().clamp_min(1.)
        harm = F.binary_cross_entropy_with_logits(z[:72,:,1],(change[:72]<0).float(),
                                                   pos_weight=z.new_tensor(5.))
        objective = base + .55 * margin_loss + .50 * harm + .85 * ranking
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        if step in (1, 800, 1700, RANK_STEPS):
            print("PAWR_OPPORTUNITY_RANK_FIT", side, step, float(objective.detach()), flush=True)
    return rank.eval().requires_grad_(False), dict(eligible=len(x), useful_pairs=len(useful), harm_pairs=len(risk))


def rank_value(z, guarded):
    danger = (z[...,1]-z.new_tensor(5.).log()).sigmoid()
    margin = z[...,2].clamp(-6.,6.)
    return z[...,0].sigmoid() - (3. if guarded else 1.) * danger + .15*margin


def load_frozen(project, side):
    state = torch.load(project/"runs"/PARENT/side/"donor-cg.pt", map_location="cpu", weights_only=True)
    if (state["side"] != side or tuple(state["actions"]) != cg.ACTIONS
            or tuple(state["modes"]) != cg.MODES or state["dose"] != cg.DOSE):
        raise ValueError("Expected the same-side frozen CG ranking")
    model = cg.Rank().cuda()
    model.load_state_dict(state["models"][0],strict=True)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def decisions(frozen, ranking, gate, pane, batch):
    x, c, support, former, *_ = pane
    out = []
    for x1,c1,s1,r1 in zip(x.split(batch),c.split(batch),support.split(batch),former.split(batch),strict=True):
        features,c1,s1 = x1[:,cg.LEARNABLE].float().cuda(),c1.cuda(),s1.cuda()
        old = cg.utility(frozen(features,c1,s1),cg.MODES[0])
        z = ranking(features,c1,s1)
        balance = rank_value(z,False)
        avoid = rank_value(z,True)
        zero = torch.zeros_like(old[:,0],dtype=torch.long)
        actions = torch.stack((zero,old.argmax(1),balance.argmax(1),avoid.argmax(1),zero+DISCOUNT),1)
        restricted = torch.stack((zero,old[:,:NUM_WITHOUT_GAIN].argmax(1),
            balance[:,:NUM_WITHOUT_GAIN].argmax(1),avoid[:,:NUM_WITHOUT_GAIN].argmax(1),zero),1)
        p,e = gate(features,c1,s1)
        opportunity, net, bridge = gate.values(p,e,actions)
        shared = opportunity[:,None].expand_as(net)
        scores = torch.stack((r1.cuda()[:,None].expand_as(net),shared,net,bridge),2)
        out.append((actions.cpu(),restricted.cpu(),scores.cpu()))
    values = tuple(torch.cat(col) for col in zip(*out,strict=True))
    if not bool(values[-1].isfinite().all()):
        raise ValueError("Invalid learned adoption or direction score")
    return values


@torch.no_grad()
def cache(project, side, paths, parent, direction, rank, reader, bank, rows, batch, role):
    old_cut = cg.cross.previous.cutoff(project,side)
    if role != "cal":
        target = torch.cat([reader(v.cuda()) for v in bank["clean"][rows.tolist()].split(batch)]).argmax(1)
    if role == "held":
        pawr, amp, dose, limit = compact.teacher(project,side)
    panels = []
    for scene, packets in enumerate(prior.prev.source_views(project,side,bank,rows)):
        pieces = []
        for j in range(0,len(packets),batch):
            y = packets[j:j+batch].cuda()
            end,ref,waves,_,previous,ctx,x,support,score,old_count,distance = cg.observe(
                y,paths,parent,direction,rank,old_cut)
            hit = torch.empty((len(y),0),device=y.device,dtype=torch.bool)
            margin = torch.empty((len(y),0),device=y.device)
            if role != "cal":
                inputs = torch.cat((ref[:,None],waves[:,cg.LEARNABLE]),1)
                if role == "held":
                    native = end[:,0 if side == "wisig" else 1]
                    controls = torch.stack((native,compact.forward(pawr,amp,dose,limit,y),previous),1)
                    inputs = torch.cat((inputs, controls),1)
                logits = study.classified(reader,inputs,batch,dual.identity.CLASSES_PER_SIDE[side])
                label = target[j:j+len(y)]
                hit = logits.argmax(2)==label[:,None]
                margin = cg.fusion.stage.target_margin(logits,label)
            pieces.append(tuple(v.cpu() for v in (x,ctx,support,score,old_count,hit,margin,distance)))
        pane = tuple(torch.cat(col) for col in zip(*pieces,strict=True))
        if not all(bool(t.isfinite().all()) for t in pane):
            raise ValueError("Nonfinite packet-opportunity cache")
        print("PAWR_OPPORTUNITY_CACHE",side,role,scene,len(rows),flush=True)
        panels.append(pane)
    return panels


def thresholds(panes, prediction):
    disturbed = torch.cat([p[-1][v[2].any(1)] for v,p in zip(panes[1:],prediction[1:],strict=True)])
    if not len(disturbed):
        raise ValueError("No IQ-only source calibration support")
    return torch.quantile(disturbed,torch.tensor([1.-r for r in cg.RATES]),dim=0)


def assess(pane, decisions, cuts):
    _, _, support, _, _, hit, _, distance = pane
    action, without_gain, scores = decisions
    ref, candidate, opportunity = masks(hit)
    native, pawr, previous = hit[:,-3:].T
    receive_possible = ~ref & candidate[:,:NUM_WITHOUT_GAIN].any(1)
    active = support.any(1)
    opportunity &= active
    row = torch.arange(len(ref))
    idx = torch.where(active)[0]
    every = torch.ones_like(active)
    compare = fixed.robust.compare
    rates = {}
    for j, rate in enumerate(cg.RATES):
        how = rates[str(rate)] = {}
        for a,rank in enumerate(RANKS):
            selected = candidate[row,action[:,a]]
            restricted = candidate[row,without_gain[:,a]]
            data = how[rank] = {}
            for g,gate in enumerate(GATES):
                value = scores[:,a,g]
                order = idx[value[idx].argsort(descending=True,stable=True)]
                matched = torch.zeros_like(active)
                matched[order[:round(rate*len(ref))]] = True
                out = data[gate] = {}
                for label,write in (("matched",matched),("calibrated",active & (value > cuts[j,a,g]))):
                    actual = torch.where(write, selected, ref)
                    out[label] = dict(writes=int(write.sum()),windows=int(support[write].sum()),
                        correct=int(actual.sum()),vs_reference=compare(selected,ref,write),
                        vs_native=compare(actual,native,every),vs_pawr=compare(actual,pawr,every),
                        vs_previous=compare(actual,previous,every),vs_without_gain=compare(selected,restricted,write),
                        selected=torch.bincount(action[write,a],minlength=len(ACTIONS)).tolist(),
                        distinct_from_native_update=int((write & (distance[row,torch.tensor(cg.LEARNABLE)[action[:,a]]]>1e-6)).sum()),
                        opportunities_entered=int((write & opportunity).sum()),
                        rejected_possible=int((~write & opportunity).sum()),
                        missed_ranking=int((write & opportunity & ~selected).sum()),
                        avoidable_harm=int((write & ref & ~selected & candidate.any(1)).sum()))
    return dict(rows=len(ref),active=int(active.sum()),native=int(native.sum()),pawr=int(pawr.sum()),
                previous=int(previous.sum()),reference=int(ref.sum()),opportunity=int(opportunity.sum()),
                opportunity_without_gain=int((active&receive_possible).sum()),rates=rates)


def run(project,side,out,batch):
    start = time.perf_counter()
    paths,parent=prior.source_parent(project,side)
    teacher=dual.identity.reader(project,side)
    study.smoke(paths,parent,teacher,side)
    direction, prior_rank = fixed.robust.frozen_raw(project,side),adoption.load_rank(project,side)
    frozen=load_frozen(project,side)
    fake=torch.randn(2,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    observation=cg.observe(fake,paths,parent,direction,prior_rank,cg.cross.previous.cutoff(project,side),verify=True)
    ctx,x,support,former=observation[5:9]
    a,b,scores=decisions(frozen,cg.Rank().cuda().eval(),PacketGate().cuda().eval(),(x,ctx,support,former),batch)
    if (scores.shape != (len(fake),len(RANKS),len(GATES))
            or bool((a>=len(ACTIONS)).any()) or bool((b>=NUM_WITHOUT_GAIN).any())):
        raise ValueError("Unexpected candidate or acceptance index in no-query smoke")
    print("PAWR_OPPORTUNITY_REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
    exclusions=((cg.cross.SIZES,cg.cross.SEED),(cg.fusion.SIZES,cg.fusion.SEED),
                (cg.profile.SIZES,cg.profile.SEED),(cg.SIZES,cg.SEED))
    bank,(rank_rows,gate_rows,cal,*hold)=adoption.source(project,side,sizes=SIZES,seed=SEED,exclude_adoption=True,
                                                         exclude_partitions=exclusions)
    args=(project,side,paths,parent,direction,prior_rank,teacher,bank)
    ranking,rank_stats=train_rank(cache(*args,rank_rows,batch,"rank_fit"),side)
    gate,gate_stats=train_gate(cache(*args,gate_rows,batch,"gate_fit"),side)
    score=lambda pane:decisions(frozen,ranking,gate,pane,batch)
    cal_panes=cache(*args,cal,batch,"cal")
    cuts=thresholds(cal_panes,[score(p) for p in cal_panes])
    compact.save(out/"opportunity.pt",dict(side=side,actions=ACTIONS,ranks=RANKS,gates=GATES,dose=cg.DOSE,cuts=cuts,
        rank=ranking.state_dict(),gate=gate.state_dict(),frozen_parent=PARENT))
    rows=[[assess(p,score(p),cuts) for p in cache(*args,h,batch,"held")] for h in hold]
    dual.bench.write_json(out/"source-u.json",dict(side=side,rank_fit=len(rank_rows),gate_fit=len(gate_rows),
        calibration=len(cal),hold=[len(h) for h in hold],rank_stats=rank_stats,gate_stats=gate_stats,
        panels=rows,actions=ACTIONS,ranks=RANKS,gates=GATES,elapsed_seconds=time.perf_counter()-start,
        claim="Disjoint own-side source U roles and frozen-clean pseudo identity. Rankings and admission are factorial."))
    print("PAWR_PACKET_OPPORTUNITY_U_COMPLETE",side,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("scan",))
    p.add_argument("side",choices=("wisig","lora"))
    p.add_argument("project",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",type=int,default=12)
    a=p.parse_args()
    run(a.project,a.side,a.root/a.side,a.batch)
