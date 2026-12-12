"""Same-source frame operators learned from matched and replicated disturbances."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from . import pawr_split_joint_waveform as j

u, q, weak, rms, unit = j.u, j.q, j.weak, j.rms, j.unit
SEED = 2026122023
PARENT = "20261212-phase1-pawr-joint-waveform-lora-wisig-s2026122013-r01"
COMMIT = "8093e230370c26b6cb0e60f496364070acfc8f4e"
TAG = "PAWR_FRAME_TRANSFER"
PATHS = ("dura", "gain", "interference")
LEVELS = ("old", "ordinary", "replicated", "quarter")
POLICIES = ("original", "revised", "consensus", "three")
PRIMARY = "consensus"


def frames(z):
    return z.unflatten(-1, (8, -1))


def phase(x, z):
    c = (x.conj()*z).sum(-1, keepdim=True)
    return torch.where(c.abs() > 1e-8, c/c.abs().clamp_min(1e-8), torch.ones_like(c))


def eigenbasis(clean):
    x = frames(unit(clean)).flatten(0,1).to(torch.complex128)
    # Uncentered clean covariance admits arbitrary per-packet carrier phase.
    _, basis = torch.linalg.eigh(x.mH @ x / len(x))
    return basis.flip(1).to(clean.dtype).contiguous()


def transform(z, key, basis):
    if key == "gain":
        return torch.fft.fft(z, norm="ortho")
    return z @ basis


def inverse(z, key, basis):
    if key == "gain":
        return torch.fft.ifft(z, norm="ortho")
    return z @ basis.mH


def inputs(t, key, basis):
    if key == "interference":
        end = t[:,0]
    else:
        i = 1 if key == "dura" else 3
        end = t[:,i+1]
    size = rms(end).clamp_min(1e-6)[:,None,None]
    z = frames(end) / size
    peer, confidence = weak.base.independent_peers(z)
    # Peer differences have phase support estimated on the opposite half of each frame.
    fields = [z, confidence*(peer-z)]
    if key != "interference":
        signal, middle = (frames(s)/size for s in (t[:,0], t[:,i]))
        fields.extend((signal*phase(signal,z)-z, middle*phase(middle,z)-z))
    f = transform(torch.stack(fields, 2), key, basis).transpose(-1,-2)
    return end, z, size, f


def regression_samples(t, clean, key, basis):
    _, z, _, f = inputs(t,key,basis)
    x = frames(unit(clean))
    rot = phase(z,x)
    truth = transform(x-z*rot, key, basis)
    return torch.cat((f*rot[...,None], truth[...,None]), -1).flatten(0,1)


def moments(x):
    a = x.transpose(0,1)
    return (a.mH @ a).to(torch.complex128)


def fit_operator(gram):
    # Normal equations use full complex covariance at each mode, including peer/endpoint interactions.
    matrix = gram[:,:-1,:-1]
    power = matrix.diagonal(dim1=1,dim2=2).real
    penalty = .045 * power + .002 * power.mean(0,keepdim=True) + 1e-8
    solution = torch.linalg.solve(matrix + torch.diag_embed(penalty), gram[:,:-1,-1:])
    if not bool(solution.isfinite().all()):
        raise ValueError("Nonfinite complex response")
    return solution.squeeze(-1).to(torch.complex64)


def replicate(project, side, bank, rows):
    """Exact scene schedule and receiver, independent channel draws. No trace targets."""
    api = q.prior.prev
    names = q.dual.bench.SCENES
    scenes = np.random.default_rng(api.SEED).permutation(np.resize(np.arange(3),len(rows)))
    sim = (api.replay.archive_channel(project/"releases"/api.replay.WISIG_GENERATOR/"code"/"leo_practical"/"channel.py")
           if side=="wisig" else None)
    clean = bank["clean"][rows.tolist()]
    yield clean
    for offset in (1,4):
        outputs = []
        for pos,i in enumerate(rows.tolist()):
            session = "source-u-"+str(int(bank["source_group_rows"][i]))
            physical = int(bank["physical_u_rows"][i])
            scene = names[scenes[pos]+offset]
            x = np.asarray(clean[pos].tolist(),dtype=np.complex64)
            if side=="wisig":
                y = api.replay.replay_wisig(x,session,"fit",f"frame-training-{SEED}-{physical}",scene,sim)[0]
            else:
                y = api.replay.replay_lora(x,session,202300000+physical,scene)[0]
            outputs.append(np.asarray(y,dtype=np.complex64))
        yield q.dual.io.arr_tensor(np.stack(outputs),"cpu")


@torch.no_grad()
def fit(project,side,bank,rows,stack,batch):
    clean = bank["clean"][rows.tolist()]
    basis = eigenbasis(clean.cuda())
    sums = {key:[0.,0.] for key in PATHS}
    views = q.prior.prev.source_views(project,side,bank,rows)
    duplicates = replicate(project,side,bank,rows)
    for v,(first,second) in enumerate(zip(views,duplicates,strict=True)):
        if v==0:
            torch.testing.assert_close(first,clean)
            torch.testing.assert_close(second,clean)
        elif torch.equal(first,second):
            raise ValueError("Repetition needs independent channel draws")
        for start in range(0,len(rows),batch):
            x = clean[start:start+batch].cuda()
            a = weak.stages(*stack[:2],first[start:start+batch].cuda())[2]
            b = a if not v else weak.stages(*stack[:2],second[start:start+batch].cuda())[2]
            for key in PATHS:
                s = regression_samples(a,x,key,basis)
                if not v:
                    sums[key][0] = 2.*moments(s) + sums[key][0]
                else:
                    r = regression_samples(b,x,key,basis)
                    sums[key][0] += .5*(moments(s)+moments(r))
                    # Fit the difference of the two target residuals in common clean coordinates.
                    sums[key][1] += .5*moments(s-r)
        print(TAG+"_FIT",side,v,len(rows),flush=True)
    params = {key:torch.stack((fit_operator(a),fit_operator(a+1.5*b)), -1) for key,(a,b) in sums.items()}
    return basis, params


def update(t, key, basis, models):
    end, z, size, f = inputs(t,key,basis)
    values = torch.einsum("btfc,fcr->btrf", f, models[key])
    diff = (inverse(values,key,basis) * size[:,:,None]).transpose(1,2).flatten(-2)
    limit = .50 if key=="interference" else .16
    gain = (limit*rms(end)[:,None]/rms(diff).clamp_min(1e-7)).clamp_max(1.)
    diff = diff * gain[...,None]
    candidates = torch.stack((end,end+diff[:,0],end+diff[:,1],end+.25*diff[:,1]),1)
    if not bool(candidates.isfinite().all()):
        raise ValueError("Nonfinite restored frames")
    return candidates


def load_parent(project,side):
    root = project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Incorrect 2013 source")
    nets = {}
    for mode in j.VARIANTS:
        data = torch.load(root/side/(mode+".pt"),map_location="cpu",weights_only=True)
        if (data["side"],data["mode"],data["seed"],data["steps"])!=(side,mode,j.SEED,j.STEPS):
            raise ValueError("Mismatched waveform operators")
        model = nn.ModuleDict({k:u.LocalUpdate() for k in u.BRANCHES})
        model.load_state_dict(data["state"],strict=True)
        nets[mode] = model.cuda().eval().requires_grad_(False)
    return j.load_reference(project,side), u.load_frozen(project,side)[0], nets


def evidence(t, menu):
    scale = rms(t[:,0]).clamp_min(1e-6)[:,None,None,None]
    candidate = frames(menu[:,:,0]) / scale
    signal = frames(t[:,0])[:,None] / scale
    peer, confidence = weak.base.independent_peers(candidate.flatten(0,1))
    peer = peer.reshape_as(candidate)
    confidence = confidence.reshape_as(candidate).mean(-1,keepdim=True)
    ordinary, repeated = (frames(menu[:,:,i]) / scale - candidate for i in (1,2))
    fields = [candidate, signal-candidate, peer-candidate, repeated, ordinary-repeated]
    stats = [u.informative(a) for a in fields]
    for x,y in ((candidate,signal),(candidate,peer),(candidate,repeated),(repeated,ordinary),
                (repeated,signal-candidate),(repeated,peer-candidate)):
        c = u.correlation(x,y)
        stats.append(torch.stack((c.real,c.imag),-1))
    local = torch.cat((*stats,confidence),-1)
    return torch.cat((local.mean(2),local.std(2),local.amax(2)),2)


def menu_for(t, operators):
    return torch.stack([update(t,k,*operators) for k in PATHS],1)


@torch.no_grad()
def gate_data(project,side,stack,bank,rows,operators,reader,batch):
    orders,_ = u.balanced.folds(bank["source_group_rows"][rows])
    fitting = u.fitting_mask(orders[1])
    clean = bank["clean"][rows[fitting.tolist()].tolist()]
    target = torch.full((len(rows),),-1,dtype=torch.long)
    target[fitting] = torch.cat([reader(x.cuda()).argmax(1).cpu() for x in clean.split(batch)])
    # Use the other four balanced panels as delete-one blocks of the 960 fitting records.
    group = torch.full((len(rows),),-1,dtype=torch.long)
    for fold,ids in enumerate(orders[2:]):
        group[ids[960:].tolist()] = fold
    if not torch.equal(fitting,group>=0) or not bool((torch.bincount(group[fitting])==240).all()):
        raise ValueError("Gate folds overlap calibration or are unbalanced")
    pieces = []
    for view, signals in enumerate(q.prior.prev.source_views(project,side,bank,rows)):
        for start in range(0,len(rows),batch):
            y = signals[start:start+batch].cuda()
            t = weak.stages(*stack[:2],y)[2]
            menu = menu_for(t,operators)
            feature = evidence(t,menu)
            g = group[start:start+len(y)].cuda()
            valid = g>=0
            merits = torch.full(menu.shape[:3],torch.nan,device=y.device)
            if bool(valid.any()):
                logits = q.study.classified(reader,menu[valid].flatten(1,2),batch,q.dual.identity.CLASSES_PER_SIDE[side])
                hit, gap = weak.labels(logits,target[start:start+len(y)].cuda()[valid])
                merits[valid] = (hit.float()+.10*torch.tanh(gap/2.)).reshape(-1,len(PATHS),len(LEVELS))
            pieces.append((feature.cpu(),merits.cpu(),g.cpu(),torch.full_like(g.cpu(),view)))
        print(TAG+"_GATE_CACHE",side,view,len(rows),flush=True)
    return j.pack(pieces)


def regression_stack(features, labels, group, strength, center):
    values = []
    for k in range(4):
        train = (group >= 0) & (group != k)
        values.append(u.solve(features[train],labels[train],strength,center=center))
    return values


def estimate(models, x):
    return torch.stack([u.regression(params,x) for params in models],-1)


def fit_gate(cache):
    f, v, group, view = cache
    train = group >= 0
    if not torch.equal(v.isfinite().flatten(1).all(1),train) or int(train.sum())!=2880:
        raise ValueError("Invalid teacher exposure")
    hit = v > .5
    stats = {}
    for key,i in zip(PATHS,range(3),strict=True):
        keep = hit[train & (view>0),i]
        stats[key] = dict(count=keep.sum(0).tolist(), gained=(keep&~keep[:,:1]).sum(0).tolist(),
                          lost=(~keep&keep[:,:1]).sum(0).tolist())
    print(TAG+"_STANDALONE_TRAIN",stats,flush=True)
    # Each operator has a separate decision about its own innovations. The two endpoint
    # comparisons use the same signed feature map and no branch code or domain prior.
    policies = {}
    for i,k in enumerate(PATHS):
        effects = v[:,i,1:]-v[:,i,:1]
        policies[k] = regression_stack(f[:,i],effects,group,2.,True)
    policies["pair"] = regression_stack(f[:,0]-f[:,1],v[:,0,0]-v[:,1,0],group,3.,False)
    diffs = f[:,2:]-f[:,:2]
    improvements = v[:,2:,2]-v[:,:2,0]
    policies["third"] = regression_stack(diffs.flatten(0,1),improvements.flatten(),group.repeat_interleave(2),3.,False)
    symmetric = f[:,:2].mean(1)
    policies["disturbance"] = regression_stack(symmetric,(view!=0).float(),group,.65,True)
    proxy = estimate(policies["disturbance"],symmetric).mean(-1)
    held = (group<0)&(view==0)
    if int(held.sum())!=240 or not bool(proxy.isfinite().all()):
        raise ValueError("Expected 240 held clean IQ packets")
    cut = torch.quantile(proxy[held],.98)
    stats["calibration"] = dict(clean=int(held.sum()),cut=float(cut),
                                 disturbed_pass=int((proxy[(group<0)&(view!=0)]>cut).sum()))
    return policies,cut,stats


def move_gate(models,device):
    return {k:[tuple(z.to(device) for z in params) for params in v] for k,v in models.items()}


def choices(menu, features, models, cut, original):
    score = estimate(models["disturbance"],features[:,:2].mean(1)).mean(-1)
    eligible = score>cut
    actions = []
    for i,key in enumerate(PATHS):
        pred = estimate(models[key],features[:,i])
        gain = pred.mean(-1) - .7*pred.std(-1)
        prob = torch.cat((torch.zeros_like(gain[:,:1]),gain),1)
        actions.append(torch.where(eligible,prob.argmax(1),0))
    ids = torch.stack(actions,1)
    selected = menu.gather(2,ids[...,None,None].expand(-1,-1,1,menu.shape[-1])).squeeze(2)
    advantage = estimate(models["pair"],features[:,0]-features[:,1])
    signed = original + .35*advantage.mean(-1)
    chosen = u.choose(menu[:,:2,0],signed)
    use = estimate(models["third"],features[:,2:]-features[:,:2])
    third = eligible & (use.amin((1,2)) > .005) & (ids[:,2]==2)
    if not bool(score.isfinite().all() and signed.isfinite().all() and use.isfinite().all()):
        raise ValueError("Nonfinite decision")
    return selected, ids, chosen, third


def local_controls(t,h,amount,take,pair,idx,previous,versions):
    """Locked 2013 geometry. Only recompute the reference when the learned choice changes."""
    ref = u.at(pair,idx)
    d,g = (u.direction(previous[k],i,t,h,ref) for i,k in enumerate(u.BRANCHES))
    _, support, _ = u.actions(ref,d,g,amount)
    valid = support.all(1) & (amount>1e-8)
    (a,fd),(b,fg) = (u.make_atoms(i,t,h,ref) for i in range(2))
    atoms = torch.cat((a,b),2)
    gram = j.inner(atoms)
    for name,nets in versions.items():
        c,ok = j.compose(j.coefficient(nets["dura"],fd),j.coefficient(nets["gain"],fg),gram)
        valid &= ok
        if name==j.PRIMARY:
            learned = c
    active = take & valid.any(1)
    dose = amount * valid * active[:,None]
    lifted = j.lifted(atoms,learned[:,:,:5]).transpose(1,2)
    delta = (lifted * dose[:,None,:,None]).flatten(-2)
    if (rms(u.window(delta[:,(0,3,4)]))-dose[:,None]).abs().amax()>6e-6:
        raise ValueError("Matched directional controls have unequal RMS")
    return delta,active,dose


@torch.no_grad()
def predict(y,stack,gate,parent,operators,models,cut):
    route,previous,versions = parent
    raw,pair,_,_,_,take,t,h,amount,_,fixed = u.native_views(y,stack,gate)
    menu = menu_for(t,operators)
    feature = evidence(t,menu)
    old_score = u.regression(route,fixed)
    old_idx = u.choose(pair,old_score)
    selected,action,idx,third = choices(menu,feature,models,cut,old_score)
    delta,active,dose = local_controls(t,h,amount,take,pair,idx,previous,versions)
    old_delta = delta[:,0].clone()
    change = idx!=old_idx
    if bool(change.any()):
        old_delta[change] = local_controls(t[change],h[change],amount[change],take[change],
                                            pair[change],old_idx[change],previous,versions)[0][:,0]
    ref = u.at(selected,idx)
    frozen = u.at(pair,old_idx) + old_delta
    revise = u.at(selected,old_idx) + old_delta
    original_choice = u.at(pair,idx) + delta[:,0]
    blended = ref[:,None] + delta
    both = blended[:,0]
    three = torch.where(third[:,None],selected[:,2],both)
    solo = torch.stack([j.standalone(versions[j.PRIMARY],i,t,h,pair) for i in range(2)],1)
    whole = selected[:,:2] + (solo*dose[:,None,:,None]).flatten(-2)
    pending = torch.cat((frozen[:,None],revise[:,None],original_choice[:,None],
                         blended,whole,three[:,None]),1)
    if not bool(pending.isfinite().all()):
        raise ValueError("Nonfinite candidate menu")
    return raw,menu,selected,action,old_idx,idx,third,active,pending


def stats(panes, side):
    base, hit, pending, action, old_idx, idx, third, active, shifts = (
        torch.stack(items) for items in zip(*panes, strict=True))
    d, g, pawr = base.unbind(2)
    if not torch.equal(d,hit[:,:,0,0]):
        raise ValueError("DURA endpoint changed")
    native = d if side=="wisig" else g
    selected = hit.gather(3,action[...,None]).squeeze(3)
    frozen, revised, unmodified, both, dp, gp, dm, gm, ds, gs, three = pending.unbind(2)
    cmp = u.repeat.paired_counts
    def summary(z):
        return dict(count=int(z.sum()), native=cmp(z,native), pawr=cmp(z,pawr), frozen=cmp(z,frozen))
    arms = {}
    for i,k in enumerate(PATHS):
        base_i = hit[:,:,i,0]
        branches = {}
        for name,z in zip((*LEVELS,"adaptive"),(*hit[:,:,i].unbind(2),selected[:,:,i]),strict=True):
            branches[name] = dict(**summary(z), change=cmp(z,base_i))
        arms[k] = dict(variants=branches, usage=torch.bincount(action[:,:,i].flatten(),minlength=4).tolist(),
                       mean_relative_change=shifts[:,:,i].mean((0,1)).tolist())
    raw_pair = d | g
    timed_pair = hit[:,:,:2,0].any(2)
    original_union = hit[:,:,:2,:].flatten(2).any(2)
    all_candidates = hit.flatten(2).any(2)
    upper = {}
    for name,z in zip((*LEVELS,"adaptive","two_menu","three_menu"),
                     (*hit[:,:,:2,:].any(2).unbind(2),selected[:,:,:2].any(2),original_union,all_candidates),strict=True):
        upper[name] = dict(count=int(z.sum()), vs_raw=cmp(z,raw_pair), vs_timed=cmp(z,timed_pair))
    ref = torch.where(idx==0,hit[:,:,0,0],hit[:,:,1,0])
    revised_ref = torch.where(idx==0,selected[:,:,0],selected[:,:,1])
    return dict(rows=native.numel(), native=int(native.sum()), pawr=int(pawr.sum()), frozen=int(frozen.sum()),
        writes=int(active.sum()), standalone=arms, upper=upper, raw_union=int(raw_pair.sum()),
        new_third=int((all_candidates&~original_union).sum()), third_selected=int(third.sum()),
        old_usage=torch.bincount(old_idx.flatten(),minlength=2).tolist(),
        usage=torch.bincount(idx.flatten(),minlength=2).tolist(), switched=int((idx!=old_idx).sum()),
        plain=summary(ref), endpoint=summary(revised_ref), no_upgrade=summary(unmodified),
        policies={k:summary(z) for k,z in zip(POLICIES,(frozen,revised,both,three),strict=True)},
        upgrade=cmp(both,unmodified), local=cmp(both,revised_ref), third=cmp(three,both),
        natural=[cmp(both,gp),cmp(both,dp)],matched=[cmp(both,gm),cmp(both,dm)],
        whole=[cmp(both,gs),cmp(both,ds)],
        exclusive=int((both&~revised_ref&~dm&~gm).sum()), missed=int((~both&(revised_ref|dm|gm)).sum()))


@torch.no_grad()
def evaluate(project,side,bank,rows,stack,gate,parent,operators,models,cut,reader,control,batch,index):
    clean = bank["clean"][rows.tolist()]
    labels = torch.cat([reader(x.cuda()).argmax(1) for x in clean.split(batch)])
    classes = q.dual.identity.CLASSES_PER_SIDE[side]
    panes = []
    for v,signals in enumerate(u.repeat.fresh_views(project,side,bank,rows,index)):
        blocks = []
        for a in range(0,len(rows),batch):
            y = signals[a:a+batch].cuda()
            raw,menu,selected,action,old_idx,idx,third,active,pending = predict(
                y,stack,gate,parent,operators,models,cut)
            fixed = q.compact.forward(*control,y)
            observed = torch.cat((raw,fixed[:,None],menu.flatten(1,2)[:,1:]),1)
            results = q.study.classified(reader,observed,batch,classes).argmax(2)
            base = results[:,:3]
            all_classes = torch.cat((results[:,:1],results[:,3:]),1).reshape(-1,3,4)
            chosen = all_classes.gather(2,action[...,None]).squeeze(2)
            start = u.at(chosen,idx)
            after = start[:,None].expand(-1,pending.shape[1]).clone()
            # For zero local dose all controls equal the already classified endpoints.
            after[:,0] = u.at(all_classes[:,:,0],old_idx)
            after[:,1] = u.at(chosen,old_idx)
            after[:,2] = u.at(all_classes[:,:,0],idx)
            after[:,8:10] = chosen[:,:2]
            after[:,10] = torch.where(third,chosen[:,2],start)
            # A changed reference can change local support. Evaluate old and new schedules there.
            need = active | (old_idx!=idx)
            if bool(need.any()):
                after[need] = q.study.classified(reader,pending[need],batch,classes).argmax(2)
            target = labels[a:a+len(y),None]
            shift = rms(menu-menu[:,:,:1])/rms(menu[:,:,:1]).clamp_min(1e-7)
            blocks.append(tuple(t.cpu() for t in (base==target,all_classes==target[:,:,None],
                after==target,action,old_idx,idx,third,active,shift)))
        panes.append(j.pack(blocks))
        print(TAG+"_HELD",side,index,v,len(rows),flush=True)
    return {k:stats(p,side) for k,p in (("clean",panes[:1]), ("suburban",panes[1:2]),
                                      ("urban",panes[2:]), ("disturbed",panes[1:]))}


@torch.no_grad()
def smoke(side,stack,gate):
    u.smoke(side,stack,gate)
    n = 256 if side=="wisig" else 8192
    x = torch.randn(3,n,device="cuda",dtype=torch.complex64)
    t = weak.stages(*stack[:2],x)[2]
    basis = torch.eye(n//8,device=x.device,dtype=x.dtype)
    for key in PATHS:
        torch.testing.assert_close(inverse(transform(x.reshape(3,8,-1),key,basis),key,basis),frames(x))
        z = regression_samples(t,x,key,basis)
        beta = fit_operator(moments(z))
        a = update(t,key,basis,{key:torch.stack((beta,beta),-1)})
        torch.testing.assert_close(a[:,1],a[:,2])
    print(TAG+"_NO_QUERY_PASS",side,flush=True)


def run(project,side,out):
    started = time.perf_counter()
    stack,gates = u.study.load(project,side)
    gate = gates[2]
    batch = 48 if side=="wisig" else 24
    torch.manual_seed(SEED)
    smoke(side,stack,gate)
    bank,train,joined,fit_rows,_ = weak.roles(project,side)
    panels = u.held_groups(project,side)
    operators = fit(project,side,bank,train,stack,batch)
    q.compact.save(out/"operators.pt",dict(side=side,seed=SEED,n=len(train),operators=operators))
    print(TAG+"_FROZEN",side,flush=True)
    reader = q.dual.identity.reader(project,side)
    cache = gate_data(project,side,stack,joined,fit_rows,operators,reader,batch)
    models,cut,training = fit_gate(cache)
    q.compact.save(out/"decisions.pt",dict(side=side,seed=SEED,fit=960,calibration=240,models=models,cut=cut))
    del cache
    print(TAG+"_CALIBRATED",side,training["calibration"],flush=True)
    parent = load_parent(project,side)
    control = q.compact.teacher(project,side)
    trained = move_gate(models,"cuda")
    reports = []
    for cohort,groups in zip(("1963","1993"),panels,strict=True):
        for index,(h,rows,seed) in enumerate(groups):
            result = evaluate(project,side,h,rows,stack,gate,parent,operators,trained,cut.cuda(),reader,control,batch,index)
            reports.append(dict(origin=seed,cohort=cohort,results=result))
            q.dual.bench.write_json(out/f"{cohort}-group-{index}.json",reports[-1])
    storage = dict(basis=operators[0].numel(), **{k:v.numel() for k,v in operators[1].items()})
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,seed=SEED,train=len(train),gate_fit=960,calibration=240,
        parent=PARENT,primary=PRIMARY,hold=[450]*len(reports),panels=reports,training=training,complex_entries=storage,
        elapsed_seconds=time.perf_counter()-started, claim="Historical same-side U mechanism only, clean pseudo-class agreement."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args = parser.parse_args()
    out = args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing frame transfer outputs")
    run(args.project,args.side,out)
