"""Select single-packet corrections on source receivers disjoint from the edit fits."""
import sys
import time
import numpy as np
import torch
import packet_choice as q
import receiver_filter_run as rcf
import fold_mask_run as fmc
import noise_bias_run as nbd
import band_repair_run as dev
from band_repair_run import b, policy, export, load, size, direct, dispatch, large
from refine_run import training_bank
from many import extra_bank
from risk_field_run import load_order

ROOT = b.RUNS/"20261224-phase1-iq-packetchoice-wisig-lora-m4-r01"
SOURCES = {"CGR7":b.RUNS/"20261224-phase1-iq-cyclefield-wisig-lora-m16-r01",
           "RPA7":b.RUNS/"20261224-phase1-iq-rampfield-wisig-lora-m16-r01",
           "RCF1":rcf.ROOT,"FMC1":fmc.ROOT,"NBD1":nbd.ROOT}
SEED = 2026122410
EPOCHS,BATCH,STEPS = 8,128,1680


def signature(side,k):
    if side not in b.SIDES or k not in q.KEYS:
        raise ValueError("Wrong reader or policy")
    return dict(side=side,key=k,recipe=[q.CONFIG[k]],parent_key=q.PARENT,
                parent=str(large.ROOT/side/q.PARENT/"final.pt"),seed=SEED,
                editors={name:str(path/side/name/"final.pt") for name,path in SOURCES.items()},
                actions=list(q.ACTIONS),packets=4800,source_observations=33600,
                folds=5,packets_per_fold=3840,steps_per_fold=STEPS,epochs=EPOCHS,
                U_label_reads=0,target_reads=0,f_updated=False)


def editor(side,name,base):
    d = SOURCES[name]/side/name
    meta = b.read(d/"frozen.json")
    if (meta["key"]!=name or meta["side"]!=side or meta["parent_key"]!=q.PARENT
            or meta["parent"]!=str(large.ROOT/side/q.PARENT/"final.pt")
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size
            or any(meta[k] for k in ("U_label_reads","target_reads","f_updated"))):
        raise ValueError("Bad editor provenance")
    if name in ("CGR7","RPA7"):
        if meta["recipe"]!=[True,1.] or meta["seed"]!=2026122401 or meta["steps"]!=4800:
            raise ValueError("Unexpected guided field")
        # The two training losses differ, the deployed fields are identical in form.
        net = q.cycle_field.Recovery("CGR7",large.q.Factor(q.PARENT,b.N[side]),b.N[side])
        model = load(d/"final.pt",net).eval().requires_grad_(False)
    else:
        model = {"RCF1":rcf,"FMC1":fmc,"NBD1":nbd}[name].restore(side,name)
    actual = model.backbone.state_dict()
    if actual.keys()!=base.keys() or any(not torch.equal(actual[k],v) for k,v in base.items()):
        raise ValueError("Different backbone in the correction bank")
    return model


def initialize(side):
    base = dev.backbone(side,q.PARENT).cpu().eval().requires_grad_(False)
    torch.manual_seed(SEED)
    net = q.Recovery(q.KEYS[1],base,b.N[side])
    state = base.state_dict()
    for name,component in (("CGR7",net.cgr),("RPA7",net.rpa),("RCF1",net.rcf),("NBD1",net.nbd.field)):
        component.load_state_dict(editor(side,name,state).field.state_dict(),strict=True)
    net.fmc.coeff.copy_(editor(side,"FMC1",state).coeff)
    return net.eval()


def restore(side,k):
    d = ROOT/side/k
    meta = b.read(d/"frozen.json")
    if (any(meta.get(t)!=v for t,v in signature(side,k).items())
            or meta["file_bytes"]!=(d/"final.pt").stat().st_size):
        raise ValueError("Wrong policy fit")
    core = large.q.Factor(q.PARENT,b.N[side])
    model = load(d/"final.pt",q.Recovery(k,core,b.N[side])).eval().requires_grad_(False)
    if any(meta[t]!=v for t,v in size(model).items()):
        raise ValueError("Wrong deployment state")
    return model


def allocate(rx,mates,nl,old):
    if len(old)!=4800 or len(np.unique(old))!=4800 or np.min(old)<nl:
        raise ValueError("Incorrect old U population")
    rng = np.random.default_rng(SEED)
    rows = np.arange(len(rx))
    free = (rows>=nl)&(rows<mates)
    free[old] = False
    free[mates[old]] = False
    # Only one member of each same-channel pair can enter the policy sample.
    chosen = np.stack([rng.choice(np.flatnonzero(free&(rx==r)),960,replace=False)
                       for r in np.unique(rx)])
    if (chosen.shape!=(5,960) or np.intersect1d(chosen,mates[chosen]).size or
            np.intersect1d(chosen,np.r_[old,mates[old]]).size or np.min(chosen)<nl):
        raise ValueError("Source population collision")
    return chosen


def source(side):
    src = b.source_parent(side)
    base = training_bank(side,src)
    more = extra_bank(side,len(base))
    mates = np.load(src/"mate.npy",allow_pickle=False)
    groups,levels = load_order(side,src,mates,b.ROLES[side][0])
    assigned = direct.physical(side)
    old = torch.cat([direct.bank.packet_ids(j,assigned) for j in range(16)])
    selected = allocate(groups,mates,b.ROLES[side][0],np.array(old.tolist()))
    for fold,row in enumerate(selected):
        for ids in np.split(np.sort(row),8):
            # Slot 0 has clean and two received IQ columns. Slots 1 and 2
            # each contribute two received observations with rotated elevation.
            original = base[ids]
            extra = more[ids,:2,:,0].reshape(len(ids),4,b.N[side])
            waves = np.concatenate((original[:,[0,1,3]],extra),1)
            if len(np.unique(groups[ids]))!=1 or waves.shape!=(120,7,b.N[side]):
                raise ValueError("Unexpected source block")
            yield fold,ids,b.tensor(waves)


@torch.no_grad()
def extract(net,waves,ref,exact,side):
    def forward(x):
        return b.forward(ref,exact(x),side)[0]
    n = len(waves)
    teacher = forward(waves[:,0]).repeat_interleave(7,0)
    features,logits = [],[]
    for y in waves.flatten(0,1).split(24 if side=="lora" else 128):
        choices = net.options(y)
        features.append(q.describe(choices))
        logits.append(forward(choices.flatten(0,1)).view(len(y),len(q.ACTIONS),-1))
    x = torch.cat(features)
    pred = torch.cat(logits)
    if (x.shape!=(7*n,len(q.ACTIONS),q.FEATURES) or
            not all(t.isfinite().all() for t in (x,pred,teacher))):
        raise FloatingPointError("Bad source policy bank")
    return x,*q.targets(pred,teacher)


def report(hits,choice):
    before = hits[:,0]
    after = hits.gather(1,choice[:,None]).flatten()
    return dict(n=len(before),base=int(before.sum()),any_correct=int(hits.any(1).sum()),
                chosen=int(after.sum()),gain=int((~before&after).sum()),harm=int((before&~after).sum()),
                counts=torch.bincount(choice,minlength=len(q.ACTIONS)).tolist())


def fit_one(model,data,fold,smoke):
    x,event,delta,conf,hits,rx = data
    fit_ids = torch.where(rx!=fold)[0]
    held_ids = torch.where(rx==fold)[0]
    if not smoke and (len(fit_ids)!=26880 or len(held_ids)!=6720):
        raise ValueError("Unbalanced physical receiver split")
    rng = torch.Generator().manual_seed(SEED+fold)
    model.train()
    opt = torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.01,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    steps,history = 0,[]
    for _ in range(EPOCHS):
        total = torch.zeros((),device=x.device)
        for i in torch.randperm(len(fit_ids),generator=rng).split(BATCH):
            ix = fit_ids[i]
            opt.zero_grad(set_to_none=True)
            loss = q.loss(model(x[ix]),event[ix],delta[ix],conf[ix])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            if smoke and (norm<=0 or not loss.isfinite()):
                raise FloatingPointError("Invalid policy gradients")
            opt.step()
            schedule.step()
            total += loss.detach()
            steps += 1
            if smoke:
                model.eval()
                return
        history.append(float(total/(STEPS//EPOCHS)))
    if steps!=STEPS or not np.isfinite(history).all():
        raise ValueError("Incomplete policy fit")
    model.eval()
    with torch.no_grad():
        gain = q.utility(torch.cat([model(t) for t in x[held_ids].split(256)]))[None]
        choice = q.select(gain,0.)
        return dict(fold=fold,history=history,held=report(hits[held_ids],choice))


@torch.no_grad()
def diagnose(side,net,ref,exact):
    ids = b.held_ids(side)
    if len(ids)!=300 or len(np.unique(ids))!=300:
        raise ValueError("Wrong held diagnostic population")
    clean = b.tensor(b.roles(side,"U_s")[0][ids])
    clean = clean/q.rms(clean)
    views = [clean]
    for v in b.VIEWS[1:]:
        path = b.source_parent(side)/"R0"/(v+".npy")
        views.append(b.tensor(np.load(path,mmap_mode="r",allow_pickle=False)[:,0]))
    waves = torch.stack(views,1)
    batches = [extract(net,z,ref,exact,side) for z in waves.split(60)]
    x,_,_,_,hits = [torch.cat(t) for t in zip(*batches,strict=True)]
    values = q.utility(torch.stack([p(x) for p in net.policies]))
    reports = {}
    for k in q.KEYS:
        choices = q.select(values,q.CONFIG[k])
        reports[k] = {v:report(hits[i::7],choices[i::7]) for i,v in enumerate(b.VIEWS)}
    return reports


def fit(side,smoke=False):
    start = time.monotonic()
    net = initialize(side).cuda()
    ref,exact,_,guard = direct.bank.first.frozen_reader(side)
    chunks,indices = [],[]
    for j,(fold,ids,waves) in enumerate(source(side)):
        if smoke:
            waves = waves[:4]
        values = extract(net,waves,ref,exact,side)
        chunks.append((*values,torch.full((len(values[0]),),fold,device="cuda",dtype=torch.long)))
        indices.extend(ids.tolist())
        print("SOURCE",side,j+1,len(values[0]),round(time.monotonic()-start,2),flush=True)
        if smoke:
            fit_one(net.policies[1],chunks[0],1,True)
            with torch.no_grad():
                sample = waves[:,1]
                out = net.options(sample)
                torch.testing.assert_close(out[:,0],net.backbone(sample))
                torch.testing.assert_close(net(sample)[:1],net(sample[:1]),atol=.001,rtol=.001)
            guard.end_reader(ref)
            b.save(ROOT/side/"source.json",dict(side=side,parent=q.PARENT,target_reads=0,U_label_reads=0,
                   reserved_MiB=torch.cuda.max_memory_reserved()//2**20))
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)
            return
    guard.end_reader(ref)
    data = tuple(torch.cat(items) for items in zip(*chunks,strict=True))
    if len(indices)!=4800 or len(set(indices))!=4800 or len(data[0])!=33600:
        raise ValueError("Incomplete disjoint bank")
    del chunks
    with (ROOT/side/"policy_source.pt").open("xb") as fp:
        torch.save(dict(ids=indices,side=side,actions=q.ACTIONS,data=tuple(a.cpu() for a in data)),fp)
    records = []
    for fold,model in enumerate(net.policies):
        result = fit_one(model,data,fold,False)
        records.append(result)
        print("FIT",side,fold,result["held"],flush=True)
    elapsed = time.monotonic()-start
    net.eval().requires_grad_(False)
    diagnostics = diagnose(side,net,ref,exact)
    guard.end_reader(ref)
    net.cpu()
    for k in q.KEYS:
        d = ROOT/side/k
        d.mkdir()
        export(d/"final.pt",net)
        b.save(d/"frozen.json",dict(**signature(side,k),**size(net),fit_seconds=elapsed,
                file_bytes=(d/"final.pt").stat().st_size,peak_MiB=torch.cuda.max_memory_reserved()//2**20,
                history=records,trainable=sum(p.numel() for p in net.policies.parameters())))
        b.save(d/"held.json",diagnostics[k])
        print("FROZEN",side,k,flush=True)


def predict(side):
    decisions = []
    class Recipe:
        group_keys = staticmethod(q.group_keys)
        @staticmethod
        def grouped(models,y):
            outputs,actions = q.grouped(models,y)
            decisions.append(torch.stack([actions[k] for k in q.KEYS],1).cpu())
            return outputs
    direct.predict(side,0,root=ROOT,recipe=Recipe,loader=restore)
    if len(decisions.pop(0))!=8:
        raise ValueError("Expected source replay before prediction")
    rows = torch.cat(decisions)
    if len(rows)!=7*(33600 if side=="wisig" else 6000):
        raise ValueError("Wrong development size")
    for i,k in enumerate(q.KEYS):
        b.save(ROOT/side/k/"usage.json",dict(actions=list(q.ACTIONS),
               counts=torch.bincount(rows[:,i],minlength=len(q.ACTIONS)).tolist()))


def tasks():
    jobs = []
    for side in ("lora","wisig"):
        def add(stage,k,deps,files):
            jobs.append((side+"-"+stage+"-"+k,stage,[stage,side,k],[side+"-"+s for s in deps],
                         [ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        add("fit","G0",["prepare-source"],[k+"/frozen.json" for k in q.KEYS])
        add("predict","G0",["fit-G0"],[k+"/complete.json" for k in q.KEYS])
        for k in q.KEYS:
            add("score",k,["predict-G0"],[k+"/paired.json"])
    return jobs


def required(stage,side):
    if stage=="predict":
        return 6400 if side=="lora" else 4400
    return 7100 if side=="lora" else 3900


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(q.KEYS),"packet_choice_run.py","packet_choice_run.py",set,dev.Capacity(required))
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong side")
        if mode=="score":
            dev.score_one(side,key,folder=ROOT,keys=q.KEYS)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode in ("prepare","fit"):
                fit(side,smoke=mode=="prepare")
            elif mode=="predict":
                predict(side)
            else:
                raise ValueError("Wrong task")
