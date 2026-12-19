"""Matched source-only waveform, teacher and physical intervention experiments."""
import sys
import time
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import branch_calibration_run as pair
import packet_diversity_run as fixed
import noise_rotation_run as replay
from detail_residual import ARMS,Recovery,choose,config,first,group,render_pair,rms
from band_space_data import alignment
from fingerprint_preserve import FrozenReadout,intervention,margin,SEQ,TIME,PA
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from fit import export,policy

RUN="20261219-phase1-iq-detail-residual-wisig-lora-m32-r132"
SHARDS=replay.SHARDS
EPOCHS=5
STEPS=SHARDS*57*EPOCHS
SEED=2026123221
FIELDS=("loss","wave","twin","noise","identity","balance","relative_edit","gradient")
evaluate=partial(replay.old.old.native.fixed.evaluate,selector=choose)


def metadata(side,key):
    spec=pair.metadata(side,"BCL24")
    return dict(side=side,stage=key,origin=first(key),shared_prediction=first(key),
                seed=SEED,draw_seed=spec["draw_seed"],packets=1200,epochs=EPOCHS,
                batch=50,steps=STEPS,updates=STEPS if key==first(key) else 0,
                U_label_reads=0,target_reads=0,f_updated=False,g_updated=True,
                labelled_identity_updates=False,reader_seed=spec["reader_seed"],
                source=spec["source"],sources=spec["sources"],bank=(b.RUNS/RUN/side).as_posix(),
                parents=["PDV4","NRW25"],**config(key))


def assemble(side,key):
    model=Recovery(key,b.N[side])
    model.parent=pair.assemble(side,"BCL24")
    return model


def strata(label,a,b0):
    return 2*(a.argmax(1)==label).long()+(b0.argmax(1)==label).long()


def signals(side,index):
    endpoint,slice_id=divmod(index,fixed.SHARDS)
    left=fixed.old.bank(side)[0][2]
    plan=fixed.schedule(left,0,False)
    keep=(plan//len(left)==endpoint)|(left[:,2]==36)
    cursor=slice_id*5550
    batches=fixed.old.batches if endpoint==0 else fixed.partner_batches
    active=[]
    for x,y,s,meta in batches(side,slice_id):
        sl=slice(cursor,cursor+len(y))
        cursor+=len(y)
        if not torch.equal(meta[:,1:].cpu(),left[sl,1:]):
            raise ValueError("Channel order changed")
        ix=keep[sl].nonzero().flatten().to(y.device)
        if len(ix):
            active.append((x[ix],y[ix],s[ix],meta[ix]))
    result=[torch.cat(v) for v in zip(*active,strict=True)]
    if cursor!=(slice_id+1)*5550 or len(result[0])!=2850:
        raise ValueError("Incomplete replay")
    return result


def twins(info):
    ids,rx,code,scene=info.unbind(1)
    blocks=[]
    for k in range(3):
        idx=torch.where(code//18==k)[0]
        blocks.append(idx[(ids[idx]*37+code[idx]).argsort()])
    left,right,clean=blocks
    if (list(map(len,blocks))!=[1350,1350,150] or len(ids)!=2850 or
            len(ids.unique())!=150 or ids[clean].unique().numel()!=150 or
            torch.unique(ids*37+code).numel()!=2850 or
            not torch.equal(info[right],info[left]+info.new_tensor([0,0,18,0])) or
            torch.unique(ids[left],return_counts=True)[1].tolist()!=[9]*150):
        raise ValueError("Mismatched noise or waveform pairs")
    return left,right,clean


def bins(z):
    return z.abs().square().reshape(len(z),16,-1).mean(2)


@torch.no_grad()
def record(side,model,reader,exact,x,y,s):
    a,c=render_pair(*model.parent.proposals(y))
    clean=reader(exact(x))
    primary=reader(exact(a))
    other=reader(exact(c))
    weights=intervention(reader,clean,primary)
    target=alignment(side,a,x/rms(x)*rms(a))
    ratio=(bins(y-s)/(bins(s)+1.e-6)).log1p().clamp_max(5.)
    return (y,a,c,target,ratio,clean[0],clean[1],clean[2][:,:,[SEQ,TIME,PA]],
            weights,primary[0],other[0])


@torch.no_grad()
def prepare(side,index):
    model=assemble(side,ARMS[0]).eval().cuda()
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    x,y,s,info=signals(side,index)
    left,right,_=twins(info)
    if not torch.equal(x[left],x[right]) or not torch.equal(s[left],s[right]):
        raise ValueError("Changed clean or channel signal across twins")
    records=[]
    for i in range(0,len(x),30):
        cut=slice(i,i+30)
        items=record(side,model,reader,exact,x[cut],y[cut],s[cut])
        records.append([v.cpu() for v in items])
        if not i or (i+30)%570==0:
            print("PAIRS",side,index,i+30,flush=True)
    reader.close()
    guard.end_reader(ref)
    data=[torch.cat(v) for v in zip(*records,strict=True)]
    if not all(t.isfinite().all() for t in data):
        raise FloatingPointError("Invalid guide bank")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(index=index,meta=metadata(side,ARMS[0]),info=info.cpu(),data=data),f)


def bank(side):
    parts=[]
    infos=[]
    cats=[]
    for i in range(SHARDS):
        p=b.RUNS/RUN/side/f"shard{i}.pt"
        q=torch.load(str(p),map_location="cpu",weights_only=True,mmap=True)
        if q["index"]!=i or q["meta"]!=metadata(side,ARMS[0]):
            raise ValueError("Wrong dataset or recovery parent")
        data=q["data"]
        parts.append((data,twins(q["info"])))
        infos.append(q["info"])
        cats.append(strata(data[5].argmax(1),*data[-2:]))
    ids,rx,code,scene=torch.cat(infos).unbind(1)
    if (ids.min()<b.ROLES[side][0] or ids.unique().numel()!=1200 or
            torch.bincount(rx).tolist()!=[4560]*5 or
            torch.bincount(scene+1).tolist()!=[1200,2400,2400,4800,2400,2400,7200]):
        raise ValueError("Invalid U coverage or reuse")
    counts=dict(U=dict(packets=1200,corrupt=21600*EPOCHS,clean=1200*EPOCHS,unique=21600,
                  noise_pairs=10800,scenes=torch.bincount(scene+1).tolist()[1:]),
                strata=torch.bincount(torch.cat(cats)[code<36],minlength=4).tolist())
    return parts,counts


def identity(out,teacher,joint,features,weight,primary,other):
    logits,h,layers=out[:3]
    confidence,label=teacher.softmax(1).max(1)
    state=strata(label,primary,other)
    a=margin(primary,label)
    c=margin(other,label)
    now=margin(logits,label)
    # Protect the primary when it agrees with clean, borrow a correct alternative,
    # and seek a bounded margin improvement if both parents missed the clean decision.
    floor=torch.where(state>=2,a,torch.where(state==1,c,a+1.))
    floor=torch.minimum(floor,margin(teacher,label).clamp_max(3.))
    deficit=(floor-now).relu()
    gain=logits.new_tensor([1.,3.,3.,1.])[state]
    branch=1.-F.cosine_similarity(layers[:,:,[SEQ,TIME,PA]],features,dim=-1)
    distance=(branch.mean(1)*weight).mean(1)+1.-F.cosine_similarity(h,joint,dim=1)
    trust=((confidence-.3)/.5).clamp(.05,1.)
    return (trust*gain*(deficit+.4*distance)).mean()


def objective(side,key,editor,reader,project,data,paired):
    cfg=config(key)
    y,a,c,target,ratio,*guide=data
    delta,h=editor(y,a,c)
    z=a+delta
    scale=rms(a)
    before=(a-target)/scale
    after=(z-target)/scale
    energy=lambda t:t.abs().square().mean(1)
    base=energy(before)
    rel=energy(delta/scale)
    wave=((energy(after)-base)/(base+.01)+2.*rel).mean()
    twin=noise=aid=balance=wave.new_zeros(())
    loss=wave
    if cfg["simulation"]:
        local=F.adaptive_avg_pool1d(editor.noise(h),16).squeeze(1)
        noise=F.smooth_l1_loss(local,ratio)
        if paired:
            def gap(t):
                left,right=t.chunk(2)
                return energy(left-right)
            ref=gap(before)
            twin=((gap(after)-ref)/(.02+ref)).mean()
        loss=loss+.25*twin+.01*noise
    if cfg["guide"]:
        aid=identity(reader(project(z)),*guide)
        # Normalize the two waveform gradients before combining their directions.
        g1=torch.autograd.grad(wave,z,retain_graph=True)[0]
        g2=torch.autograd.grad(aid,z,retain_graph=True)[0]
        balance=(g1.norm()/g2.norm().clamp_min(1.e-9)).detach().clamp_max(.5)
        loss=loss+.75*balance*aid
    metrics=torch.stack((loss,wave,twin,noise,aid,balance,rel.sqrt().mean())).detach()
    return loss,metrics

def stats(values):
    ratio,amount=torch.cat(values).unbind(1)
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                strength=float(amount[0]))


def smoke(side):
    key=ARMS[12]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    x,y,s,_=next(fixed.old.batches(side,0))
    data=record(side,model,reader,exact,x,y,s)
    with torch.no_grad():
        for module,arm,rule,target in ((fixed,"PDV0","PDV4",data[1]),(replay,"NRW24","NRW25",data[2])):
            net=pair.branch(side,module,arm).cuda()
            net.key=rule
            torch.testing.assert_close(net(y),target,atol=.001,rtol=.001)
            del net
    loss,metric=objective(side,key,model.editor,reader,project,data,False)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.editor.parameters(),1.,error_if_nonfinite=True)
    if norm<=0 or metric[5]<=0 or not metric.isfinite().all():
        raise ValueError("No teacher or editor gradient")
    torch.optim.AdamW(model.editor.parameters(),lr=.0003).step()
    reader.close()
    with torch.inference_mode():
        parts=model.proposals(y)
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],atol=.001,rtol=.001)
    results,_=evaluate(model,group(key),y,ref,exact,side)
    if len(results)!=4 or any(v.shape!=(len(y),3) for v in results):
        raise ValueError("Incomplete prediction")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,metric.tolist(),float(norm),flush=True)


def batches(triples,gen):
    left,right,clean=triples
    order=torch.randperm(len(left),generator=gen).reshape(-1,25)
    twins=torch.cat((left[order],right[order]),1)
    other=clean[torch.randperm(len(clean),generator=gen)].reshape(-1,50)
    rows=torch.cat((twins,other))
    for i in torch.randperm(len(rows),generator=gen).tolist():
        yield rows[i],i<len(twins)


def fit(side,key):
    start=time.monotonic()
    parts,counts=bank(side)
    torch.manual_seed(SEED)
    model=assemble(side,key)
    net=model.editor.train().cuda()
    reader=project=None
    if config(key)["guide"]:
        ref,_,project=b.get_reader(side)
        guard=FrozenStudy("FG04")
        guard.begin_reader(ref)
        reader=FrozenReadout(side,ref)
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED)
    history=[]
    step=0
    for _ in range(EPOCHS):
        totals=torch.zeros(len(FIELDS),device="cuda")
        for i in torch.randperm(SHARDS,generator=gen).tolist():
            values,triples=parts[i]
            for idx,paired in batches(triples,gen):
                items=[v[idx].cuda() for v in values]
                opt.zero_grad(set_to_none=True)
                loss,stats0=objective(side,key,net,reader,project,items,paired)
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if not stats0.isfinite().all():
                    raise FloatingPointError("Invalid loss")
                opt.step()
                sched.step()
                totals+=torch.cat((stats0,norm.reshape(1)))
                step+=1
                if step in (1,10) or step%228==0:
                    print("FIT",side,key,step,stats0.tolist(),round(time.monotonic()-start,2),flush=True)
        history.append((totals/(57*SHARDS)).tolist())
    if reader is not None:
        reader.close()
        guard.end_reader(ref)
    if step!=STEPS:
        raise ValueError("Incomplete training")
    peak=torch.cuda.max_memory_allocated()//2**20
    net.cpu().eval()
    seconds=time.monotonic()-start
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
               seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Group leader only")
    if stage=="train":
        return fit(side,key)
    if stage=="predict":
        return predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                  evaluator=evaluate,summarize=stats,
                  held_evaluator=partial(replay.old.old.native.fixed.old.held_group,selector=choose))
    raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
