"""R147: source-only matched reference targets, unique-candidate replay and repair."""
import sys
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
import bindings as b
import multi_reference as m
import contrast_geometry_run as last
from native_pair_run import relative_change
import complex_wave_run as previous
import edit_risk_run as risk
from multi_reference import ARMS,Recovery,choose,first,group,N,config,PARENT,rms
from margin_components_run import old,stored,replay
from fingerprint_preserve import FrozenReadout,SEQ,TF,PA,RESPONSE,margin
from complex_wave_run import load_source,items,batches,normalized_target,energy
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from common_repair_run import held_group
from native_detail_run import evaluate as original_evaluate
from fit import export,load,policy

RUN="20261219-phase1-iq-multi-reference-wisig-lora-m128-r147"
SHARDS=8
EPOCHS=4
SEED=2026124001
BATCH=74
STEPS=2400
FIELDS=("loss","reference","context","direction","events","clean","replay","wave","identity","noise",
        "fifth_event","all_failed","all_failed_fixed","protected_lost","unique_base","unique_raw",
        "unique_native","unique_detail","replayed","grad_assessor","grad_proposal")
evaluate=partial(risk.evaluate,selector=m.select,actions=N,absolute=True)
stats=partial(risk.stats,actions=N)


def source_meta(side):
    parent=last.metadata(side,PARENT)
    return dict(side=side,seed=SEED,redraw=parent["redraw"],draw_seed=parent["draw_seed"],
                reader_seed=parent["reader_seed"],parent="PDV4",generator="NPR40",assessor=PARENT,
                sources=parent["sources"]+[(b.RUNS/last.RUN/side/PARENT/"final.pt").as_posix()],
                packets=1200,bank=parent["bank"],observations=(b.RUNS/RUN/side).as_posix(),
                U_label_reads=0,target_reads=0,labelled_identity_updates=0,f_updated=False)


def metadata(side,key):
    return dict(**source_meta(side),stage=key,origin=first(key),shared_prediction=first(key),
                epochs=EPOCHS,steps=STEPS,updates=STEPS if key==first(key) else 0,
                policy_updates=STEPS,batch=BATCH,generator_updated=False,extra_generator=True,
                paired=True,choices=N+1,rule=m.RULES[ARMS.index(key)%8],**config(key))


def assemble(side,key):
    path=b.RUNS/last.RUN/side/PARENT
    actual=b.read(path/"frozen.json")
    if any(actual.get(k)!=v for k,v in last.metadata(side,PARENT).items()):
        raise ValueError("Mismatched reference teacher or training source")
    parent=load(path/"final.pt",last.Recovery(PARENT,b.N[side]))
    torch.manual_seed(SEED)
    return Recovery(key,b.N[side],parent)


def read(reader,x,side):
    z,_,f,*_=reader(x if side=="lora" else x[:,0].contiguous())
    return z,F.normalize(f[:,:,[SEQ,TF,PA,RESPONSE]],dim=-1)


@torch.no_grad()
def frozen_data(net,reader,side,y,a):
    waves,x,hat,ref=net.original(y,a)
    records=[read(reader,t,side) for t in x.flatten(0,1).split(64 if side=="lora" else 256)]
    z,actual=[torch.cat(t).unflatten(0,(len(y),4)) for t in zip(*records,strict=True)]
    return x,hat,ref,actual,z,waves[:,2]


@torch.no_grad()
def prepare(side,index):
    model=assemble(side,ARMS[0]).eval().cuda()
    ref,_,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    q=load_source(side,index)
    validate_ids(q["ids"])
    batch=32 if side=="lora" else 192
    def extract(y,a):
        records=[]
        for v,w in zip(y.split(batch),a.split(batch),strict=True):
            vals=frozen_data(model,reader,side,v.cuda(),w.cuda())
            records.append(tuple(t.cpu() for t in vals))
        out=tuple(torch.cat(t) for t in zip(*records,strict=True))
        if not all(t.isfinite().all() for t in out):
            raise FloatingPointError("Invalid teacher information")
        return out
    x,_,_,anchor,_,_=q["clean"]
    clean=extract(x,anchor)
    draws=[]
    for epoch in range(4):
        y,a=q['epochs'][epoch][:2]
        for i in range(2):
            draws.append(extract(y[i],a[i]))
        print("REFERENCE",side,index,epoch+1,flush=True)
    reader.close()
    guard.end_reader(ref)
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(meta=source_meta(side),index=index,ids=q["ids"],draws=draws,clean=clean),f)


def validate_ids(ids):
    if ids.shape!=(2700,4):
        raise ValueError("Invalid channel layout")
    a=ids.view(150,18,4)
    if (not torch.equal(a[:,:,:2],a[:,:1,:2].expand(-1,18,-1)) or
            a[:,0,0].unique().numel()!=150 or not torch.equal(a[:,:,2],torch.arange(18).expand(150,-1)) or
            not torch.equal(F.one_hot(a[:,:,3].long(),6).sum(1),torch.tensor([2,2,4,2,2,6]).expand(150,-1))):
        raise ValueError("Wrong physical packet, receiver, channel or scene layout")


def cache(side,index,q):
    loc=b.RUNS/RUN/side/f"shard{index}.pt"
    data=torch.load(str(loc),map_location="cpu",mmap=True,weights_only=True)
    if (data["meta"]!=source_meta(side) or data["index"]!=index or
            not torch.equal(data["ids"],q["ids"]) or len(data["draws"])!=8):
        raise ValueError("Wrong side, cohort, or teacher")
    return data


def partners(ids,slot,draw,mode):
    # Keep all conditions on exactly the same physical clean packet. Draw IDs
    # are [epoch0/a, epoch0/b, epoch1/a, ...]; offsets never include self.
    if draw not in range(8) or mode not in m.TEACHERS or mode=="clean":
        raise ValueError("No reference in this condition")
    other=(draw^1,) if mode=="same_one" else (draw^1,draw^2,draw^4,draw^7)
    if mode in ("same_one","same_four"):
        return [(i,slot) for i in other]
    scenes=ids[:,3].long()
    candidates=18*(slot//18)[:,None]+(slot[:,None]+torch.arange(1,18))%18
    chosen=[]
    for j,i in enumerate(other):
        delta=0 if mode=="within" else 1+(draw+(j if mode=="many_scene" else 0))%5
        goal=(scenes[slot]+delta)%6
        mask=(scenes[candidates]==goal[:,None])
        if not mask.any(1).all():
            raise ValueError("Missing matched scene")
        pos=mask.long().argmax(1)
        chosen.append((i,candidates.gather(1,pos[:,None]).flatten()))
    return chosen


def gather(q,bank,epoch,slot,single,mode):
    data=items(q,epoch,slot,single)
    fixed=bank['draws']
    clean=bank["clean"]
    # Slots are shared across the two ordered noise halves, last two are clean controls.
    values=[torch.cat((fixed[2*epoch][i][slot],fixed[2*epoch+1][i][slot],t[single])).cuda()
            for i,t in enumerate(clean)]
    ids=torch.cat((slot//18,slot//18,single))
    # Endpoint 1 is the literal original IQ on the clean control rows.
    reference=clean[3][ids,1].cuda()
    targets=[]
    if mode!="clean":
        for draw in (2*epoch,2*epoch+1):
            selected=partners(q["ids"],slot,draw,mode)
            context=torch.stack([fixed[i][2][pos] for i,pos in selected]).mean(0)
            targets.append(F.normalize(context,dim=-1))
        extra=torch.cat(targets).cuda()
    else:
        extra=None
    return data,values,reference,extra


def labels(logits,teacher):
    hits=logits.argmax(2)==teacher.argmax(1)[:,None]
    ids=(hits.long()*hits.new_tensor([1,2,4,8],dtype=torch.long)).sum(1)
    return hits,ids


class UniqueReplay:
    """Replay only single-support changes on frozen candidates from the current source run."""
    def __init__(self):
        self.history=[None]*4
        self.count=[0]*4

    def draw(self,frames,features,states):
        for i in range(4):
            keep=states[:72]==(1<<i)
            data=(frames[:72][keep].detach(),features[:72][keep].detach())
            self.count[i]+=len(data[0])
            if len(data[0]):
                last=self.history[i]
                self.history[i]=data if last is None else tuple(torch.cat((x,y))[-256:] for x,y in zip(last,data,strict=True))
        if min(self.count)<4:
            return None
        rows=[]
        for f,d in self.history:
            use=torch.randint(len(f),(4,),device=f.device)
            rows.append((f[use],d[use]))
        return (*[torch.cat(t) for t in zip(*rows,strict=True)],frames.new_tensor(self.count).log())


def reference_loss(out,features,real,reference,extra,mask,enabled):
    pred=out["ref"]
    clean=(1.-(pred*reference[:,None]).sum(-1)).mean()
    context=clean.new_zeros(()) if extra is None else (1.-(pred[:72]*extra[:,None]).sum(-1)).mean()
    direct=clean.new_zeros(())
    if enabled:
        # Use independent axes from both PAMF and the deployed displacement estimate.
        # Supervise projection error for every candidate, preserving the segment axis.
        w=1.+3.*(mask[:,1:]!=mask[:,:1]).float()
        for source in (real,features):
            diff=source[:,1:]-source[:,:1]
            axis=diff/(diff.norm(dim=-1,keepdim=True)+.03)
            err=pred-reference[:,None]
            dot=torch.einsum("bksld,bjsld->bkjsl",err,axis)
            terms=F.smooth_l1_loss(dot,torch.zeros_like(dot),beta=.02,reduction="none")
            direct=direct+.5*(terms.mean((1,3,4))*w).mean()
    return clean,context,direct


def identity_loss(model,reader,side,proposal,data,mask,old_logits,level):
    y,a,_,quiet,x,teacher,_,_,_,_,reliable=data
    strong=~mask.any(1)
    label=teacher.argmax(1)
    # Fixed reader and differentiable front end; gradients only flow back to the IQ update.
    fr=model.parent.frames(proposal)
    parts=[read(reader,t,side)[0] for t in fr.split(48 if side=="lora" else 128)]
    now=torch.cat(parts)
    before=margin(old_logits[:,0],label)
    after=margin(now,label)
    trust=teacher.softmax(1).amax(1)*(.2+.8*reliable)
    preserve=F.relu(before.clamp(0.,2.)-after-.03)*mask[:,0]
    rescue=(F.softplus(-after)-F.softplus(-before))*(1.+2.*strong)
    identity=(trust*(.3*preserve+.25*rescue)).mean()
    target=normalized_target(side,x,a)
    delta=(proposal-a)/rms(a)
    change=relative_change(proposal,a,target)
    wave=(change+4.*energy(delta)).mean()
    propagated=(replay.blocks(a-quiet)/(replay.blocks(quiet)+1.e-6)).log1p().clamp_max(5.)
    noise=F.smooth_l1_loss(level,propagated)
    return wave,identity,noise,now.detach().argmax(1)==label



def step(model,opt,reader,side,batch,memory):
    data,vals,reference,extra=batch
    x,features,_,real,z,detail=vals
    y,a,_,_,_,teacher,*_=data
    if len(y)!=BATCH:
        raise ValueError("Incomplete twin batch")
    opt.zero_grad(set_to_none=True)
    mask,state=labels(z,teacher)
    wave,out=model.editor(x,features,y,a,detail)
    ref_loss,ctx,projection=reference_loss(out,features,real,reference,extra,mask,config(model.key)["projection"])
    events=F.cross_entropy(out["events"],state)
    pristine=F.binary_cross_entropy_with_logits(out["clean"],(torch.arange(BATCH,device=y.device)>=72).float(),
                                                pos_weight=y.real.new_tensor(12.))
    replay_loss=events.new_zeros(())
    rec=memory.draw(x,features,state) if memory is not None else None
    if rec is not None:
        frames,d,log_count=rec
        unique=model.editor.assessor(frames,d)["events"][:,[1,2,4,8]]
        replay_loss=F.cross_entropy(unique-log_count,torch.arange(4,device=y.device).repeat_interleave(4))
    physics,identity,noise,correct=identity_loss(model,reader,side,wave,data,mask,z,out["level"])
    flip=2*mask[:,0].long()+correct.long()
    outcome=F.cross_entropy(out["extra"],flip,reduction="none")
    event5=((1.+4.*((flip==1)|(flip==2)))*outcome).mean()
    loss=ref_loss+.35*ctx+2.*projection+.6*events+.1*pristine+.25*replay_loss+physics+identity+.1*noise+.35*event5
    loss.backward()
    norms=[torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
           for module in (model.editor.assessor,model.editor.proposal)]
    with torch.no_grad():
        failed=~mask.any(1)
        vals=torch.stack([loss,ref_loss,ctx,projection,events,pristine,replay_loss,physics,identity,noise,
                          event5,failed.float().sum(),(failed&correct).float().sum(),
                          (mask[:,0]&~correct).float().sum(),*[(state[:72]==i).float().sum() for i in (1,2,4,8)],
                          loss.new_tensor(16. if rec is not None else 0.),*norms])
        if not vals.isfinite().all():
            raise FloatingPointError("Invalid reference or correction loss")
    opt.step()
    return vals


def optimizer(model):
    return torch.optim.AdamW([dict(params=model.editor.assessor.parameters(),lr=.00035),
                              dict(params=model.editor.proposal.parameters(),lr=.0001)],
                             weight_decay=.001,fused=True)


def smoke(side):
    key=ARMS[-8]
    model=assemble(side,key).eval().cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    slot,single=next(batches(torch.Generator().manual_seed(SEED)))
    q=load_source(side,0)
    validate_ids(q['ids'])
    data=items(q,0,slot,single)
    y,a=data[:2]
    with torch.no_grad():
        torch.testing.assert_close(model.parent.parent.parent(y[:8]),a[:8],rtol=.001,atol=.001)
        frozen=frozen_data(model,reader,side,y,a)
        goal=read(reader,project(data[4]) if side=="lora" else project(data[4])[:,None],side)[1]
        aux=[]
        for j in (0,1):
            ctx=[]
            for i,idx in partners(q["ids"],slot,j,"many_scene"):
                yy,aa=q["epochs"][i//2][:2]
                ctx.append(model.original(yy[i%2,idx].cuda(),aa[i%2,idx].cuda())[-1])
            aux.append(F.normalize(torch.stack(ctx).mean(0),dim=-1))
    values=step(model,optimizer(model),reader,side,(data,frozen,goal,torch.cat(aux)),UniqueReplay())
    if values[-2:].min()<=0 or any(p.grad is not None for p in model.parent.parameters()):
        raise ValueError("Invalid isolated gradients")
    reader.close()
    with torch.no_grad():
        parts=model.proposals(y[:12])
        assert torch.equal(parts[1][:,0],y[:12])
        for k in group(key):
            model.key=k
            torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],rtol=.001,atol=.001)
        results,_=evaluate(model,group(key),y[:12],ref,exact,side)
        dense,_=original_evaluate(model,group(key),y[:12],ref,exact,side,selector=choose)
        for actual,expected in zip(results,dense,strict=True):
            np.testing.assert_allclose(actual,expected,rtol=1.e-5,atol=1.e-5)
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,values[-2:].tolist(),torch.cuda.max_memory_allocated()//2**20,flush=True)


def fit(side,key):
    start=time.monotonic()
    model=assemble(side,key)
    model.cuda()
    model.editor.train()
    ref,_,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    bank=[load_source(side,i) for i in range(SHARDS)]
    caches=[cache(side,i,q) for i,q in enumerate(bank)]
    reader=FrozenReadout(side,ref)
    ids=torch.cat([q['ids'] for q in bank])
    scenes=torch.bincount(ids[:,3]).tolist()
    if (len(ids)!=21600 or ids[:,0].unique().numel()!=1200 or ids[:,0].min()<b.ROLES[side][0]
            or torch.bincount(ids[:,1]).tolist()!=[4320]*5 or scenes!=[2400,2400,4800,2400,2400,7200]):
        raise ValueError("Incomplete source coverage")
    opt=optimizer(model)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00002)
    gen=torch.Generator().manual_seed(SEED)
    memory=UniqueReplay() if config(key)['replay'] else None
    steps=0
    history=[]
    for epoch in range(EPOCHS):
        total=torch.zeros(len(FIELDS),device="cuda")
        for j in torch.randperm(SHARDS,generator=gen).tolist():
            for slot,single in batches(gen):
                data=gather(bank[j],caches[j],epoch,slot,single,config(key)['teacher_mode'])
                values=step(model,opt,reader,side,data,memory)
                sched.step()
                steps+=1
                total+=values
                if steps in (1,10) or steps%150==0:
                    print("FIT",side,key,steps,values[0].item(),round(time.monotonic()-start,2),flush=True)
        history.append((total/600).tolist())
    reader.close()
    guard.end_reader(ref)
    if steps!=STEPS:
        raise ValueError("Incomplete policy training")
    seconds=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    model.cpu().eval()
    counts=dict(U=dict(packets=1200,unique=43200*EPOCHS,noise_pairs=21600*EPOCHS,
                       clean=1200*EPOCHS,corrupt=43200*EPOCHS,scenes=[2*i for i in scenes]),
                receiver_slots=torch.bincount(ids[:,1]).tolist(),sequence_targets=EPOCHS)
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        params=sum(p.numel() for p in model.parent.parameters())
        per=sum(p.numel() for p in model.editor.parameters())
        b.save(dest/"frozen.json",dict(metadata(side,k),history=history,fields=FIELDS,
               params=params+per,trainable=per,pack_params=params+per,seconds=seconds,peak_MiB=peak))
        print("FROZEN",side,k,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[5:]))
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
                  held_evaluator=partial(held_group,selector=choose,anchor_name="PDV4"))
    raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
