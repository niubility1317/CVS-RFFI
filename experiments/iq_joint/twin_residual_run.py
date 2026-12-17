"""Train on simulator twins with exact channel/noise targets. Native one-packet prediction."""
import sys
import time

import numpy as np
import torch

import bindings as b
from action_surface_run import coverage,energy,load_order,load_trace,read_hard,training_bank,extra_bank,SHARDS
from band_space_data import alignment
from export_unified_g import native_model
from fit import policy,export,load
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from measure_run import predict_native
from repeated_benefit_run import EXTRA,extra_ids
from temporal_critic_run import RUN as TC, metadata as tc_metadata
from twin_residual import ARMS,TWINS,TwinEditor,TwinInverse,design,observe,losses

RUN="20261217-phase1-iq-twin-residual-wisig-lora-m16-r74"
SEED=2026122101
BATCH=50
EPOCHS=6
STEPS=EPOCHS*20000//BATCH


def metadata(side,key):
    if side not in b.SIDES:
        raise ValueError("Wrong side")
    free,physical,protect=design(key)
    anchor=tc_metadata(side,"TC1")
    return dict(side=side,stage=key,teacher=True,free=free,physical=physical,protect=protect,
                steps=STEPS,base_steps=0,seed=SEED,draw_seed=EXTRA,batch=BATCH,epochs=EPOCHS,
                source=anchor["source"],bank=(b.RUNS/RUN/side).as_posix(),
                parent=(b.RUNS/TC/side/"TC1"/"final.pt").as_posix(),reader_seed=anchor["reader_seed"],
                U_label_reads=0,target_reads=0,labelled_identity_updates=False,
                g_updated=True,f_updated=False,student_to_g=False,
                feedback_steps=0,pseudo_accepted=0,pseudo_exposure=0)


def batch_order(info,gen):
    # 200 packets x 25 observations per shard. Draw matched pairs together.
    ids,_,code,scene=info.unbind(1)
    left=(code<6).nonzero().flatten()
    right=(code>=18).logical_and(code<24).nonzero().flatten()
    others=((code>=6)&(code<18)|(code==24)).nonzero().flatten()
    left=left[(ids[left]*25+code[left]).argsort()]
    right=right[(ids[right]*25+code[right]).argsort()]
    if not (len(left)==len(right)==1200 and len(others)==2600 and
            torch.equal(ids[left],ids[right]) and torch.equal(code[left]+18,code[right])
            and torch.equal(scene[left],scene[right])):
        raise ValueError("Redraw does not match original channel")
    p=torch.randperm(len(left),generator=gen).reshape(-1,TWINS)
    single=others[torch.randperm(len(others),generator=gen)].reshape(len(p),-1)
    return torch.cat((left[p],right[p],single),1)


def shard_header(side,index):
    m=metadata(side,ARMS[0])
    return dict(index=index,side=side,source=m["source"],parent=m["parent"],seed=EXTRA,
                reader_seed=m["reader_seed"])


@torch.no_grad()
def prepare(side,index,smoke=False):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,levels=load_order(side,src,mates,nl)
    ids=extra_ids(groups,mates,nl,EXTRA)[index].flatten()
    trace=load_trace(side,len(bank))
    hard,htags=read_hard(side,src,len(bank))
    parent=native_model(side,"TC1",b.RUNS/TC).cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    def read(z):
        return b.forward(ref,exact(z),side)[0]
    gen=torch.Generator(device="cuda").manual_seed(EXTRA+index+1)
    chunk=10 if side=="lora" else 40
    total=0
    stored=None
    for start in range(0,len(ids),chunk):
        pos=ids[start:start+chunk]
        x=b.tensor(bank[pos,0])
        teacher=read(x)
        seq=torch.tensor(pos.tolist(),device="cuda",dtype=torch.long)
        for k in range(19):
            if k<12:
                slot,kind=divmod(k,2)
                values=bank[pos,1+2*kind:3+2*kind] if slot==0 else extra[pos,slot-1,kind]
                marks=trace[pos,slot,kind,:,11:13]
            elif k<18:
                values=hard[pos,k-12]
                marks=htags[pos,k-12,:,11:13]
            if k==18:
                obs=[(24,x)]
                s=x
            else:
                y,s=b.tensor(values[:,0]),b.tensor(values[:,1])
                tags=torch.frombuffer(bytearray(marks.tobytes()),dtype=torch.float32).reshape(marks.shape).cuda()
                torch.testing.assert_close(torch.stack((energy(s),energy(y-s)),2),tags,rtol=2.e-5,atol=2.e-6)
                obs=[(k,y)]
                if k<6:
                    eps=torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=gen)
                    obs.append((18+k,s+eps*power(y-s).mean(1,True).sqrt()))
            if k<12:
                scene=torch.tensor(((levels[pos]+slot)%3+3*kind).tolist(),device=x.device)
            else:
                scene=torch.full_like(seq,-1 if k==18 else (2 if k<14 else 5))
            for code,current in obs:
                waves,steps=observe(parent,current)
                baseline=torch.stack(read(torch.cat((current,waves[:,3]))).chunk(2),1)
                clean=alignment(side,s,x)
                info=torch.stack((seq,torch.full_like(seq,start//40),torch.full_like(seq,code),scene),1)
                values=(waves,steps,clean,s,teacher,baseline,info)
                if not all(v.isfinite().all() for v in values):
                    raise FloatingPointError("Non-finite source data")
                if stored is None:
                    size=chunk*2 if smoke else 5000
                    stored=[torch.empty((size,*v.shape[1:]),dtype=v.dtype,device="cpu") for v in values]
                for dst,v in zip(stored,values,strict=True):
                    dst[total:total+chunk].copy_(v)
                total+=chunk
            if smoke:
                model=TwinInverse("TR7",b.N[side],parent).cuda()
                z=model(y)
                torch.testing.assert_close(z,parent(y),atol=4.e-5,rtol=2.e-4)
                torch.testing.assert_close(model(y[:1]),z[:1],atol=5.e-5,rtol=2.e-4)
                with torch.enable_grad():
                    def project_read(z):
                        return b.forward(ref,project(z),side)[0]
                    loss,_=losses(model.editor,*(v.cuda() for v in stored[:-1]),project_read,chunk)
                    loss.backward()
                    g=torch.nn.utils.clip_grad_norm_(model.editor.parameters(),1.,error_if_nonfinite=True)
                    if not loss.isfinite() or g<=0:
                        raise ValueError("Invalid gradient")
                guard.end_reader(ref)
                print("REAL_CHECKPOINT_NO_QUERY_PASS",side,"grad",float(g),flush=True)
                return
        print("TWIN_BANK",side,index,start+chunk,total,flush=True)
    guard.end_reader(ref)
    if total!=5000:
        raise ValueError("Incomplete packet bank")
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(dict(shard_header(side,index),data=stored),f)


def open_bank(side):
    bundles=[]
    for i in range(SHARDS):
        shard=torch.load(str(b.RUNS/RUN/side/f"shard{i}.pt"),map_location="cpu",mmap=True,weights_only=True)
        if any(shard[k]!=v for k,v in shard_header(side,i).items()):
            raise ValueError("Mismatched source shard")
        bundles.append(shard["data"])
    counts=coverage(side,torch.cat([t[-1] for t in bundles]))
    return bundles,counts


def train(side,key,out):
    banks,counts=open_bank(side)
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    def read(z):
        return b.forward(ref,project(z),side)[0]
    torch.manual_seed(SEED)
    net=TwinEditor(key).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000015)
    gen=torch.Generator().manual_seed(SEED)
    step=0
    history=[]
    start=time.monotonic()
    for epoch in range(EPOCHS):
        totals=torch.zeros(5,device="cuda")
        for i in torch.randperm(SHARDS,generator=gen).tolist():
            data=banks[i]
            for ids in batch_order(data[-1],gen):
                values=[v.index_select(0,ids).cuda() for v in data[:-1]]
                opt.zero_grad(set_to_none=True)
                loss,record=losses(net,*values,read,TWINS)
                if not loss.isfinite():
                    raise FloatingPointError("Non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                totals+=record
                step+=1
                if step in (1,10) or step%200==0:
                    print("FIT",side,key,step,STEPS,float(loss),round(time.monotonic()-start,2),flush=True)
        history.append((totals/(STEPS//EPOCHS)).tolist())
    if step!=STEPS:
        raise ValueError("Unexpected step count")
    guard.end_reader(ref)
    elapsed=time.monotonic()-start
    full=TwinInverse(key,b.N[side],native_model(side,"TC1",b.RUNS/TC))
    full.editor.load_state_dict(net.cpu().state_dict())
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",full)
    b.save(out/"frozen.json",dict(metadata(side,key),loss_by_epoch=history,
           params=sum(p.numel() for p in full.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=torch.cuda.max_memory_allocated()//2**20,seconds=elapsed))
    print("FROZEN",side,key,step,elapsed,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{j}" for j in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        train(side,key,out)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(k not in actual or actual[k]!=v for k,v in meta.items()):
            raise ValueError("Wrong twin model, side, loss or parent")
        net=load(out/"final.pt",TwinInverse(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Unsupported stage or truth access")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
