"""Matched physics, replay and correction-space experiments with frozen PAMF."""
import sys
from multiprocessing import get_context
import time
import torch
import bindings as b
import fingerprint_preserve_run as fp
from fingerprint_preserve import FrozenReadout
from frozen_guide_run import FrozenStudy
from fit import policy,export,load
from measure_run import predict_native
from export_unified_g import native_model
from path_replay_data import RUN,SHARDS,render,parent
from path_replay import ARMS,Recovery,PathEditor,design,objectives


def metadata(side,key):
    idx=design(key)
    aid={12:11,13:0}.get(idx,12)
    epochs={18:2,19:12}.get(idx,6)
    m=fp.metadata(side,"FP"+str(aid))
    return dict(m,stage=key,experiment=idx,objective=aid,steps=epochs*400,epochs=epochs,
                operator_bank=(b.RUNS/RUN/side).as_posix())


def schedule(info,idx):
    # Change only the 6 single replays. The 12 simultaneous twins remain paired.
    pos=torch.arange(len(info))
    if idx in (14,15):
        ids,_,codes,_=info.unbind(1)
        src,dst=(6,12) if idx==14 else (12,6)
        def positions(offset):
            p=((codes>=offset)&(codes<offset+6)).nonzero().flatten()
            return p[(ids[p]*25+codes[p]).argsort()]
        a,c=positions(src),positions(dst)
        if not torch.equal(ids[a],ids[c]):
            raise ValueError("Replay not matched by packet")
        pos[c]=a
    return pos


def open_banks(side,idx,epochs):
    data=[]
    physics=[]
    orders=[]
    for i in range(SHARDS):
        v=parent(side,i)
        q=torch.load(str(b.RUNS/RUN/side/f"shard{i}.pt"),weights_only=True,map_location="cpu",mmap=True)
        if (any(q.get(k)!=a for k,a in fp.header(side,i).items()) or q["from_run"]!=fp.RUN
                or not torch.equal(q["info"],v[-1]) or q["relative"]>2.e-5 or q["observed"]>2.e-6):
            raise ValueError("Wrong simulator or observation")
        data.append(v)
        physics.append((q["mapping"],q["data"],q["fir"].cuda()))
        orders.append(schedule(v[-1],idx))
    fp.coverage(side,torch.cat([v[-1] for v in data]))
    meta=torch.cat([v[-1][p] for v,p in zip(data,orders,strict=True)])
    counts={}
    for name,keep in (("L",meta[:,0]<b.ROLES[side][0]),("U",meta[:,0]>=b.ROLES[side][0])):
        ids,_,code,scene=meta[keep].unbind(1)
        n=len(ids.unique())
        tally=torch.bincount(scene+1,minlength=7)
        k=(idx in (14,15))
        counts[name]=dict(packets=n,corrupt=int(tally[1:].sum())*epochs,clean=int(tally[0])*epochs,
                          scenes=(tally[1:]*epochs).tolist(),unique=len((ids[code<24]*25+code[code<24]).unique()),
                          min_views=18 if k else 24,new_unique=n*6,noise_twins=n*6*epochs)
    return data,physics,orders,counts


def truth_at(pack,ids,y):
    mapping,table,fir=pack
    loc=mapping[ids]
    clean=(loc==len(table[0])).cuda()[:,None]
    values=[v.index_select(0,loc.clamp_max(len(v)-1)).cuda() for v in table]
    s,x,hp,state=values
    return torch.where(clean,y,s),torch.where(clean,y,x),hp,state,fir,clean


def smoke_trace(side):
    # The historical simulator and E112 use incompatible modules under the same name.
    if side=="wisig":
        import rx_run
        rx_run.bind()
    _,ids,table,fir=render(side,0,count=3)
    return ids,table,fir


def smoke(side):
    with get_context("spawn").Pool(1) as pool:
        ids,table,fir=pool.apply(smoke_trace,(side,))
    data=parent(side,0)
    y,base,target,*extras=fp.batch(data,ids,12)
    ref,_,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    original=native_model(side,"TC1",b.RUNS/fp.TC)
    net=Recovery("HX7",b.N[side],original).cuda().eval()
    torch.testing.assert_close(net(y),base,atol=1.e-4,rtol=3.e-4)
    out=net.editor(y,base)
    truth=(*[v.cuda() for v in table],fir.cuda(),torch.zeros(len(y),1,device=y.device,dtype=torch.bool))
    loss,_=objectives(3,side,out,y,base,target,truth)
    aid=fp.auxiliary(12,reader,project,out[0],extras)
    (loss+aid).backward()
    g=torch.nn.utils.clip_grad_norm_(net.editor.parameters(),1.,error_if_nonfinite=True)
    if not (g>0 and loss.isfinite() and aid.isfinite()):
        raise ValueError("Invalid path gradient")
    reader.close()
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(g),flush=True)


def train(side,key,out):
    meta=metadata(side,key)
    idx,aid,epochs=meta["experiment"],meta["objective"],meta["epochs"]
    banks,phy,orders,counts=open_banks(side,idx,epochs)
    start=time.monotonic()
    ratio=0.
    if aid:
        ref,_,project=b.get_reader(side)
        guard=FrozenStudy("FG04")
        guard.begin_reader(ref)
        reader=FrozenReadout(side,ref)
        ratio=fp.balance(aid,banks,reader,project)
    torch.manual_seed(fp.SEED)
    net=PathEditor(key).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,meta["steps"],eta_min=.000015)
    gen=torch.Generator().manual_seed(fp.SEED)
    history=[]
    step=0
    for epoch in range(epochs):
        stats=torch.zeros(8,device="cuda")
        for i in torch.randperm(SHARDS,generator=gen).tolist():
            data=banks[i]
            for slots in fp.batch_order(data[-1],gen):
                ids=orders[i][slots]
                y,base,target,*extras=fp.batch(data,ids,aid)
                opt.zero_grad(set_to_none=True)
                values=net(y,base)
                loss,parts=objectives(idx,side,values,y,base,target,truth_at(phy[i],ids,y))
                guide=fp.auxiliary(aid,reader,project,values[0],extras) if aid else loss.new_zeros(())
                total=loss+ratio*guide
                if not total.isfinite():
                    raise FloatingPointError("Invalid objective")
                total.backward()
                g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                step+=1
                stats+=torch.cat((parts,torch.stack((guide.detach(),g))))
                if step in (1,10) or step%200==0:
                    print("FIT",side,key,step,meta["steps"],float(total),round(time.monotonic()-start,2),flush=True)
        history.append((stats/400).tolist())
    if aid:
        reader.close()
        guard.end_reader(ref)
    if step!=meta["steps"]:
        raise ValueError("Unexpected update budget")
    elapsed=time.monotonic()-start
    full=Recovery(key,b.N[side],native_model(side,"TC1",b.RUNS/fp.TC))
    full.editor.load_state_dict(net.cpu().state_dict())
    b.save(out/"coverage.json",counts)
    export(out/"final.pt",full)
    b.save(out/"frozen.json",dict(meta,weight=ratio,history=history,
           params=sum(p.numel() for p in full.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=torch.cuda.max_memory_allocated()//2**20,seconds=elapsed))
    print("FROZEN",side,key,step,elapsed,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid dataset")
    if stage=="smoke":
        return smoke(side)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return render(side,int(stage[-1]))
    meta=metadata(side,key)
    out=b.RUNS/RUN/side/key
    if stage=="train":
        train(side,key,out)
    elif stage=="predict":
        actual=b.read(out/"frozen.json")
        if any(actual.get(k)!=v for k,v in meta.items()):
            raise ValueError("Wrong source, training design, step or reader")
        net=load(out/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
        predict_native(side,key,out,net)
    elif stage=="score" and side=="wisig":
        from score import score
        score(out,side,key)
    else:
        raise ValueError("Invalid action or truth access")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
