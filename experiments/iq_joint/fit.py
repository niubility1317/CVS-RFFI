"""Source-only training stages and honest no-query smoke. No target loaders run here."""
import copy
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from bindings import (ROOT, SEED, ROLES, N, CLASSES, PRETRAIN, CONTINUE, VIEWS,
                      read, save, roles, held_ids, tensor, get_reader, forward, source_parent)
from iq_inverse import JointIQ, paired_loss, power


def export(path, obj):
    with path.open("xb") as f:
        torch.save(obj.state_dict(),f)


def load(path, obj):
    obj.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return obj


def fine_reader(ref,side):
    net=copy.deepcopy(ref).requires_grad_(True).eval()
    enc=net.encoder if side=="lora" else net
    enc.core.id_backbone.sinc.requires_grad_(False)
    return net


def guide(logits, h, teacher, h0):
    prob=teacher.detach().softmax(1)
    kl=F.kl_div(logits.log_softmax(1),prob,reduction="none").sum(1)
    return ((kl+.6*(1-F.cosine_similarity(h,h0.detach()))) * prob.amax(1)).mean()


def smoke(side):
    ref,exact,project=get_reader(side)
    x,_,_=roles(side,"U_s")
    x=tensor(x[held_ids(side)[:4]])
    m=JointIQ().cuda()
    z=m(x)
    with torch.no_grad():
        t=exact(x)
        logits,feat=forward(ref,t,side)
        err=(t-project(x)).abs().mean().item()
    if logits.shape!=(4,CLASSES[side]) or not err<.002 or not logits.isfinite().all():
        raise ValueError("Wrong source reader or DSP")
    # Verify the actual guidance gradient, not only waveform loss.
    a,h=forward(ref,project(z),side)
    loss=guide(a,h,logits,feat)
    loss.backward()
    for part in [m.channel,m.noise,m.detail]:
        g=part[-1].weight.grad
        if g is None or not torch.isfinite(g).all() or g.abs().max()<=0:
            raise ValueError("Source waveform gradient missing")
    other=fine_reader(ref,side)
    pred,_=forward(other,t,side)
    test_loss,_,_=objective(other,project,x,x,side,np.arange(4),np.asarray(logits.argmax(1).tolist()),
                            logits,[2,3],[0,1])
    test_loss.backward()
    torch.nn.utils.clip_grad_norm_(other.parameters(),1.,error_if_nonfinite=True)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,err,tuple(a.shape),float(loss.detach()),flush=True)


@torch.no_grad()
def diagnostic(side,root):
    ref,exact,_=get_reader(side)
    x,_,_=roles(side,"U_s")
    x=x[held_ids(side)]
    def decide(w):
        decisions=[]
        for i in range(0,len(w),48):
            logits,_=forward(ref,exact(tensor(w[i:i+48])),side)
            if not logits.isfinite().all():
                raise FloatingPointError("Diagnostic")
            decisions.extend(logits.argmax(1).tolist())
        return np.asarray(decisions)
    target=decide(x)
    records={}
    for view in VIEWS[1:]:
        w=np.load(root/(view+".npy"),allow_pickle=False)
        if w.shape!=(300,4,N[side]):
            raise ValueError(view)
        y=decide(w.reshape(-1,N[side])).reshape(300,4)
        hit=y==target[:,None]
        counts=hit.sum(0).tolist()
        records[view]=dict(counts=counts,interaction_pp=(counts[3]+counts[0]-counts[1]-counts[2])/3,
                           joint_only=int(((~hit[:,:3].any(1))&hit[:,3]).sum()))
    save(root/"diagnostic.json",dict(side=side,modes=["raw","subtract","operator","both"],
        metric="same-packet clean agreement, not TX accuracy",physical_U=300,views=records))
    print("R0_COMPLETE",records,flush=True)


def pair_indices(count, mates, nL, rng, half):
    # 25% labelled positions, in-domain, no U labels. The same simulator seed is used within each pair.
    a=np.concatenate((rng.integers(nL,size=half//4),rng.integers(nL,count,size=half-half//4)))
    ids=np.r_[a,mates[a]]
    kind=rng.integers(0,2,len(a))
    kind=np.tile(kind,2)
    mask=rng.random(half)<.15
    mask=np.tile(mask,2)
    return ids,kind,mask


def sample_pairs(bank, mates, nL, rng, half, side):
    ids,kind,mask=pair_indices(len(bank),mates,nL,rng,half)
    raw=bank[ids]
    x=raw[:,0]
    y=raw[np.arange(len(ids)),1+2*kind].copy()
    s=raw[np.arange(len(ids)),2+2*kind].copy()
    y[mask],s[mask]=x[mask],x[mask]
    timing=torch.tensor(((~mask)&(side=="wisig")).astype(int).tolist(),device="cuda")
    return ids,tensor(x),tensor(y),tensor(s),timing


def objective(net, transform, x, restored, side, ids, labels, teacher, u, known):
    # Both control and joint train their own complete reader, never a new head on a frozen backbone.
    logits,_=forward(net,transform(torch.cat([x[known],restored])),side)
    lab=torch.tensor(labels[ids[known]].tolist(),device=x.device,dtype=torch.long)
    c,p=logits.split([len(lab),len(ids)])
    ce=F.cross_entropy(c,lab,label_smoothing=.01)+.68*F.cross_entropy(p[known],lab,label_smoothing=.01)
    conf,pl=teacher[u].softmax(1).max(1)
    keep=conf>=.95
    ssl=(F.cross_entropy(p[u],pl,reduction="none")*keep).mean()
    return ce+ssl,keep.sum().item(),len(keep)


def fit(side, stage, root):
    if side!="lora" or stage not in ("R3","R6","R9"):
        raise ValueError("Only unfinished LoRa arms can train in this continuation")
    common=source_parent(side)
    ref=project=None
    joint=stage=="R9"
    guided=stage in ("R6","R9")
    if guided:
        ref,_,project=get_reader(side)
    if joint:
        labels=roles(side,"L_s",labels=True)[2]
        reader,control=fine_reader(ref,side),fine_reader(ref,side)
    nL,nU=ROLES[side]
    meta=read(common/"pairs.json")
    bank=np.load(common/"pairs.npy",allow_pickle=False,mmap_mode="r")
    mates=np.load(common/"mate.npy",allow_pickle=False)
    if (meta["side"]!=side or meta["L"]!=nL or meta["U"]!=nU-300 or meta["seed"]!=SEED or
            bank.shape!=(nL+nU-300,5,N[side]) or not np.array_equal(mates[mates],np.arange(len(bank)))
            or np.any(mates[:nL]>=nL)):
        raise ValueError("Source role mismatch")
    net=JointIQ().cuda()
    steps=CONTINUE
    load(common/"base"/"final.pt",net)
    groups=[dict(params=net.parameters(),lr=.000085)]
    if joint:
        groups.extend([dict(params=m.parameters(),lr=.000015) for m in (reader,control)])
    opt=torch.optim.AdamW(groups,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=1.e-6)
    rng=np.random.default_rng(SEED+1)
    start=time.monotonic()
    accepted=exposure=0
    half=8 if side=="lora" else 48
    for step in range(1,steps+1):
        ids,x,y,s,timing=sample_pairs(bank,mates,nL,rng,half,side)
        opt.zero_grad(set_to_none=True)
        z,state=net(y,aux=True)
        physical=paired_loss(z,state,x,s,timing)
        dx=x[:half]-x[half:]
        dz=z[:half]-z[half:]
        diff=(power(dz-dx).mean(1)/power(dx).mean(1).clamp_min(.01)).mean()
        loss=physical+.12*diff
        if guided:
            with torch.no_grad():
                logits0,h0=forward(ref,project(x),side)
            pred,h=forward(ref,project(z),side)
            loss=loss+.1*guide(pred,h,logits0,h0)
        if joint:
            known,u=np.flatnonzero(ids<nL).tolist(),np.flatnonzero(ids>=nL).tolist()
            joint_loss,k,n=objective(reader,project,x,z,side,ids,labels,logits0,u,known)
            direct,_,_=objective(control,project,x,y,side,ids,labels,logits0,u,known)
            loss=loss+.1*(joint_loss+direct)
            accepted+=k
            exposure+=n
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if joint:
            for m in (reader,control):
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in (1,10) or step%200==0:
            print("FIT",side,stage,step,steps,"physical",float(physical.detach()),"loss",float(loss.detach()),
                  "grad",float(norm),"sec",round(time.monotonic()-start,2),"accepted",accepted,exposure,flush=True)
    export(root/"final.pt",net)
    if joint:
        export(root/"joint.pt",reader)
        export(root/"direct.pt",control)
    save(root/"frozen.json",dict(side=side,stage=stage,steps=steps,seed=SEED,seconds=time.monotonic()-start,
        params=sum(p.numel() for p in net.parameters()),peak_MiB=torch.cuda.max_memory_allocated()//2**20,
        U_label_reads=0,target_reads=0,pseudo_accepted=accepted,pseudo_exposure=exposure,
        input="one native packet",parent="base",parent_path=str(common/"base"),teacher=guided,
        labelled_identity_updates=joint))
    print("FROZEN",side,stage,flush=True)


def policy():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


if __name__=="__main__":
    policy()
    stage,side=sys.argv[1:]
    if stage=="smoke":
        smoke(side)
    elif stage=="diagnostic":
        diagnostic(side,ROOT/side/"R0")
    elif stage in ("R3","R6","R9"):
        fit(side,stage,ROOT/side/stage)
    else:
        raise ValueError(stage)
