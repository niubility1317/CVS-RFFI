"""Train resolution and redraw contrasts on the frozen r87 candidate measurements."""
import sys
import time
import numpy as np
import torch
import bindings as b
import branch_impact_run as old
import motion_field_run as mt
from sample_field import ARMS,Field,Recovery,first,group,design,restore,objective,rms,UNITS
from branch_impact import features
from branch_transfer_audit import correlation
from fingerprint_preserve_run import divergence,alignment
from fit import export,policy
from frozen_guide_run import FrozenStudy
from iq_inverse import power
from predict import decide
from risk_field_run import clip_folds

RUN="20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89"
SHARDS=old.SHARDS
SEED=2026122801
UPDATES=2400


def metadata(side,key):
    lead=first(key)
    ordered,paired=design(key)
    base=old.metadata(side,"BIP9")
    return dict(base,stage=key,seed=SEED,origin=lead,shared_prediction=lead,
                ordered=ordered,paired=paired,readout=ARMS.index(key)%3,
                updates=UPDATES if key==lead else 0,bank=(b.RUNS/RUN/side).as_posix(),
                source_bank=base["bank"])


def previous(side,index,suffix=""):
    if suffix:
        import branch_replicas_run as data_source
    else:
        data_source=old
    path=b.RUNS/data_source.RUN/side/f"shard{suffix}{index}.pt"
    q=torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
    if q["meta"]!=data_source.metadata(side,"BIP0"+suffix) or q["index"]!=index:
        raise ValueError("Wrong upstream candidate measurement")
    return q["data"]


def teacher_step(kl,gradient,reference_error):
    # Damped least-norm step in the complex IQ space with the real inner product.
    g2=power(gradient).sum(1,True)
    r2=power(reference_error).sum(1,True)
    loss=kl.clamp_min(0.)[:,None]
    return -gradient*loss/(g2+loss.square()/r2.clamp_min(1.e-10)+1.e-12)


def sensitivity(side,ref,project,p,teacher,signal,x):
    with torch.enable_grad():
        z=p.detach().requires_grad_(True)
        logits=b.forward(ref,project(z),side)[0]
        kl=divergence(logits,teacher)
        g=torch.autograd.grad(kl.sum(),z)[0]
    return teacher_step(kl.detach(),g,p-alignment(side,signal,x))


def check_real(side,pool,y,z,c,x,ref,exact):
    for lead in ARMS[:6:3]:
        net=Recovery(lead,b.N[side])
        net.base=pool
        net=net.cuda().eval().requires_grad_(False)
        out=net.head(y,z,c,x)
        for k in group(lead):
            net.key=k
            actual=restore(k,z,c,out)[0]
            torch.testing.assert_close(actual,net(y),rtol=2.e-5,atol=2.e-5)
            torch.testing.assert_close(net(y[:1]),actual[:1],rtol=6.e-4,atol=1.e-4)
            if not b.forward(ref,exact(actual),side)[0].isfinite().all():
                raise ValueError("Invalid paired response")


@torch.no_grad()
def prepare(side,index,smoke=False,*,suffix="",upstream=old.cf.RUN,run_id=RUN,definition=metadata):
    data=previous(side,index,suffix)
    pool=old.build(side,suffix,upstream).cuda()
    ref,exact,project=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    total=0
    proof=[]
    if not smoke:
        cache=torch.empty((10000,16,b.N[side]),dtype=torch.complex64)
    for x,y,signal,info,last in old.source_batches(side,index):
        sl=slice(total,total+len(y))
        if not torch.equal(info.cpu(),data[-1][sl]):
            raise ValueError("Different packet, RX, scene or noise draw")
        if total%(len(y)*25)==0:
            teacher=b.forward(ref,exact(x),side)[0]
        z,c=pool(y)
        compact=features(y,z,c)
        torch.testing.assert_close(compact,data[0][sl].cuda(),rtol=1.e-4,atol=5.e-5)
        p=c[:,-1]
        step=sensitivity(side,ref,project,p,teacher,signal,x)
        # Only the two targets may use the exact simulator or clean reference.
        n=(y-signal)/rms(y)
        d=UNITS*step/rms(p)
        if not (n.isfinite().all() and d.isfinite().all()):
            raise FloatingPointError("Invalid sample target")
        target=teacher.argmax(1)
        raw,corrected=decide(ref,exact(torch.cat((p,p+step))),side).chunk(2)
        a=raw==target
        h=corrected==target
        if not torch.equal(a.cpu(),data[-2][sl,-1]):
            raise ValueError("Native prior decision differs")
        if smoke:
            check_real(side,pool,y,z,c,compact,ref,exact)
            guard.end_reader(ref)
            print("REAL_CHECKPOINT_NO_QUERY_PASS",side,float(power(step).mean()),flush=True)
            return
        cache[sl].copy_(torch.cat((torch.stack((y,z,n,d),1),c),1))
        proof.append(torch.stack((info[:,3].float(),a.float(),h.float(),rms(d)[:,0]/UNITS),1).cpu())
        total+=len(y)
        if last:
            print("ORDER_BANK",side,index,total,flush=True)
    guard.end_reader(ref)
    if total!=10000:
        raise ValueError("Incomplete feature cache")
    with (b.RUNS/run_id/side/f"shard{suffix}{index}.pt").open("xb") as f:
        torch.save(dict(meta=definition(side,ARMS[0]+suffix),index=index,info=data[-1],waves=cache,
                        teacher=torch.cat(proof)),f)


def paired_order(info,gen):
    # Exactly 20 draws per receiver, 24 same-channel pairs and 52 other records.
    ids,rx,code,scene=info.unbind(1)
    n=len(info)//100
    if not n or n%5 or len(info)!=100*n:
        raise ValueError("Incomplete receiver-balanced batches")
    left=torch.empty(n,24,dtype=torch.long)
    right=torch.empty_like(left)
    other=torch.empty(n,52,dtype=torch.long)
    a=torch.arange(n)[:,None]
    for r in range(5):
        allowed=rx==r
        i=((code<6)&allowed).nonzero().flatten()
        j=((code>=18)&(code<24)&allowed).nonzero().flatten()
        rem=(((code>=6)&(code<18)|(code==24))&allowed).nonzero().flatten()
        i=i[(ids[i]*25+code[i]).argsort()]
        j=j[(ids[j]*25+code[j]).argsort()]
        if not (len(i)==len(j)==n*24//5 and len(rem)==n*52//5 and
                torch.equal(ids[i],ids[j]) and torch.equal(code[i]+18,code[j])
                and torch.equal(scene[i],scene[j])):
            raise ValueError("Mismatched noise twins")
        ix=torch.randperm(len(i),generator=gen)
        # The last four slots of each batch omit the receiver a % 5.
        mask=(torch.arange(24)[None]+a+1)%5==r
        left[mask]=i[ix]
        right[mask]=j[ix]
        # Ten per receiver plus two extras for the one with four pairs.
        loose=torch.cat((torch.arange(50)[None].expand(n,-1)%5,a.expand(-1,2)%5),1)
        other[loose==r]=rem[torch.randperm(len(rem),generator=gen)]
    return torch.cat((left,right,other),1)


def read_bank(side,*,suffix="",run_id=RUN,definition=metadata):
    banks=[]
    for i in range(SHARDS):
        data=previous(side,i,suffix)
        path=b.RUNS/run_id/side/f"shard{suffix}{i}.pt"
        q=torch.load(str(path),map_location="cpu",weights_only=True,mmap=True)
        if (q["meta"]!=definition(side,ARMS[0]+suffix) or q["index"]!=i or
                not torch.equal(q["info"],data[-1]) or q["waves"].shape!=(10000,16,b.N[side])):
            raise ValueError("Wrong sample supervision or order")
        banks.append((q["waves"],*data,q["teacher"]))
    return banks,old.coverage(side,torch.cat([r[-2] for r in banks]))


def batch(data,ix):
    waves,x,g,br,noise,hit,info,_=data
    w=waves.index_select(0,ix).cuda()
    args=w[:,0],w[:,1],w[:,4:],x[ix].cuda()
    labels=g[ix].cuda(),br[ix].cuda(),noise[ix].cuda(),info[ix,1].cuda(),w[:,2],w[:,3]
    return args,labels


@torch.no_grad()
def held_receiver(net,banks):
    from noise_support_audit import band
    collected=[]
    truth=[]
    metadata_rows=[]
    for data in banks:
        for ix in torch.arange(10000).split(100):
            args,labels=batch(data,ix)
            gain,_,_,rx,n,d=labels
            q,_,_,noise,field=net(*args)
            j=torch.arange(len(ix),device=rx.device)
            nq,dq=noise[rx,j],field[rx,j]
            def measures(out,goal):
                return (power(out-goal).sum(1),power(goal).sum(1),
                        (out.conj()*goal).real.sum(1),power(out).sum(1))
            signal=args[0]/rms(args[0])-n
            mask=band(signal)
            def inside(t):
                p=power(torch.fft.fft(t,norm="ortho"))
                return (p*mask).sum(1),(p*(~mask)).sum(1)
            metrics=torch.stack((*measures(nq,n),*measures(dq,d),*inside(n),*inside(nq-n),mask.float().mean(1)),1)
            collected.append((q[rx,j].cpu(),gain.cpu(),metrics.cpu()))
        metadata_rows.append(data[-2])
        truth.append((data[-3],data[-1]))
    scores,gain,metrics=[torch.cat(v) for v in zip(*collected,strict=True)]
    hit,teacher=[torch.cat(v) for v in zip(*truth,strict=True)]
    info=torch.cat(metadata_rows)
    ids,_,code,scene=info.unbind(1)
    left=(code<6).nonzero().flatten()
    right=((code>=18)&(code<24)).nonzero().flatten()
    left=left[(ids[left]*25+code[left]).argsort()]
    right=right[(ids[right]*25+code[right]).argsort()]
    if not torch.equal(ids[left]*25+code[left]+18,ids[right]*25+code[right]):
        raise ValueError("Unmatched held pairs")
    ix=torch.arange(len(scores))
    choice=torch.nn.functional.pad(scores,(1,0)).argmax(1)
    results={}
    for name,mask in (("all",scene>=0),("low_suburban",scene==2),("low_urban",scene==5),("clean",scene<0)):
        m=mask[left]
        i,j=left[m],right[m]
        original=hit[mask,0]
        selected=hit[ix,choice][mask]
        ref=teacher[mask,1].bool()
        updated=teacher[mask,2].bool()
        nerr,nt,nd,npred,derr,dt,dd,dpred,ni,no,ei,eo,share=metrics[mask].double().sum(0)
        def cos(a,b,c):
            return float(a/(b*c).sqrt()) if b*c>0 else None
        results[name]=dict(n=int(mask.sum()),pairs=len(i),possible=int(((~original)&hit[mask].any(1)).sum()),
                 fixed=int((~original&selected).sum()),lost=int((original&~selected).sum()),
                 parent=int(original.sum()),prior=int(ref.sum()),
                 transfer=correlation(scores[mask],gain[mask]),
                 redraw=correlation(scores[i]-scores[j],gain[i]-gain[j]) if len(i) else None,
                 noise_nmse=float(nerr/nt) if nt>0 else None,noise_cos=cos(nd,nt,npred),
                 in_nmse=float(ei/ni) if ni>0 else None,out_nmse=float(eo/no) if no>0 else None,
                 band_share=float(share/mask.sum()),
                 field_nmse=float(derr/dt) if dt>0 else None,field_cos=cos(dd,dt,dpred),
                 teacher_fix=int((~ref&updated).sum()),teacher_harm=int((ref&~updated).sum()),
                 teacher_delta=float(teacher[mask,3].mean()))
    return results


def fit(side,lead,*,suffix="",upstream=old.cf.RUN,run_id=RUN,definition=metadata,seed=SEED):
    start=time.monotonic()
    banks,counts=read_bank(side,suffix=suffix,run_id=run_id,definition=definition)
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(seed)
    net=Field(lead).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,UPDATES,eta_min=.000025)
    step=0
    history=[]
    for _ in range(6):
        total=0.
        for i in torch.randperm(SHARDS,generator=gen).tolist():
            data=banks[i]
            for ix in paired_order(data[-2],gen):
                opt.zero_grad(set_to_none=True)
                args,labels=batch(data,ix)
                loss=objective(lead,net(*args),*labels)
                if not loss.isfinite():
                    raise FloatingPointError("Nonfinite sample sensitivity")
                loss.backward()
                clip_folds(net)
                opt.step()
                sched.step()
                total+=loss.detach()
                step+=1
                if step in (1,10) or step%200==0:
                    print("FIT",side,lead,step,float(loss),round(time.monotonic()-start,1),flush=True)
        history.append(float(total/400))
    if step!=UPDATES:
        raise ValueError("Incomplete matched exposure")
    elapsed=time.monotonic()-start
    peak=torch.cuda.max_memory_allocated()//2**20
    b.save(b.RUNS/run_id/side/(lead+suffix)/"receiver.json",held_receiver(net,banks))
    model=Recovery(lead,b.N[side])
    model.base=old.build(side,suffix,upstream)
    model.head=net.cpu()
    for k in group(lead):
        dest=b.RUNS/run_id/side/(k+suffix)
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(definition(side,k+suffix),history=history,
               params=sum(p.numel() for p in model.parameters()),
               trainable=sum(p.numel() for p in net.parameters()),
               peak_MiB=peak if k==lead else 0,seconds=elapsed if k==lead else 0.))
        print("FROZEN",side,k,flush=True)


def evaluate(net,keys,y,ref,exact,side):
    z,c=net.base(y)
    out=net.head(y,z,c,features(y,z,c))
    outputs=[]
    audit=[]
    raw=decide(ref,exact(y),side)
    for key in keys:
        result,w=restore(key,z,c,out)
        if not result.isfinite().all():
            raise FloatingPointError("Nonfinite restoration")
        pred=decide(ref,exact(result),side)
        edit=(power(result-y).mean(1)/power(y).mean(1).clamp_min(1.e-18)).sqrt()
        relative=(power(result-z).mean(1)/power(z).mean(1).clamp_min(1.e-12)).sqrt()
        changed=(power(result-c[:,-1]).mean(1)/power(c[:,-1]).mean(1).clamp_min(1.e-12)).sqrt()
        prior=w[:,-1] if w is not None else torch.full_like(changed,-1.)
        audit.append(torch.stack((relative,changed,prior),1))
        outputs.append(np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32))
    return outputs,audit


def stats(values):
    ratio,delta,prior=torch.cat(values).unbind(1)
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),
                prior=float(prior.mean()) if prior.min()>=0 else None,
                changed=int((delta>1.e-6).sum()),median_vs_prior=float(delta.median()),
                above_vs_prior=int((delta>.012).sum()),p95_vs_prior=float(torch.quantile(delta,.95)))


def predict(side,lead):
    mt.predict_group(side,group(lead),b.RUNS/RUN/side,metadata,group(lead),Recovery,
                     evaluator=evaluate,summarize=stats)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return prepare(side,0,True)
    if stage in [f"shard{i}" for i in range(SHARDS)]:
        return prepare(side,int(stage[-1]))
    if stage=="score" and side=="wisig":
        from score import score
        metadata(side,key)
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=first(key):
        raise ValueError("Only group leads own fitting and prediction")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict(side,key)
    else:
        raise ValueError("Invalid stage or score location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
