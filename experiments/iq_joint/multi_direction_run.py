"""Frozen teacher directions with matched source-only counterfactual observation training."""
import sys
import numpy as np
import torch
import bindings as b
import direction_student_run as dirs
import identity_repair_run as old
import action_value_run as previous
from multi_direction import ARMS,K,FieldNet,Recovery,config,first,group,objective,select,rms
from fit import policy,export
from predict import decide
from frozen_guide_run import FrozenStudy
from motion_field_run import predict_group
from sample_field_run import paired_order

RUN="20261218-phase1-iq-multiple-directions-wisig-lora-m64-r103"
FIELDS=("total","repair","protect","size","probability","paired","simulator")


def metadata(side,key):
    cfg=old.metadata(side,"IDP4")
    return dict(cfg,stage=key,origin=first(key),shared_prediction=first(key),**config(key),
                field_bank=(b.RUNS/dirs.RUN/side).as_posix(),branches=K,
                updates=old.UPDATES if first(key)==key else 0)


@torch.no_grad()
def paired_targets(dsp,waves,scale):
    observed=waves[:,0]
    prior=waves[:,1]*scale
    # These differences use the exact same simulated channel before/after adding noise.
    return torch.stack((dsp(observed)-dsp(observed-waves[:,6]),
                        dsp(prior+waves[:,7]*scale)-dsp(prior)),1)


def read_data(side,cfg,smoke=False):
    fields,counts,dsp,center=dirs.bank(side,dict(dsp=True))
    dsp=dsp.cuda()
    banks=[]
    for i,data in enumerate(fields):
        waves,scale,_,codes,labels,_,prior=old.reference(side,i)
        obs,z,info,sensor,need,size,conf=data
        if not torch.equal(info,codes) or not torch.equal(need,labels!=prior):
            raise ValueError("Mismatched source packets or reference decision")
        target=None
        if cfg["simulate"]:
            if smoke:
                # Keep complete replay pairs for the smoke update.
                chosen=paired_order(info,torch.Generator().manual_seed(old.SEED))[0]
                target=paired_targets(dsp,waves[chosen].cuda(),scale[chosen].cuda()).cpu()
                data=[x[chosen] for x in data]
                labels=labels[chosen]
            else:
                rows=[]
                for j in range(0,len(info),200):
                    sl=slice(j,j+200)
                    rows.append(paired_targets(dsp,waves[sl].cuda(),scale[sl].cuda()).cpu())
                target=torch.cat(rows)
            if not target.isfinite().all():
                raise FloatingPointError("Invalid simulator response")
        banks.append((*data,labels,target))
        if smoke:
            break
    return banks,counts,dsp.cpu(),center


def train_step(net,data,ix,cfg,reader,project):
    obs,z,sensor,need,size,conf,label=[data[i].index_select(0,ix).cuda() for i in (0,1,3,4,5,6,7)]
    target=data[8].index_select(0,ix).cuda() if cfg["simulate"] else None
    loss,vals=objective(net(obs,z),sensor,need,size,conf,label,target,cfg)
    loss.backward()
    return vals


def fit(side,key):
    cfg=config(key)
    data,counts,dsp,center=read_data(side,cfg)
    def build():
        m=FieldNet()
        m.center.copy_(center)
        return m
    net,hist,secs,peak=old.optimize(data,side,key,build,train_step,cfg,None,None)
    model=Recovery(key,b.N[side])
    model.base=old.orig.assemble(side,"NRE0")
    model.dsp=dsp
    model.head=net.cpu()
    for rule in group(key):
        dest=b.RUNS/RUN/side/rule
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,rule),history=hist,fields=FIELDS,
               params=sum(p.numel() for p in model.parameters()),
               trainable=sum(p.numel() for p in net.parameters()),size_center=float(center),
               peak_MiB=peak if rule==key else 0,seconds=secs if rule==key else 0.))
        print("FROZEN",side,rule,flush=True)


def smoke(side):
    key=ARMS[-4]
    data,_,dsp,center=read_data(side,config(key),True)
    lib=previous.assemble(side).cuda()
    net=Recovery(key,b.N[side])
    net.base=old.orig.assemble(side,"NRE0")
    net.dsp=dsp
    net.head.center.copy_(center)
    net=net.cuda()
    vals=train_step(net.head,data[0],torch.arange(100),config(key),None,None)
    torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.,error_if_nonfinite=True)
    if not vals.isfinite().all() or not vals[-1]>0:
        raise ValueError("Broken supervision")
    net=net.eval().requires_grad_(False)
    ref,exact,_=b.get_reader(side)
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    # The frozen LoRa reader inspects its filter version; preserve normal tensor metadata.
    with torch.no_grad():
        _,y,_,_,_=next(old.old.pool.source_batches(side,0,sampler=old.old.fresh,draw=old.old.DRAW))
        y=y[:8]
        parts=net.proposals(y)
        z0,m0,_=lib(y)
        torch.testing.assert_close(z0,parts[0])
        if m0.shape[1]!=20:
            raise ValueError("Wrong reference bank")
        for row in group(key):
            net.cfg=config(row)
            out=select(config(row)["rule"],*parts)
            with torch.inference_mode():
                torch.testing.assert_close(net(y[:1]),out[:1],atol=.0008,rtol=.0008)
            if not b.forward(ref,exact(out),side)[0].isfinite().all():
                raise ValueError("Nonfinite readout")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,vals.tolist(),flush=True)


def candidates(z,directions,size):
    amplitudes=size.clamp(-18.,0.).exp()[:,None,None]*rms(z)[:,None]
    grid=z.real.new_tensor((-1.,.5,1.,2.))
    return z[:,None]+((directions*amplitudes)[:,:,None,:]*grid[None,None,:,None]).flatten(1,2)


@torch.no_grad()
def held_group(side,keys,folder,net,ref,exact,rules):
    # Shuffling is a source-U diagnostic only. The test path has no access to another packet.
    lib=previous.assemble(side).cuda()
    src=b.source_parent(side)/"R0"
    clean=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    clean=clean/rms(clean)
    if len(clean)!=300:
        raise ValueError("Unexpected held source count")
    guard=FrozenStudy("FG04")
    guard.begin_reader(ref)
    views={k:{} for k in keys}
    diagnostics={}
    for scene in b.VIEWS[1:]:
        arr=np.load(src/(scene+".npy"),allow_pickle=False,mmap_mode="r")
        if arr.shape!=(300,2 if side=="wisig" else 4,b.N[side]):
            raise ValueError("Invalid source panel")
        totals={}
        details=[]
        for start in range(0,300,20):
            sl=slice(start,start+20)
            x=clean[sl]
            y,s=b.tensor(arr[sl,0]),b.tensor(arr[sl,1])
            z,d,p,size,weights=net.proposals(y)
            z0,moves,_=lib(y)
            torch.testing.assert_close(z,z0,atol=.0005,rtol=.0005)
            label=decide(ref,exact(x),side)
            raw=decide(ref,exact(y),side)==label
            prior=decide(ref,exact(z),side)==label
            def correct(u):
                v=torch.cat([decide(ref,exact(q),side) for q in u.flatten(0,1).split(100)])
                return v.reshape(len(x),-1)==label[:,None]
            prev=correct(z[:,None]+moves).any(1)
            new=correct(candidates(z,d,size)).any(1)
            choices=dict(raw=y,anchor=net.base.base.unit.spectral.base(y),prior=z)
            for k in keys:
                choices[k]=select(config(k)["rule"],z,d,p,size,weights)
            for k,result in choices.items():
                hit=decide(ref,exact(result),side)==label
                totals.setdefault(k,[]).append(old.orig.summarize_source(x,s,raw,result,hit,prior).cpu())
            # Rotate routing weights only. Directions, packet scales and need probabilities stay local.
            shuffled=select("mixture",z,d,p,size,weights.roll(1,0))
            fixed=[select("mixture",z,d,p,size,torch.eye(K,device=y.device)[j].expand_as(weights))
                   for j in range(K)]
            matched=correct(torch.stack([shuffled,*fixed],1))
            rescue=matched&~prior[:,None]
            harm=~matched&prior[:,None]
            details.append(torch.cat((torch.stack((~prior,~prior&prev,~prior&new,
                          ~prior&new&~prev,~prior&prev&~new),1),rescue,harm),1).cpu())
        names=["shuffled","fixed0","fixed1","fixed2","fixed3"]
        fields=["miss","old_possible","new_possible","new_only","old_only"]
        fields.extend("fix_"+k for k in names)
        fields.extend("harm_"+k for k in names)
        diagnostics[scene]=dict(zip(fields,torch.cat(details).sum(0).tolist(),strict=True))
        result={}
        for k,parts in totals.items():
            err,rx,hits,fix,harm,up,down=torch.cat(parts).double().sum(0).tolist()
            result[k]=dict(agree=int(hits),nmse_x=err/300,mse_rx=rx/300,
                recovered_agreement=int(fix),lost_agreement=int(harm),
                fix_prior=int(up),harm_prior=int(down))
        for k in keys:
            views[k][scene]=dict(raw=result["raw"],anchor=result["anchor"],prior=result["prior"],full=result[k])
        print("HELD_DIRECTIONS",side,keys[0],scene,flush=True)
    guard.end_reader(ref)
    for k in keys:
        b.save(folder/k/"ablation.json",dict(n=300,views=views[k],metric="held source U agreement",
               ablation="anchor is TC1 and prior is SFD11"))
    b.save(folder/keys[0]/"receiver.json",diagnostics)


@torch.no_grad()
def evaluate(net,keys,y,ref,exact,side):
    z,d,p,size,weights=net.proposals(y)
    raw=decide(ref,exact(y),side)
    outputs=[]
    audit=[]
    for k in keys:
        rule=config(k)["rule"]
        out=select(rule,z,d,p,size,weights)
        if not out.isfinite().all():
            raise FloatingPointError("Invalid candidate")
        pred=decide(ref,exact(out),side)
        edit=(out-y).abs().square().mean(1).sqrt()/rms(y).flatten()
        ratio=((out-z).abs().square().mean(1).sqrt()/rms(z).flatten())
        outputs.append(np.asarray(torch.stack((raw,pred,edit),1).cpu().tolist(),dtype=np.float32))
        audit.append(torch.cat((ratio[:,None],p[:,None],weights),1))
    return outputs,audit


def stats(values):
    value=torch.cat(values)
    ratio,p=value[:,:2].unbind(1)
    w=value[:,2:]
    return dict(n=len(ratio),active=int((ratio>1.e-6).sum()),above=int((ratio>.012).sum()),
                median=float(ratio.median()),p95=float(torch.quantile(ratio,.95)),probability=float(p.mean()),
                preference=w.double().sum(0).tolist(),dominant=w.argmax(1).bincount(minlength=K).tolist())


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return smoke(side)
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Not an owner")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
               evaluator=evaluate,summarize=stats,held_evaluator=held_group)
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
