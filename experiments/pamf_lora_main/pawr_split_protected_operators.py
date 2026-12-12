"""Estimate complex corrections subject to clean-response constraints, then test branch cooperation."""
import argparse
from pathlib import Path
import time

import torch

from . import pawr_split_conditional_response as r

s,u,f,j,q,weak,rms = r.s,r.u,r.f,r.j,r.q,r.weak,r.rms
SEED=2026122073
TAG="PAWR_PROTECTED_OPERATORS"
PARENT="20261212-phase1-pawr-conditional-response-lora-wisig-s2026122053-r01"
COMMIT="e163ddb554762bd9d0735a29c5dbc28cd595fc12"
STANDALONE=("unconstrained","soft","null","radial")
FORMS=("unconstrained","soft","null","radial","supported","bare_soft","bare_supported","no_support_weight")
PRIMARY="supported"


def constrained(gram,reference):
    """Constrain the update's empirical clean cross-response in each complex mode."""
    a=gram[:,:-1,:-1]
    rhs=gram[:,:-1,-1:]
    d=a.diagonal(dim1=1,dim2=2).real
    system=a+torch.diag_embed(.045*d+.002*d.mean(0,keepdim=True)+1e-8)
    # Column zero is the aligned endpoint. Last column is (clean - endpoint).
    cross=reference[:,:-1,:1]+reference[:,:-1,-1:]
    free,v=torch.linalg.solve(system,torch.cat((rhs,cross),2)).split(1,2)
    denom=(cross.mH@v).real
    shift=v*((cross.mH@free)/denom.clamp_min(1e-16))
    shift=torch.where(denom>1e-16,shift,torch.zeros_like(shift))
    bank=torch.cat((free,free-.5*shift,free-shift),2)
    leakage=(cross.mH@bank).abs().sum((0,1))
    if not bool(bank.isfinite().all()) or leakage[-1]>1e-6+leakage[0]*1e-5:
        raise ValueError("Unstable constrained response")
    return bank.to(torch.complex64),leakage.tolist()


@torch.no_grad()
def fit(project,side,bank,rows,stack,operators,batch):
    basis=operators[0]
    x=bank["clean"][rows.tolist()]
    if len(x)!=1800:
        raise ValueError("Wrong IQ waveform split")
    sums={k:[0.,0.] for k in u.BRANCHES}
    first=q.prior.prev.source_views(project,side,bank,rows)
    second=f.replicate(project,side,bank,rows)
    for view,(y,z) in enumerate(zip(first,second,strict=True)):
        if view==0:
            torch.testing.assert_close(y,x)
            torch.testing.assert_close(z,x)
        elif torch.equal(y,z):
            raise ValueError("Repeated channel draws must differ")
        for start in range(0,len(x),batch):
            clean=x[start:start+batch].cuda()
            t=weak.stages(*stack[:2],y[start:start+batch].cuda())[2]
            alt=weak.stages(*stack[:2],z[start:start+batch].cuda())[2] if view else None
            for k in u.BRANCHES:
                a=f.regression_samples(t,clean,k,basis)
                if view:
                    b=f.regression_samples(alt,clean,k,basis)
                    sums[k][0]+=.5*(f.moments(a)+f.moments(b))
                    sums[k][1]+=.5*f.moments(a-b)
                else:
                    sums[k][0]+=2.*f.moments(a)
        print(TAG+"_FIT",side,view,len(x),flush=True)
    models,stats={},{}
    for key,(ref,paired) in sums.items():
        gram=ref+1.5*paired
        models[key],stats[key]=constrained(gram,ref)
        torch.testing.assert_close(models[key][:,:,0],f.fit_operator(gram),rtol=1e-4,atol=1e-5)
    return models,stats


def comparator(project,side):
    root=project/"runs"/PARENT
    if (root/"CODE_COMMIT").read_text().strip()!=COMMIT:
        raise ValueError("Unexpected parent release")
    state=torch.load(root/side/"conditional.pt",map_location="cpu",weights_only=True)
    if (state["side"],state["seed"],state["parent"],tuple(state["actions"]))!=(side,r.SEED,r.PARENT,r.ACTIONS):
        raise ValueError("Wrong paired reference model")
    return f.move_gate(state["models"],"cuda")


def corrections(t,basis,weights):
    fields=[]
    for key in u.BRANCHES:
        end,z,size,feat=f.inputs(t,key,basis)
        code=torch.einsum("btfc,fcr->btrf",feat,weights[key])
        raw=(f.inverse(code,key,basis)*size[:,:,None]).transpose(1,2).flatten(-2)
        power=end.abs().square()
        radial=end*((raw[:,1]*end.conj()).real/(power+.04*power.mean(-1,True)).clamp_min(1e-9))
        fields.append(torch.cat((raw,radial[:,None]),1))
    return torch.stack(fields,1)


def paired_fields(raw,pair,permit):
    energy=rms(raw)
    scale=r.DOSE*rms(pair)
    normalized=raw*(scale[...,None]/energy.clamp_min(1e-8))[...,None]
    phase_ok=((pair+normalized[:,:,3])*pair.conj()).real.amin(2)>=0.
    active=permit&(energy.amin(2)>1e-8)&phase_ok
    return normalized*active[...,None,None],active


def support(source,donor,weighted):
    """Fit agreement on one parity of the window and apply it to the opposite one."""
    aa,bb=map(u.window,(source,donor))
    if weighted:
        def relation(x,y):
            corr=u.correlation(x,y).real.clamp(-1.,1.)
            return .2*(1.+corr)
        odd=relation(aa[...,1::2],bb[...,1::2])
        even=relation(aa[...,::2],bb[...,::2])
        mask=torch.arange(aa.shape[-1],device=aa.device).remainder(2)==0
        weight=torch.where(mask,odd[...,None],even[...,None])
    else:
        weight=.2
    altered=(bb*weight).flatten(1)
    gain=rms(source)/rms(source+altered).clamp_min(1e-8)
    return source*gain[:,None],altered*gain[:,None]


@torch.no_grad()
def predict(y,stack,gate,parent,frame,previous,models,weights):
    data=r.grid(y,stack,gate,parent,frame,previous)
    ids,actions=r.decisions(data,models)
    idx=ids[:,-1]
    action=u.at(actions,idx)
    table=data["menu"]
    ref=u.at(data["pair"],idx)
    old=u.at(table,data["prior"])[:,1]
    paired=r.gather(table,idx,action)
    local=u.at(data["local"],idx)
    prior=local.sum(1)
    raw=corrections(data["t"],frame[0][0],weights)
    moves,valid=paired_fields(raw,data["pair"],data["allow"])
    use=valid.all(1)
    self_fields=u.at(moves,idx)*use[:,None,None]
    own=self_fields[:,1]
    other=s.transport(u.at(moves,1-idx)[:,1],u.at(data["pair"],1-idx),ref)*use[:,None]
    a,b=support(own,other,True)
    c,d=support(own,other,False)
    changes=torch.cat((self_fields,(a+b)[:,None],own[:,None],(a+b)[:,None],(c+d)[:,None]),1)
    if (rms(changes)-r.DOSE*rms(ref)[:,None]*use[:,None]).abs().amax()>6e-6:
        raise ValueError("Unequal new operator RMS")
    outputs=ref[:,None]+changes
    outputs[:,:5]+=prior[:,None]
    outputs[:,7]+=prior
    update=torch.stack((a,b),1)
    update=torch.where(idx[:,None,None]==0,update,update.flip(1))
    left,right=(local+update).unbind(1)
    joint=outputs[:,4]
    torch.testing.assert_close(joint,ref+left+right,atol=6e-6,rtol=2e-5)
    target=rms(u.window(joint-ref))
    def match(delta):
        z=u.window(delta)
        level=rms(z)
        absent=(level<1e-8)&(target>1e-7)
        matched=torch.where((level>=1e-8)[...,None],z*(target/level.clamp_min(1e-8))[...,None],0.)
        if (rms(matched)-target).abs().masked_fill(absent,0.).amax()>5e-6:
            raise ValueError("Unequal matched withdrawal RMS")
        return matched.flatten(1),absent.any(1)
    dm,md=match(left)
    gm,mg=match(right)
    solo=torch.stack([j.standalone(parent[2][j.PRIMARY],b,data["t"],data["h"],data["pair"]) for b in range(2)],1)
    whole=data["pair"]+moves[:,:,1]*use[:,None,None]+(solo*u.at(data["dose"],idx)[:,None,:,None]).flatten(-2)
    controls=torch.stack((ref+left,ref+right,ref+dm,ref+gm,ref+prior+update[:,0],ref+prior+update[:,1]),1)
    detail=torch.cat((old[:,None],paired[:,None],(ref+prior)[:,None],outputs,controls,whole),1)
    self_only=data["pair"][:,:,None]+moves
    if not bool(detail.isfinite().all() and self_only.isfinite().all()):
        raise ValueError("Nonfinite operator output")
    return data,idx,detail,self_only,use,valid,md|mg


def report(panes,side):
    base,idx,test,singles,use,valid,missing=(torch.stack(x) for x in zip(*panes,strict=True))
    d,g,timed,pawr,amp=base.unbind(2)
    native=d if side=="wisig" else g
    frozen,prior,local=test[:,:,:3].unbind(2)
    variants=dict(zip(FORMS,test[:,:,3:11].unbind(2),strict=True))
    left,right,dm,gm,dl,gl,solo_d,solo_g=test[:,:,11:].unbind(2)
    main=variants[PRIMARY]
    ref=torch.where(idx==0,d,timed)
    cmp=u.repeat.paired_counts
    def row(z):
        return dict(count=int(z.sum()),native=cmp(z,native),pawr=cmp(z,pawr),frozen=cmp(z,frozen),
                    amp=cmp(z,amp),prior=cmp(z,prior))
    arms={}
    for i,key in enumerate(u.BRANCHES):
        origin=d if not i else timed
        output=singles[:,:,i]
        peer=timed if not i else d
        vals={}
        for title,z in zip(STANDALONE,output.unbind(2),strict=True):
            vals[title]=dict(**row(z),change=cmp(z,origin),
                             unique=int((z&~origin&~peer).sum()),
                             lost=int((~z&origin&~peer).sum()))
        arms[key]=dict(origin=int(origin.sum()),writes=int(valid[:,:,i].sum()),variants=vals)
    selected=lambda z:torch.where(missing,main,z)
    return dict(rows=native.numel(),native=int(native.sum()),pawr=int(pawr.sum()),amp=int(amp.sum()),
        frozen=int(frozen.sum()),prior=int(prior.sum()),reference=int(ref.sum()),local=int(local.sum()),
        usage=torch.bincount(idx.flatten(),minlength=2).tolist(),writes=int(use.sum()),unmatched=int(missing.sum()),
        union=int((d|timed).sum()),soft_union=int(singles[:,:,:,1].any(2).sum()),
        expanded=int((singles.flatten(2).any(2)|d|timed).sum()),standalone=arms,
        variants={k:row(z) for k,z in variants.items()},
        cross=cmp(main,variants["soft"]),weight=cmp(main,variants["no_support_weight"]),
        protection=cmp(variants["soft"],variants["unconstrained"]),strict=cmp(variants["null"],variants["unconstrained"]),
        local_effect=cmp(main,variants["bare_supported"]),frame_effect=cmp(main,local),
        natural=[cmp(main,right),cmp(main,left)],matched=[cmp(main,selected(gm)),cmp(main,selected(dm))],
        whole=[cmp(main,solo_g),cmp(main,solo_d)],upgrade=[cmp(main,gl),cmp(main,dl)],
        exclusive=int((main&~ref&~dm&~gm&~missing).sum()))


@torch.no_grad()
def held(project,side,bank,rows,stack,gate,parent,frame,previous,models,weights,reader,control,batch,index):
    x=bank["clean"][rows.tolist()]
    teacher=torch.cat([reader(z.cuda()).argmax(1) for z in x.split(batch)])
    classes=q.dual.identity.CLASSES_PER_SIDE[side]
    panes=[]
    for view,signals in enumerate(u.repeat.fresh_views(project,side,bank,rows,index)):
        chunks=[]
        for a in range(0,len(rows),batch):
            y=signals[a:a+batch].cuda()
            data,idx,detail,arms,use,valid,missing=predict(y,stack,gate,parent,frame,previous,models,weights)
            baseline=q.compact.forward(*control,y)
            comparison=torch.cat((data["raw"],data["pair"][:,1:],baseline[:,None],data["old_amp"][:,None]),1)
            base=q.study.classified(reader,comparison,batch,classes).argmax(2)
            endpoints=base[:,(0,2)]
            independent=endpoints[:,:,None].expand(-1,2,len(STANDALONE)).clone()
            if bool(valid.any()):
                independent[valid]=q.study.classified(reader,arms[valid],batch,classes).argmax(2)
            chosen=u.at(endpoints,idx)
            scores=chosen[:,None].expand(-1,detail.shape[1]).clone()
            scores[:,0]=u.at(endpoints,data["prior"])
            scores[:,-2:]=endpoints
            active=(data["applied"]|data["allow"]).any(1)
            if bool(active.any()):
                scores[active]=q.study.classified(reader,detail[active],batch,classes).argmax(2)
            target=teacher[a:a+len(y),None]
            chunks.append(tuple(z.cpu() for z in (base==target,idx,scores==target,independent==target[:,:,None],
                                                 use,valid,missing)))
        panes.append(j.pack(chunks))
        print(TAG+"_HELD",side,index,view,len(rows),flush=True)
    return {k:report(v,side) for k,v in (("clean",panes[:1]),("suburban",panes[1:2]),
                                        ("urban",panes[2:]),("disturbed",panes[1:]))}


@torch.no_grad()
def run(project,side,out):
    started=time.perf_counter()
    stack,gates=u.study.load(project,side)
    gate=gates[2]
    torch.manual_seed(SEED)
    u.smoke(side,stack,gate)
    frame=s.parent_models(project,side)
    operators=frame[0]
    y=torch.randn(4,256 if side=="wisig" else 8192,dtype=torch.complex64,device="cuda")
    t=weak.stages(*stack[:2],y)[2]
    for key in u.BRANCHES:
        a=f.regression_samples(t,y,key,operators[0])
        h=f.moments(a)
        coefficients,_=constrained(h,h)
        torch.testing.assert_close(coefficients[:,:,0],f.fit_operator(h),rtol=1e-4,atol=1e-5)
    print(TAG+"_NO_QUERY_PASS",side,flush=True)
    bank,rows,_,_,_=weak.roles(project,side)
    groups=u.held_groups(project,side)
    batch=48 if side=="wisig" else 24
    weights,stats=fit(project,side,bank,rows,stack,operators,batch)
    q.compact.save(out/"protected.pt",dict(side=side,parent=PARENT,n=len(rows),weights=weights,seed=SEED))
    print(TAG+"_FROZEN",side,stats,flush=True)
    parent=f.load_parent(project,side)
    previous=r.load_actions(project,side)
    models=comparator(project,side)
    reader=q.dual.identity.reader(project,side)
    control=q.compact.teacher(project,side)
    panels=[]
    for cohort,items in zip(("1963","1993"),groups,strict=True):
        for i,(bank,rows,origin) in enumerate(items):
            result=held(project,side,bank,rows,stack,gate,parent,frame,previous,models,weights,reader,control,batch,i)
            panels.append(dict(cohort=cohort,origin=origin,results=result))
            q.dual.bench.write_json(out/f"{cohort}-group-{i}.json",panels[-1])
    q.dual.bench.write_json(out/"source-u.json",dict(side=side,parent=PARENT,train=1800,seed=SEED,primary=PRIMARY,
        leakage=stats,forms=FORMS,standalone=STANDALONE,hold=[450]*len(panels),panels=panels,
        elapsed_seconds=time.perf_counter()-started,claim="Exposed source U only. Clean response regularizer on IQ pairs."))
    print(TAG+"_U_COMPLETE",side,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("scan",))
    parser.add_argument("side",choices=("wisig","lora"))
    parser.add_argument("project",type=Path)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    out=args.run/args.side
    if any(out.glob("*.pt")) or any(out.glob("*.json")):
        raise FileExistsError("Existing protected response outputs")
    run(args.project,args.side,out)
