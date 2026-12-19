"""Source-only discrimination of corrections versus damage, fixed weights."""
import json,sys
import torch
import numpy as np
from fit import policy,load
import contrast_geometry_run as r
import contrast_geometry as m
from detail_residual import rms
from fingerprint_preserve import margin
b=r.b


def auc(x,y):
    # Tie-aware probability of one recovery scoring higher than one harmful change.
    pos=x[y==1].double()
    neg=x[y==-1].double()
    if len(pos)==0 or len(neg)==0:return None
    return float(((pos[:,None]>neg).double()+.5*(pos[:,None]==neg).double()).mean())


@torch.no_grad()
def probe(side,index):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    key=m.ARMS[index*8]
    p=b.RUNS/r.RUN/side/key
    meta=b.read(p/'frozen.json')
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    model=load(p/'final.pt',m.Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,'U_s')[0][ids])
    clean=clean/rms(clean)
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    def read(w):
        out=[]
        for batch in w.split(64 if side=="lora" else 256):
            z,_,f,*_=reader(exact(batch))
            out.append((z,torch.nn.functional.normalize(f[:,:,[r.SEQ,r.TF,r.PA,r.RESPONSE]],dim=-1)))
        return tuple(torch.cat(v) for v in zip(*out,strict=True))
    def swap(t):
        return torch.cat(t.chunk(2)[::-1])
    diagnostics=[]
    records={k:[] for k in m.group(key)}
    rankings={k:[] for k in m.group(key)}
    rows=[]
    for scene,view in enumerate([*b.VIEWS[1:],"clean"]):
        if view!="clean":
            data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
            assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
        rng=torch.Generator(device='cuda').manual_seed(2026123690+scene)
        for j in range(0,300,16):
            sl=slice(j,j+16)
            if view=="clean":
                y=clean[sl]
                twin=y+.01*rms(y)*torch.randn(y.shape,dtype=y.dtype,device=y.device,generator=rng)
            else:
                y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
                twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            obs=torch.cat((y,twin))
            tc,rc=read(clean[sl])
            teacher=tc.repeat(2,1)
            original_ref=rc.repeat(2,1,1,1)
            label=teacher.argmax(1)
            a=model.parent.parent(obs)
            waves=model.parent.editor.synthesis(obs,a)[0]
            assert torch.equal(waves[:,0],obs)
            inputs=model.encode(a,waves)
            student=model.editor(inputs)
            values=m.decision_values(student,key)
            all_waves=torch.cat((a[:,None],waves),1)
            z,feat=read(all_waves.flatten(0,1))
            z=z.view(len(a),4,-1)
            feat=feat.reshape(len(a),4,-1,4,160)
            similarity=(student["features"]*feat).sum(-1).mean((1,2))
            margin=z.topk(2,dim=-1).values
            gap=((margin[:,:,0]-margin[:,:,1])*.25).tanh()
            ref_sim=(student["reference"]*original_ref).sum(-1)[:,:,m.config(key)["layers"]].mean((1,2))
            target=z.argmax(-1)
            hits=target==label[:,None]
            initial,raw=hits[:,0],hits[:,1]
            hard=hits[:,1:].float()-initial[:,None].float()
            support=swap(z.softmax(-1).mean(1)).gather(1,target)
            alternative=support[:,1:]-support[:,:1]
            available=hits[:,1:].any(1)&~initial
            soft=r.support(z,label[:,None])
            achieved=.5*(hard+soft[:,1:]-soft[:,:1])
            if view!="clean":
                def paired(t):
                    return torch.stack(t.chunk(2),1).cpu()
                diagnostics.append(tuple(map(paired,(feat.float(),student["features"],original_ref,
                                                     student["reference"],hard))))
            grid=torch.arange(len(a),device=a.device)
            for i,k in enumerate(m.group(key)):
                act=m.select(k,values)
                hit=hits[grid,act]
                swapped=hits[grid,swap(act)]
                pred=values[:,:,i]
                effect=achieved-swap(achieved)
                informative=effect.abs()>.02
                ordered=effect*(pred-swap(pred))>0
                cols=dict(prior=initial,raw=raw,restored=hit,fix=hit&~initial,harm=initial&~hit,
                    raw_opportunity=~initial&raw,raw_saved=hit&~initial&raw,
                    sacrificed=initial&~raw&~hit,both_fix=hit&~initial&~raw,both_harm=~hit&initial&raw,
                    available=available,retained=available&hit,no_change=act==0,literal=act==1,
                    native=act==2,detail=act==3,switch=act!=swap(act),swap_hit=swapped,
                    won_swap=hit&~swapped,lost_swap=~hit&swapped,
                    useful=informative.sum(1),ordered=(ordered&informative).sum(1),
                    clean_vote=student["clean"]>=0,clean_sum=student["clean"].sigmoid(),
                    seq_sum=similarity[:,0],reference_sum=ref_sim,
                    change_sum=((all_waves[grid,act]-a)/rms(a)).abs().square().mean(1).sqrt())
                records[k].append(torch.stack(torch.stack(tuple(cols.values()),1).chunk(2)).cpu())
                if view!="clean":
                    truth=(gap[:,1:]-gap[:,:1])
                    rankings[k].append(torch.stack((pred,hard,achieved,alternative,truth),2).cpu())
        for k in m.group(key):
            t=torch.cat(records[k],1)
            records[k]=[]
            assert t.shape==(2,300,len(cols)) and torch.isfinite(t).all()
            for draw,v in zip(("original","redraw"),t,strict=True):
                row=dict(part="held",side=side,key=k,scene=view,draw=draw,n=len(v))
                row.update({f:float(z0) if f.endswith('_sum') else int(z0) for f,z0 in zip(cols,v.double().sum(0),strict=True)})
                assert row['prior']+row['fix']-row['harm']==row['restored']
                assert row['retained']==row['fix']==row['raw_saved']+row['both_fix']
                assert row['harm']==row['sacrificed']+row['both_harm']
                rows.append(row)
    reader.close()
    guard.end_reader(ref)
    def corr(t,y):
        x=t.double()-t.double().mean()
        v=y.double()-y.double().mean()
        return float((x*v).sum()/(x.norm()*v.norm())) if x.norm()>0 and v.norm()>0 else None
    for k,parts in rankings.items():
        t=torch.cat(parts)
        assert t.shape==(3600,3,5) and torch.isfinite(t).all()
        for j,branch in enumerate(('literal','native','detail')):
            score,change,effect,alternative,gap=t[:,j].unbind(1)
            fix=change==1
            hurt=change==-1
            pos=score>0
            rows.append(dict(part="ranking",side=side,key=k,branch=branch,n=len(t),fix=int(fix.sum()),harm=int(hurt.sum()),
                active=int(pos.sum()),fix_kept=int((fix&pos).sum()),harm_kept=int((hurt&pos).sum()),
                auc=auc(score,change),other_auc=auc(alternative,change),gap_auc=auc(gap,change),
                gain_corr=corr(score,effect),other_corr=corr(score,alternative),gap_corr=corr(score,gap),
                mean=float(score.mean()),mean_fix=float(score[fix].mean()) if fix.any() else None,
                mean_harm=float(score[hurt].mean()) if hurt.any() else None))
    # Crossed substitutions isolate clean-reference error from displacement error.
    t,e,ref,est,h=(torch.cat(values).double() for values in zip(*diagnostics,strict=True))
    assert t.shape==e.shape==(1800,2,4,6 if side=="lora" else 1,4,160)
    assert ref.shape==est.shape==t[:,:,0].shape
    assert all(x.isfinite().all() for x in (t,e,ref,est,h))
    def cos(a,b):
        return torch.nn.functional.cosine_similarity(a.flatten(2),b.flatten(2),dim=-1,eps=1.e-10)
    def dot(a,b):
        return (a*b).sum(-1).mean((-1,-2))
    def mean(a):
        return float(a.mean())
    tests=[("seq",[0]),("tf",[1]),("pa",[2]),("response",[3]),
           ("seq_pa",[0,2]),("joint",[0,1,2,3])]
    # Unsupervised branch heads are excluded, never treated as observations.
    trained=m.config(key)["layers"]
    for action,branch in enumerate(("literal","native","detail"),start=1):
        dh=h[:,:,action-1]
        for name,layers in tests:
            if not set(layers).issubset(trained):
                continue
            for segment in ([-1]+list(range(6)) if side=="lora" else [-1]):
                sl=slice(None) if segment==-1 else slice(segment,segment+1)
                teacher=t[:,:,action,sl][:,:,:,layers]
                student=e[:,:,action,sl][:,:,:,layers]
                a=teacher-t[:,:,0,sl][:,:,:,layers]
                c=student-e[:,:,0,sl][:,:,:,layers]
                u=ref[:,:,sl][:,:,:,layers]
                v=est[:,:,sl][:,:,:,layers]
                tt,ts,st,ss=dot(a,u),dot(a,v),dot(c,u),dot(c,v)
                nv=cos((a[:,0]-a[:,1])[:,None],(c[:,0]-c[:,1])[:,None])
                rows.append(dict(part="layers",side=side,key=key,action=branch,layer=name,
                    segment=segment,n=dh.numel(),fix=int((dh==1).sum()),harm=int((dh==-1).sum()),
                    endpoint=mean(dot(teacher,student)),reference=mean(dot(u,v)),
                    reference_wrong=mean(dot(u.reshape(6,300,*u.shape[1:]).roll(137,1).reshape_as(u),v)),
                    delta_cos=mean(cos(a,c)),noise_cos=mean(nv),delta_scale=float(c.norm()/a.norm()),
                    actual_actual=auc(tt,dh),actual_student=auc(ts,dh),student_actual=auc(st,dh),
                    student_student=auc(ss,dh),delta_corr=corr(tt,st),ref_corr=corr(tt,ts),both_corr=corr(tt,ss),
                    noise_corr=corr(tt[:,0]-tt[:,1],ss[:,0]-ss[:,1])))
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
