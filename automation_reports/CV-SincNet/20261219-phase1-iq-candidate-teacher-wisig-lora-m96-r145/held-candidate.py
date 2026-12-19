"""Source-only discrimination of corrections versus damage, fixed weights."""
import json,sys
import torch
import numpy as np
from fit import policy,load
import candidate_teacher_run as r
import candidate_teacher as m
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
            out.append((z,torch.nn.functional.normalize(f[:,:,[r.SEQ,r.TF,r.PA,r.RESPONSE]].mean(1),dim=-1)))
        return tuple(torch.cat(v) for v in zip(*out,strict=True))
    def swap(t):
        return torch.cat(t.chunk(2)[::-1])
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
            teacher=read(clean[sl])[0].repeat(2,1)
            label=teacher.argmax(1)
            a=model.parent.parent(obs)
            waves=model.parent.editor.synthesis(obs,a)[0]
            assert torch.equal(waves[:,0],obs)
            inputs=model.encode(a,waves)
            basic,student=[f(inputs) for f in model.editor]
            values=m.decision_values(basic,student)
            all_waves=torch.cat((a[:,None],waves),1)
            z,feat=read(all_waves.flatten(0,1))
            z=z.view(len(a),4,-1)
            feat=feat.reshape(len(a),4,4,160)
            similarity=(student["features"]*feat).sum(-1).mean(1)
            margin=z.topk(2,dim=-1).values
            gap=((margin[:,:,0]-margin[:,:,1])*.25).tanh()
            est=student["margin"]
            target=z.argmax(-1)
            hits=target==label[:,None]
            initial,raw=hits[:,0],hits[:,1]
            hard=hits[:,1:].float()-initial[:,None].float()
            support=swap(z.softmax(-1).mean(1)).gather(1,target)
            alternative=support[:,1:]-support[:,:1]
            available=hits[:,1:].any(1)&~initial
            soft=r.support(z,label[:,None])
            achieved=.5*(hard+soft[:,1:]-soft[:,:1])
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
                    seq_sum=similarity[:,0],tf_sum=similarity[:,1],pa_sum=similarity[:,2],
                    response_sum=similarity[:,3],gap_error_sum=(gap-est).abs().mean(1),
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
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
