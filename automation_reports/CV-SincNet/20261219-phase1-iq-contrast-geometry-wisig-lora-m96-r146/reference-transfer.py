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
            out.append((z,f[:,:,[r.SEQ,r.TF,r.PA,r.RESPONSE]]))
        return tuple(torch.cat(v) for v in zip(*out,strict=True))
    rows=[]
    records=[]
    for scene,view in enumerate(b.VIEWS[1:]):
        data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
        assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
        rng=torch.Generator(device='cuda').manual_seed(2026123690+scene)
        for j in range(0,300,16):
            sl=slice(j,j+16)
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            obs=torch.cat((y,twin))
            a=model.parent.parent(obs)
            waves=model.parent.editor.synthesis(obs,a)[0]
            student=model.editor(model.encode(a,waves))
            all_waves=torch.cat((a[:,None],waves),1)
            z,feat=read(all_waves.flatten(0,1))
            z=z.view(len(obs),4,-1)
            feat=feat.reshape(len(obs),4,-1,4,160)
            records.append(tuple(torch.stack(t.chunk(2),1).cpu() for t in
                (z,feat,student['features'],student['reference'])))
    z,teacher,student,pred=[torch.cat(t) for t in zip(*records,strict=True)]
    del records
    label,true=read(clean)
    y=label.argmax(1).cpu().repeat(6)
    true=true.cpu().repeat(6,1,1,1)
    pristine=[]
    for obs in clean.split(24):
        a=model.parent.parent(obs)
        waves=model.parent.editor.synthesis(obs,a)[0]
        pristine.append(model.editor(model.encode(a,waves))['reference'].cpu())
    pristine=torch.cat(pristine).repeat(6,1,1,1)
    reader.close()
    guard.end_reader(ref)
    hits=z.argmax(-1)==y[:,None,None]
    hard=hits[:,:,1:].float()-hits[:,:,:1].float()
    norm=lambda x:torch.nn.functional.normalize(x,dim=-1)
    def score(x,y):
        return (x.double()*y.double()).sum(-1).mean((-1,-2))
    def other(x):
        # Six aligned scene arrays. Exclude both draws of the scene being assessed.
        s=x.reshape(6,300,2,*x.shape[2:]).mean(2)
        return ((s.sum(0,keepdim=True)-s)/5.).reshape(1800,1,*x.shape[2:])
    assert teacher.shape==student.shape==(1800,2,4,6 if side=='lora' else 1,4,160)
    trained=m.config(key)['layers']
    for feature,idx in [('seq',[0]),('pa',[2]),('seq_pa',[0,2]),('joint',[0,1,2,3])]:
        if not set(idx).issubset(trained):continue
        p=pred[:,:,:,idx]
        clean_true=true[:,None,:,idx]
        refs=dict(actual=norm(clean_true),current=p,swap=p.flip(1),cross_scene=norm(other(p)),
                  clean_input=pristine[:,None,:,idx],
                  wrong=p.reshape(6,300,2,*p.shape[2:]).roll(137,1).reshape_as(p))
        for j,action in enumerate(('literal','native','detail'),1):
            event=hard[:,:,j-1]
            raw_t=teacher[:,:,j,:][:,:,:,idx]
            raw_a=teacher[:,:,0,:][:,:,:,idx]
            raw_s=student[:,:,j,:][:,:,:,idx]
            raw_b=student[:,:,0,:][:,:,:,idx]
            dt=norm(raw_t)-norm(raw_a)
            ds=raw_s-raw_b
            metrics={}
            for q,u in refs.items():
                metrics['teacher_'+q]=auc(score(dt,u),event)
                metrics['student_'+q]=auc(score(ds,u),event)
            # Previous R145 used normalized segment MEANS, before subtraction.
            def pooled(c,a,v):
                return auc(score(norm(c.mean(2,True))-norm(a.mean(2,True)),norm(v.mean(2,True))),event)
            ideal=score(dt,refs['actual'])
            error=score(dt,p-refs['actual'])
            def signed(x):
                return float((x[event!=0]*event[event!=0]).mean())
            base=score(dt,norm(raw_a))
            proposal=score(dt,norm(raw_t))
            rows.append(dict(side=side,key=key,action=action,layer=feature,
                fix=int((event>0).sum()),harm=int((event<0).sum()),
                teacher_pooled=pooled(raw_t,raw_a,clean_true),
                student_pooled=pooled(raw_s,raw_b,clean_true),
                pooled_both=pooled(raw_s,raw_b,p),**metrics,
                projected_error_rms=float(error[event!=0].square().mean().sqrt()),
                informative_rms=float(ideal[event!=0].square().mean().sqrt()),
                signed_ideal=signed(ideal),signed_error=signed(error),
                signed_observed=signed(ideal+error),
                prefer_anchor=float(((ideal+error)<0)[event!=0].double().mean()),
                near_zero=float(((proposal-base).abs()<1.e-6)[event!=0].double().mean())))
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
