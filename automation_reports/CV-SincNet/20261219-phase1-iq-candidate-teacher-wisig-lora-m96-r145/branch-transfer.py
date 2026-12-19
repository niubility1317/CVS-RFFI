"""Held source only. Frozen feature geometry with matched and mismatched packet, candidate and noise controls."""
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
    observations=[]
    for scene,view in enumerate(b.VIEWS[1:]):
        data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
        assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
        rng=torch.Generator(device='cuda').manual_seed(2026123690+scene)
        for j in range(0,300,16):
            sl=slice(j,j+16)
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            obs=torch.cat((y,twin))
            teacher,origin=read(clean[sl])
            teacher=teacher.repeat(2,1)
            label=teacher.argmax(1)
            a=model.parent.parent(obs)
            waves=model.parent.editor.synthesis(obs,a)[0]
            assert torch.equal(waves[:,0],obs)
            inputs=model.encode(a,waves)
            student=model.editor[1](inputs)
            all_waves=torch.cat((a[:,None],waves),1)
            z,feat=read(all_waves.flatten(0,1))
            z=z.view(len(a),4,-1)
            feat=feat.reshape(len(a),4,4,160)
            correct=z.argmax(-1)==label[:,None]
            change=correct[:,1:].float()-correct[:,:1].float()
            def keep(t):
                return torch.stack(t.chunk(2),1).cpu().double()
            observations.append((keep(feat),keep(student["features"]),keep(change),origin.cpu().double()))
    reader.close()
    guard.end_reader(ref)
    teacher,estimate,result,clean=tuple(torch.cat(v) for v in zip(*observations,strict=True))
    assert teacher.shape==estimate.shape==(1800,2,4,4,160)
    assert result.shape==(1800,2,3) and clean.shape==(1800,4,160)
    assert all(torch.isfinite(t).all() for t in (teacher,estimate,clean))
    # Rotate distinct physical packets within each scene. Keep draw, endpoint and layer fixed.
    def rotate(t):
        return t.reshape(6,300,*t.shape[1:]).roll(137,1).reshape_as(t)
    def inner(u,v):
        return (u*v).sum(-1)
    def cosine(u,v):
        return torch.nn.functional.cosine_similarity(u,v,dim=-1,eps=1e-10)
    def ratio(a,b):
        return float(a.norm()/b.norm())
    def cor(a,b):
        return float(cosine((a-a.mean()).flatten(),(b-b.mean()).flatten()))
    def avg(t):
        return float(t.mean())
    rows=[]
    for branch,name in enumerate(('seq','tf','pa','response','joint')):
        def layer(t):
            if branch<4:return t[...,branch,:]
            return t.flatten(-2)*.5
        t,e,ref=map(layer,(teacher,estimate,clean))
        for c,action in enumerate(('literal','native','detail'),start=1):
            teacher_arm,student_arm=t[:,:,c],e[:,:,c]
            a=teacher_arm-t[:,:,0]
            student_delta=student_arm-e[:,:,0]
            h=result[:,:,c-1]
            flips=h!=0
            actual=inner(a,ref[:,None])
            predicted=inner(student_delta,ref[:,None])
            cross=inner(a,t.flip(1).mean(2))
            cross_pred=inner(student_delta,e.flip(1).mean(2))
            da,db=a[:,0]-a[:,1],student_delta[:,0]-student_delta[:,1]
            rows.append(dict(side=side,generator=m.generator(key),layer=name,action=action,n=h.numel(),
                fix=int((h>0).sum()),harm=int((h<0).sum()),
                endpoint=avg(inner(teacher_arm,student_arm)),
                mismatched=avg(inner(rotate(teacher_arm),student_arm)),
                teacher_pair=avg(inner(teacher_arm,rotate(teacher_arm))),
                teacher_edit_rms=avg(inner(a,a))**.5,
                transfer_ratio=ratio(student_delta,a),transfer_cos=avg(cosine(a,student_delta)),
                transfer_flip=avg(cosine(a,student_delta)[flips]),
                rotated_cos=avg(cosine(rotate(a),student_delta)),
                noise_ratio=ratio(db,da),noise_cos=avg(cosine(da,db)),
                change_corr=cor(predicted,actual),noise_corr=cor(predicted[:,0]-predicted[:,1],actual[:,0]-actual[:,1]),
                clean_auc=auc(actual,h),distilled_auc=auc(predicted,h),
                twin_auc=auc(cross,h),twin_student_auc=auc(cross_pred,h)))
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
