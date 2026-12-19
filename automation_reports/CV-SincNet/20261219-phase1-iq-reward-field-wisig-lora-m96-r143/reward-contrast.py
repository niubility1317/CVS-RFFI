"""Two noise realizations on disjoint source U packets. No adaptation, no test labels."""
import sys,json
import numpy as np
import torch
from torch.nn import functional as F
import reward_field_run as r
import reward_field as m
from fit import policy,load
from fingerprint_preserve import FrozenReadout,SEQ,margin
from detail_residual import rms
b=r.b


@torch.no_grad()
def probe(side,index):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    x=b.tensor(b.roles(side,'U_s')[0][ids])
    x=x/rms(x)
    models=[]
    for lead in m.ARMS[::8]:
        p=b.RUNS/r.RUN/side/lead
        meta=b.read(p/'frozen.json')
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        model=load(p/'final.pt',m.Recovery(lead,b.N[side])).eval().requires_grad_(False)
        if not models:
            base=model.parent.parent
        else:
            a,b0=base.state_dict(),model.parent.parent.state_dict()
            assert a.keys()==b0.keys() and all(torch.equal(a[k],b0[k]) for k in a)
        model.parent.parent=torch.nn.Identity()
        models.append(model.cuda())
    base.cuda()
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    view=b.VIEWS[index+1]
    data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
    assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
    rng=torch.Generator(device='cuda').manual_seed(2026123690+index)
    independent=torch.Generator(device='cuda').manual_seed(2026123790+index)
    storage={k:[] for k in m.ARMS}
    def read(wave):
        z,_,f,*_=reader(exact(wave))
        return z,F.normalize(f[:,:,SEQ],dim=-1)
    for j in range(0,300,16):
        sl=slice(j,j+16)
        y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
        twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
        observations=torch.cat((y,twin))
        # A reference from four completely separate noise draws, shared by the
        # two observations so that the difference only depends on their IQ.
        extra=torch.cat([s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=independent)
                         for _ in range(4)])
        teacher=read(x[sl])[0]
        label=teacher.argmax(1)
        anchor=base(observations)
        original=read(anchor)[0]
        extra_logits=read(base(extra))[0].unflatten(0,(4,len(y)))
        quiet=read(base(s))[0]
        reliability=.5*(r.support(extra_logits,label[None]).mean(0)+r.support(quiet,label))
        other=extra_logits.softmax(-1).mean(0)
        def both(t):
            return torch.cat((t,t))
        def difference(t):
            a,b=t.chunk(2)
            return a-b
        for model in models:
            edits,features,*_=model.parent.editor.components(observations,anchor)
            scores=model.scores(features)
            cand=anchor[:,None]+torch.cat((edits,edits.sum(1,keepdim=True)),1)
            acts=torch.cat([read(q)[0] for q in cand.flatten(0,1).split(64)]).reshape(len(anchor),3,-1)
            targets,*_=r.targets(original,acts,both(teacher),both(reliability),both(other))
            _,win,loss=scores.softmax(-1).unbind(-1)
            diff=difference(win-loss)
            changes=difference(targets)
            for i,key in enumerate(m.group(model.key)):
                tabs=[]
                for ii in (0,5,i):
                    pred=diff[:,i]
                    target=changes[:,ii]
                    mask=target.abs()>.02
                    scores0=torch.stack((mask,(target*pred>0)&mask,target,target.square(),pred,
                              pred.square(),target*pred,(pred-target).square(),
                              mask&(target*pred==0),target.abs(),pred.abs(),
                              (pred-target).square()*mask,target.square()*mask),2)
                    tabs.append(scores0.double().sum(0).cpu())
                storage[key].append(torch.stack(tabs))
    reader.close()
    guard.end_reader(ref)
    rows=[]
    for key,tensors in storage.items():
        t=torch.stack(tensors).sum(0)
        assert t.shape==(3,3,13) and torch.isfinite(t).all()
        for target,terms in zip(('clean','consensus','own'),t,strict=True):
            for action,part in zip(('spectral','local','joint'),terms,strict=True):
                row=dict(side=side,scene=view,key=key,criterion=target,action=action,n=300)
                for k,v in zip(('useful','ordered','sum_y','square_y','sum_p','square_p','cross',
                                'squared_error','ties','abs_y','abs_p','masked_error','masked_zero'),part,strict=True):
                    row[k]=float(v)
                rows.append(row)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
