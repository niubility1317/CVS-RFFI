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
    storage={k:[] for k in m.ARMS}
    def swap(t):
        return torch.cat(t.chunk(2)[::-1])
    def read(wave):
        z,_,f,*_=reader(exact(wave))
        return z,F.normalize(f[:,:,SEQ],dim=-1)
    for j in range(0,300,16):
        sl=slice(j,j+16)
        y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
        twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
        observed=torch.cat((y,twin))
        clean,cf=read(torch.cat((x[sl],x[sl])))
        target=clean.argmax(1)
        a=base(observed)
        prior,pf=read(a)
        initial=prior.argmax(1)==target
        gap0=margin(prior,target)
        dist0=(1.-(pf*cf).sum(-1)).mean(1)
        for model in models:
            edits,features,*_=model.parent.editor.components(observed,a)
            scores=model.scores(features)
            _,changes,weights=m.propose(a,edits,scores)
            exchanged=swap(weights)
            other=edits[:,0,None]*exchanged[:,:,:1]+edits[:,1,None]*exchanged[:,:,1:]
            fixed=torch.cat((edits,edits.sum(1,keepdim=True)),1)
            stack=a[:,None]+torch.cat((fixed,changes,other),1)
            logits,feats=[torch.cat(t).unflatten(0,(len(a),19)) for t in zip(*(read(chunk) for chunk in
                          stack.flatten(0,1).split(64 if side=='lora' else 180)),strict=True)]
            hits=logits.argmax(-1)==target[:,None]
            possible=(~initial)&hits[:,:3].any(1)
            soft=r.support(logits[:,:3],target[:,None])-r.support(prior,target)[:,None]
            reward=.5*(soft+hits[:,:3].float()-initial[:,None].float())
            _,win,loss=scores.softmax(-1).unbind(-1)
            value=win-loss
            diff=reward-swap(reward)
            movement=value-swap(value)
            informative=diff.abs()>.02
            reversal=(((~initial[:,None])&hits[:,:3])&swap(initial[:,None]&~hits[:,:3]))
            for i,key in enumerate(m.group(model.key)):
                coeff=weights[:,i]
                final=hits[:,3+i]
                swapped=hits[:,11+i]
                seq=(1.-(feats[:,3+i]*cf).sum(-1)).mean(1)
                gap=margin(logits[:,3+i],target)-gap0
                picked=(coeff>0).any(1)
                level=((changes[:,i]/rms(a)).abs().square().mean(1)).sqrt()
                win_pair=diff*movement[:,i]>0
                cols=dict(prior=initial,restored=final,fix=final&~initial,harm=initial&~final,
                          opportunity=possible,retained=possible&final,novel=~possible&~initial&final,
                          active=picked,swap_hits=swapped,won_swap=final&~swapped,lost_swap=~final&swapped,
                          close_down=((dist0-seq)>1.e-6)&(gap<0),toward=(dist0-seq)>1.e-6,
                          informative=informative.sum(1),ordered=(informative&win_pair).sum(1),
                          reversed=reversal.sum(1),reverse_win=(reversal&win_pair).sum(1),
                          spec_sum=coeff[:,0],local_sum=coeff[:,1],shift_sum=(coeff-swap(coeff)).abs().mean(1),
                          rms_sum=level,margin_sum=gap,distance_sum=seq,prior_distance_sum=dist0,
                          score_sum=value[:,i].mean(1),reward_sum=reward.mean(1))
                storage[key].append(torch.stack(torch.stack(tuple(cols.values()),1).chunk(2)).cpu())
    reader.close()
    guard.end_reader(ref)
    rows=[]
    for key,parts in storage.items():
        t=torch.cat(parts,1)
        assert t.shape==(2,300,len(cols)) and torch.isfinite(t).all()
        for draw,part in zip(('original','redraw'),t,strict=True):
            row=dict(side=side,key=key,scene=view,draw=draw,n=len(part))
            row.update({k:float(v) if k.endswith('_sum') else int(v) for k,v in zip(cols,part.double().sum(0),strict=True)})
            assert row['restored']-row['prior']==row['fix']-row['harm']
            assert row['retained']+row['novel']==row['fix']
            rows.append(row)
    print(json.dumps(rows,allow_nan=False))

if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
