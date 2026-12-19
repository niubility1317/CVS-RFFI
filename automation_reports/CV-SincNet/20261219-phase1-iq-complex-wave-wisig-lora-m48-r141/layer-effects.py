"""No fitting. Four-component attribution of frozen PAMF prediction margins on held U with an independent second noise draw."""
import json,sys
import numpy as np
import torch
from torch.nn import functional as F
import complex_wave_run as r
import complex_wave as m
from fit import policy,load
b=r.b

@torch.no_grad()
def evaluate(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,"U_s")[0][ids])
    clean=clean/m.rms(clean)
    models={}
    for k in m.ARMS[::4]:
        root=b.RUNS/r.RUN/side/k
        meta=b.read(root/"frozen.json")
        assert all(meta[field]==v for field,v in r.metadata(side,k).items())
        obj=load(root/"final.pt",m.Recovery(k,b.N[side])).eval().requires_grad_(False)
        if k==m.ARMS[0]:
            base=obj.parent
        else:
            old=base.state_dict()
            cur=obj.parent.state_dict()
            assert old.keys()==cur.keys() and all(torch.equal(old[q],cur[q]) for q in cur)
        models[k]=obj.editor.cuda()
    base.cuda()
    ref,exact,project=b.get_reader(side)
    guard=r.FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    view=b.VIEWS[1:][index]
    data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode="r",allow_pickle=False)
    assert data.shape==(300,2 if side=="wisig" else 4,b.N[side])
    rng=torch.Generator(device="cuda").manual_seed(2026123690+index)
    from math import comb
    from fingerprint_preserve import SEQ,PA,TF,RESPONSE
    names=("sequence","pa","tf","response")
    layers=[SEQ,PA,TF,RESPONSE]
    mask=torch.tensor([[(i>>j)&1 for j in range(4)] for i in range(16)],device="cuda",dtype=torch.float32)
    # Every order of inserting the four measured feature differences has equal weight.
    weights=torch.zeros(16,4)
    for i in range(16):
        for j in range(4):
            if not (i>>j)&1:
                w=1./(4*comb(3,i.bit_count()))
                weights[i,j]-=w
                weights[i+(1<<j),j]+=w
    weights=weights.cuda()
    store={key:[] for key in m.ARMS}
    def block(t):
        return t[2][:,:,layers,:]
    def compare(left,right,clean,target,amount):
        ref=block(clean)
        before,after=block(left),block(right)
        diff=(after-before).mean(1)
        joined=left[1][:,None]+torch.einsum('ij,bjd->bid',mask,diff)
        # Reconstruct both actual inference endpoints, including six-segment averaging.
        out=reader.r.classify_features(joined.flatten(0,1)).unflatten(0,(len(joined),16))
        err=(out[:,15]-right[0]).abs().amax(1)
        assert torch.allclose(joined[:,15],right[1],atol=2e-5,rtol=1e-5), (joined[:,15]-right[1]).abs().max().item()
        assert torch.allclose(out[:,0],left[0],atol=2e-4,rtol=1e-5)
        assert err.max()<2e-4,err.max().item()
        gap=r.margin(out.flatten(0,1),target.repeat_interleave(16)).view(len(out),16)
        phi=gap@weights
        change=gap[:,15]-gap[:,0]
        assert torch.allclose(phi.sum(1),change,atol=3.e-5,rtol=1.e-5)
        agree=out.argmax(-1)==target[:,None]
        initial=left[0].argmax(1)==target
        final=right[0].argmax(1)==target
        fix=(~initial)&final
        harm=initial&(~final)
        narrower=change<0
        improved=(F.cosine_similarity(ref,after,dim=-1)-F.cosine_similarity(ref,before,dim=-1)).mean(1)
        strict=(improved>1.e-6)
        values=[initial,final,fix,harm,change,err,amount,
                (agree[:,15]!=final)|(agree[:,0]!=initial),narrower]
        for j in range(4):
            bit=1<<j
            values.extend((improved[:,j],strict[:,j],strict[:,j]&narrower,strict[:,j]&harm,
                           phi[:,j],phi[:,j].abs(),(phi[:,j]<0)&strict[:,j],phi[:,j]*fix,phi[:,j]*harm,
                           (~initial)&agree[:,bit],initial&~agree[:,bit],
                           (~initial)&agree[:,15-bit],initial&~agree[:,15-bit],
                           harm&agree[:,15-bit],fix&~agree[:,15-bit]))
        return torch.stack(values,1)
    for start in range(0,300,16):
        sl=slice(start,start+16)
        x=clean[sl]
        y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
        twin=s+m.rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
        both=torch.cat((y,twin))
        a=base(both)
        teacher=reader(exact(torch.cat((x,x))))
        target=teacher[0].argmax(1)
        prior=reader(exact(a))
        for lead,net in models.items():
            edits,ctrl,*_=net(both,a)
            total=edits.sum(1)
            amount=m.fraction(ctrl)
            waves=[a+edits[:,0],a+edits[:,1],a+total,a+amount[:,None]*total]
            for key,wave in zip(m.group(lead),waves,strict=True):
                right=reader(exact(wave))
                score=compare(prior,right,teacher,target,amount)
                store[key].append(torch.stack(score.chunk(2)).cpu())
    reader.close()
    guard.end_reader(ref)
    rows=[]
    header=['prior','restored','fix','harm','gap_sum','error_sum','controller_sum','mismatch','narrower']
    for name in names:
        header.extend(name+'_'+suffix for suffix in ('cosine_sum','closer','closer_gap_down','closer_harm','phi_sum','abs_sum','closer_negative','fix_phi_sum','harm_phi_sum','only_fix','only_harm','without_fix','without_harm','spared','forfeit'))
    for key,parts in store.items():
        t=torch.cat(parts,1)
        assert t.shape==(2,300,len(header)) and torch.isfinite(t).all()
        for draw,v in zip(("original","redraw"),t,strict=True):
            row=dict(side=side,key=key,scene=view,draw=draw,n=len(v),max_error=float(v[:,5].max()))
            row.update({name:float(z) if name.endswith('_sum') else int(z) for name,z in zip(header,v.double().sum(0),strict=True)})
            assert row['restored']-row['prior']==row['fix']-row['harm']
            rows.append(row)
    print(json.dumps(rows,allow_nan=False))

if __name__=="__main__":
    policy()
    evaluate(sys.argv[1],int(sys.argv[2]))
