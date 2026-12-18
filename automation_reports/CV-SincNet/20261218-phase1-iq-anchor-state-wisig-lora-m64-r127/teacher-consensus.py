"""Single-held-receiver replay using the frozen measured bank. No query or TX truth."""
import json,sys,os
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,sys.argv[1])
import torch
import anchor_state_run as run
m=run.m
torch.set_num_threads(2)
torch.set_grad_enabled(False)
rows=[]
for side in ('lora','wisig'):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    data,counts=run.old.bank(side)
    x,obs,info,stable,ref,classes,pred=data
    ids,rx,code,scene=info.unbind(1)
    n=len(x)
    i=torch.arange(n)
    hit=obs[:,:,0].bool()
    reference=hit[i,ref]
    delta=hit.float()-reference.float()[:,None]
    order=run.old.order(info,torch.Generator().manual_seed(333))
    left=order[:,:72].flatten()
    right=order[:,72:144].flatten()
    assert torch.equal(info[left]+torch.tensor([0,0,18,0]),info[right])
    mate=i.clone()
    mate[left]=right
    mate[right]=left
    import torch.nn.functional as F
    labels=pred[i,ref]
    for mode,sel in [('time',[0,*m.prior.TIME]),('all',list(range(m.N)))]:
        active=torch.zeros(m.N,dtype=torch.bool)
        active[sel]=True
        eligible=active[None].expand(n,-1).clone()
        eligible[i,ref]=True
        available=eligible[:,:,None]
        groups=F.one_hot(pred,run.b.CLASSES[side]).float()
        vote=(groups*available).sum(1)
        def decide(scores):
            # A tie or no matching class preserves the reference.
            value=scores.gather(1,pred).masked_fill(~eligible,-1.)
            top,best=value.max(1)
            return torch.where(top>value[i,ref],best,ref)
        # The other 34 noisy realizations never contain the current pair or clean.
        ids_index=ids.unique(return_inverse=True)[1]
        same=torch.zeros(600,vote.size(1))
        one=F.one_hot(labels,vote.size(1)).float()
        same.index_add_(0,ids_index,one*(scene>=0)[:,None])
        other=same[ids_index]-one-one[mate]
        assert torch.all(other[scene>=0].sum(1)==34)
        choices=dict(local=decide(vote),mate=decide(one[mate]),mate_votes=decide(vote[mate]),
                     other=decide(other),target=decide(F.one_hot(classes,vote.size(1)).float()))
        for v in (2,5,6):
            scope=scene>=0 if v==6 else scene==v
            for name,choice in choices.items():
                flip=labels!=pred[i,choice]
                gain=scope&hit[i,choice]&~reference
                harm=scope&~hit[i,choice]&reference
                neutral=scope&flip&~hit[i,choice]&~reference
                assert int(gain.sum()+harm.sum()+neutral.sum())==int((flip&scope).sum())
                useful=scope&~reference&(hit&eligible).any(1)
                under=scope&reference&(~hit&eligible).any(1)
                a=scope&(code<18)
                rows.append(dict(side=side,scope=mode,scene=v,signal=name,n=int(scope.sum()),
                                 fix=int(gain.sum()),harm=int(harm.sum()),net=int(gain.sum()-harm.sum()),
                                 neutral=int(neutral.sum()),possible=int(useful.sum()),vulnerable=int(under.sum()),
                                 packets=int(ids[useful].unique().numel()),matched=int(a.sum()),
                                 redraw_change=int((a&(labels!=labels[mate])).sum()),
                                 redraw_status=int((a&(reference!=reference[mate])).sum())))
print(json.dumps(rows))
