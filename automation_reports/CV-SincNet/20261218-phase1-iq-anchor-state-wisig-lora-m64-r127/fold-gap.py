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
diag=[]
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
    common=.5*(delta+delta[mate])
    diff=delta-common
    extra=~hit[:,:31].any(1)&hit[:,31:].any(1)
    before=hit[:,:31].any(1)
    after=hit.any(1)
    separate=after.long()+after[mate].long()
    both=(hit.long()+hit[mate].long()).amax(1)
    assert (separate>=both).all()
    for lead in run.ARMS[::8]:
        path=run.b.RUNS/run.RUN/side/lead
        meta=run.b.read(path/"frozen.json")
        assert all(meta[k]==v for k,v in run.metadata(side,lead).items())
        q=torch.load(str(path/'final.pt'),map_location='cpu',mmap=True,weights_only=True)
        net=m.StatusNet().eval()
        net.load_state_dict({k[5:]:v for k,v in q.items() if k.startswith('head.')},strict=True)
        def auc(logit,flag):
            # Exact half credit for ties in the empirical concordance.
            values,order=logit.flatten().sort()
            pos=flag.flatten()[order].double()
            idx=torch.unique_consecutive(values,return_inverse=True)[1]
            yes=torch.bincount(idx,weights=pos)
            no=torch.bincount(idx,weights=1.-pos)
            if not yes.sum() or not no.sum():return None
            return float((yes*(no.cumsum(0)-.5*no)).sum()/(yes.sum()*no.sum()))
        tracks=[]
        for j in range(0,n,192):
            sl=slice(j,j+192)
            core,q,logits,fixed=net(x[sl],ref[sl])
            probs=q[...,0].sigmoid()
            utility=m.advantage(probs[:,:,None],logits)
            feature=core[0][...,4:].tanh()
            tracks.append(torch.cat((feature,utility.unsqueeze(-1),
                                     probs[:,:,None,None].expand(-1,-1,m.N,1)),3))
        tracks=torch.cat(tracks,1)
        scope=scene>=0
        real=obs[:,:,1:]
        normalized=((real-real[:,:1])*torch.tensor([1.]+[32.]*7)).tanh()
        switch=pred!=pred[i,ref][:,None]
        for k in range(5):
            model=tracks[(rx+k)%5,i]
            quality=model[:,0,9]
            # k=0 holds the whole receiver out; k=1..4 each fits this packet.
            raw=real-real[i,ref][:,None]
            label=normalized-normalized[i,ref][:,None]
            calc=model-model[i,ref][:,None]
            for v in (2,5,6):
                grp=scene==v if v!=6 else scope
                at_risk=grp&switch.any(1)
                changed=(delta!=0)&grp[:,None]
                good=delta[changed]>0
                for index,key in enumerate(('margin','joint','sequence','time','pa','frequency','response','time_frequency','utility')):
                    directional=(model[:,:,index] if index==8 else calc[:,:,index])[changed]
                    row=dict(side=side,lead=lead,fold_offset=k,scene=v,feature=key,
                             brier=float(((quality[grp]-reference[grp].float())**2).mean()),
                             quality_auc=auc(quality[grp],reference[grp]),
                             switch_auc=auc(quality[at_risk],reference[at_risk]),
                             estimated_auc=auc(directional,good),
                             known_auc=auc(label[:,:,index][changed],good) if index!=8 else 1.,
                             signal_auc=auc(raw[:,:,index][changed],good) if index!=8 else 1.)
                    rows.append(row)
print(json.dumps(rows,allow_nan=False))
