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
        held=[]
        for j in range(0,n,256):
            sl=slice(j,j+256)
            output=net(x[sl],ref[sl])[0][0]
            held.append(output[rx[sl],torch.arange(len(output[0])),:,4:])
        def auc(logit,flag):
            # Exact half credit for ties in the empirical concordance.
            values,order=logit.flatten().sort()
            pos=flag.flatten()[order].double()
            idx=torch.unique_consecutive(values,return_inverse=True)[1]
            yes=torch.bincount(idx,weights=pos)
            no=torch.bincount(idx,weights=1.-pos)
            if not yes.sum() or not no.sum():return None
            return float((yes*(no.cumsum(0)-.5*no)).sum()/(yes.sum()*no.sum()))
        val=torch.cat(held).tanh()
        actual=obs[:,:,1:]
        names=['margin','joint','sequence','time','pa','frequency','response','time_frequency','mean7']
        target=torch.cat((actual,actual[:,:,1:].mean(2,True)),2)
        estimate=torch.cat((val,val[:,:,1:].mean(2,True)),2)
        # All candidates within the same observation are compared to the same reference.
        real=target-target[i,ref][:,None]
        learned=estimate-estimate[i,ref][:,None]
        for v in (2,5,6):
            group=scene==v if v!=6 else scene>=0
            for scope,index in [('time',[0,*m.prior.TIME]),('all',list(range(m.N)))]:
                action=torch.zeros(m.N,dtype=torch.bool)
                action[index]=True
                relevant=(delta!=0)&group[:,None]&action[None]
                ix=i[group]
                g=delta[relevant]
                assert torch.equal(g.abs(),torch.ones_like(g))
                for a,name in enumerate(names):
                    row=dict(side=side,lead=lead,scene=v,scope=scope,feature=name,
                             actions=int(relevant.sum()),observations=int(relevant.any(1).sum()),
                             packets=len(ids[relevant.any(1)].unique()))
                    for tag,val in [('actual',real[:,:,a]),('predicted',learned[:,:,a])]:
                        direct=val[relevant]
                        row[tag+'_auc']=auc(direct,g>0)
                        row[tag+'_good']=int((direct*g>0).sum())
                        row[tag+'_bad']=int((direct*g<0).sum())
                        row[tag+'_ties']=int((direct==0).sum())
                        b=val[ix][:,index]
                        best,where=b.max(1)
                        pick=torch.where(best>0,torch.tensor(index)[where],ref[ix])
                        outcome=delta[ix,pick]
                        row[tag+'_fix']=int((outcome>0).sum())
                        row[tag+'_harm']=int((outcome<0).sum())
                        row[tag+'_net']=int(outcome.sum())
                    rows.append(row)
print(json.dumps(rows,allow_nan=False))
