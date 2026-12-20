"""Within-action discrimination on frozen held packets. No refitting or target access."""
import sys,json
import torch
import event_replay_run as r
import event_replay as m
from fit import policy,load
from fingerprint_preserve import margin
b=r.b


@torch.no_grad()
def probe(side,g):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    lead=m.ARMS[g*20]
    path=b.RUNS/r.RUN/side/lead
    actual=b.read(path/'frozen.json')
    assert all(actual[k]==v for k,v in r.metadata(side,lead).items())
    model=load(path/'final.pt',m.Recovery(lead,b.N[side])).cuda().eval().requires_grad_(False)
    ref,_,project=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    ids=r.ids_for(side)
    all_results=[]
    for label,train,fresh in [('held_cached',False,False),('held_new',False,True)]:
        grouped=[[] for _ in range(6)]
        all_ids=[]
        for j in (range(1,8,2) if train else range(8)):
            q=r.cache(side,j,ids[j])[4 if train else 5]
            pos=q['ids'][::18,0]
            assert len(pos)==(150 if train else 75)
            all_ids.append(pos)
            x=q['x'].cuda()
            cl=r.prior.readout(reader,project,side,x)[0]
            trust,lab=cl.softmax(1).max(1)
            scenes=q['ids'][:,3].view(-1,18)
            for scene in range(6):
                slots=(scenes==scene).long().argmax(1)+torch.arange(len(pos))*18
                assert torch.equal(pos,q['ids'][slots,0]) and (q['ids'][slots,3]==scene).all()
                y,a=[t[:,slots].cuda() for t in q['raw'][0]]
                if fresh:
                    noiseless=q['s'][slots].cuda()
                    sigma=(y-noiseless[None]).abs().square().mean((0,2)).sqrt()
                    rng=torch.Generator(device='cuda').manual_seed(2026125153+100*int(train)+j*8+scene)
                    y=noiseless[None]+sigma[None,:,None]*torch.randn(y.shape,dtype=y.dtype,device=y.device,generator=rng)
                    a=torch.cat([model.parent(p) for p in y.flatten(0,1).split(36)]).view_as(y)
                paired=[]
                for obs,base in zip(y,a,strict=True):
                    waves,features=model.observe(obs,base)
                    z=r.prior.readout(reader,project,side,waves.flatten(0,1))[0]
                    labels=lab.repeat_interleave(m.ACTIONS)
                    hit=(z.argmax(1)==labels).view(len(obs),m.ACTIONS)
                    gaps=margin(z,labels).view(len(obs),m.ACTIONS)
                    score=torch.stack([torch.nn.functional.pad(head(features)[0],
                                       (0,m.ACTIONS-head.cfg["limit"])) for head in model.heads],1)
                    combined=torch.cat((hit.float()[:,None],gaps[:,None],score,score.roll(1,0)),1)
                    paired.append(combined.cpu())
                grouped[scene].append(torch.stack(paired))
        assert torch.cat(all_ids).unique().numel()==600
        def wins(x):
            return float((x>0).sum())+.5*float((x==0).sum())
        def auc(y,v):
            pos=v[y].contiguous()
            neg=v[~y].sort().values
            if not len(pos) or not len(neg):return None
            return float((torch.searchsorted(neg,pos)+torch.searchsorted(neg,pos,right=True)).double().mean()/(2*len(neg)))
        for scene,blocks in enumerate([*grouped,sum(grouped,[])]):
            data=torch.cat(blocks,1)
            assert data.shape==(2,600 if scene<6 else 3600,42,9)
            assert data.isfinite().all()
            x=data.flatten(0,1)
            hits=x[:,0]>0
            gap=x[:,1]
            prior=hits[:,0]
            n=len(x)
            base=dict(partition=label,side=side,group=g,scene=b.VIEWS[scene+1] if scene<6 else 'six',n=n)
            for i,head in enumerate(model.heads):
                k=head.cfg["limit"]
                scores=x[:,2+i,:k]
                choice=m.select_index(scores,head.cfg)
                for j in range(1,k):
                    y=hits[:,j]
                    fix=y&~prior
                    harm=~y&prior
                    mask=fix|harm
                    score=scores[:,j]
                    ctrl=x[:,22+i,j]
                    chosen=choice==j
                    edge=mask.sum()
                    c1,c0=int(fix.sum()),int(harm.sum())
                    # AUC compares only the same action, optionally in the same scene.
                    row=dict(**base,key=m.group(lead)[i],code='ABCDEFGHIJKLMNOPQRST'[i],action=j+1,
                             correct=c1,damage=c0,changes=int(edge),pairs=c1*c0,
                             auc=auc(fix[mask],score[mask]),control=auc(fix[mask],ctrl[mask]),
                             chosen=int(chosen.sum()),used_fix=int((fix&chosen).sum()),
                             used_harm=int((harm&chosen).sum()),score=float(score.double().mean()),
                             dispersion=float(score.double().std(unbiased=False)),
                             fix_score=float(score[fix].double().sum()),harm_score=float(score[harm].double().sum()),
                             positive=int((score>0).sum()),above=int((score>head.cfg["threshold"]+
                                .02*abs(m.GRID[j][0]-1.)+.20*m.GRID[j][1]).sum()))
                    all_results.append(row)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(all_results,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
