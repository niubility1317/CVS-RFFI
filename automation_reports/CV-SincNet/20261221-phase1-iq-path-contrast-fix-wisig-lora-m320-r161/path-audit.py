"""Source bank controller fitting packets compared to fresh draws and held-out packets."""
import sys,json
import torch
import path_contrast_run as r
import path_contrast as m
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
    for label,train,fresh in [('fit_cached',True,False),('fit_new',True,True),('held_cached',False,False),('held_new',False,True)]:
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
            for j in range(m.ACTIONS):
                ok=hits[:,j]
                all_results.append(dict(**base,kind='path',action=j+1,prior=int(prior.sum()),
                                        fix=int((~prior&ok).sum()),harm=int((prior&~ok).sum()),
                                        hits=int(ok.sum()),mean_margin=float(gap[:,j].mean())))
            for i,head in enumerate(model.heads):
                cfg=head.cfg
                k=cfg["limit"]
                score=x[:,2+i,:k]
                swap=x[:,22+i,:k]
                truth=hits[:,:k]
                lab=gap[:,:k]
                target=.7*((lab-lab[:,:1])/.12).tanh()+.3*(truth.float()-prior[:,None].float())
                rel=truth!=prior[:,None]
                save=truth&~prior[:,None]
                lost=prior[:,None]&~truth
                critical=rel.any(1)
                can_save=save.any(1)
                can_harm=lost.any(1)
                # One count per ordered correct/incorrect pair, independent of the anchor choice.
                diff=truth[:,:,None]&~truth[:,None,:]
                val=m.edge(score)[diff]
                ctrl=m.edge(swap)[diff]
                selected=m.select_index(score,cfg)
                moved=m.select_index(swap,cfg)
                oracle=lab.argmax(1)
                def picked(idx):
                    return truth.gather(1,idx[:,None]).flatten()
                actual=picked(selected)
                assert torch.equal(picked(oracle),truth.any(1))
                first,second=target.chunk(2)
                change=((first>.05)&(second<-.05))|((first<-.05)&(second>.05))
                a0,a1=score.chunk(2)
                ordered=(first-second)*(a0-a1)
                key=dict(**base,key=m.group(lead)[i],code='ABCDEFGHIJKLMNOPQRST'[i])
                row=dict(**key,kind='generalization',candidates=k,prior=int(prior.sum()),
                         critical=int(critical.sum()),can_save=int(can_save.sum()),can_harm=int(can_harm.sum()),
                         correct=int(actual.sum()),fix=int((~prior&actual).sum()),harm=int((prior&~actual).sum()),
                         positive=int(save.sum()),negative=int(lost.sum()),up=wins(score[save]),down=wins(-score[lost]),
                         direction=auc(save[rel],score[rel]),shuffled_auc=auc(save[rel],swap[rel]),
                         paired=len(val),rank_wins=wins(val),shuffled_wins=wins(ctrl),
                         opposite=int(change.sum()),noise_wins=wins(ordered[change]),
                         switched=int((selected!=0).sum()),raw=int((selected>=5).sum()),
                         local=int((truth[:,:5].any(1)&~prior).sum()),
                         beyond=int((~truth[:,:5].any(1)&truth.any(1)).sum()),
                         novel=int((~truth[:,:5].any(1)&actual).sum()),
                         missed=int((~actual&can_save).sum()))
                assert row['correct']==row['prior']+row['fix']-row['harm']
                assert row['can_save']==row['fix']+row['missed']==row['local']+row['beyond']
                assert row['critical']==row['can_save']+row['can_harm']
                all_results.append(row)
                if not train:
                    scores,choice=score,selected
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
                        row=dict(**base,kind='within',key=m.group(lead)[i],code='ABCDEFGHIJKLMNOPQRST'[i],action=j+1,
                                 correct=c1,damage=c0,changes=int(edge),pairs=c1*c0,
                                 auc=auc(fix[mask],score[mask]),control=auc(fix[mask],ctrl[mask]),
                                 chosen=int(chosen.sum()),used_fix=int((fix&chosen).sum()),
                                 used_harm=int((harm&chosen).sum()),score=float(score.double().mean()),
                                 dispersion=float(score.double().std(unbiased=False)),
                                 fix_score=float(score[fix].double().sum()),harm_score=float(score[harm].double().sum()),
                                 positive=int((score>0).sum()),above=int((score>(0. if cfg["calibrated"] else
                                    cfg["threshold"]+.02*abs(m.GRID[j][0]-1.)+.20*m.GRID[j][1])).sum()))
                        all_results.append(row)
                    score=scores
                    root=cfg["source_index"]
                    raw=m.select_index(x[:,2+root,:k],model.heads[root].cfg)
                    decision=dict(normal=selected,permute=moved,base_readout=raw,
                                  no_cost=score.argmax(1),reverse=m.select_index(-score,cfg),
                                  narrow=m.select_index(score[:,:5],dict(cfg,limit=5)),
                                  inherited=torch.zeros_like(selected),oracle=oracle)
                    for name,ix in decision.items():
                        ok=picked(ix)
                        all_results.append(dict(**key,kind="intervention",intervention=name,
                                fix=int((ok&~prior).sum()),harm=int((~ok&prior).sum()),
                                won=int((ok&~actual).sum()),lost=int((~ok&actual).sum()),
                                changed=int((ix!=selected).sum()),raw=int((ix>=5).sum()),
                                **{"action"+str(j+1):int((ix==j).sum()) for j in range(m.ACTIONS)}))
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(all_results,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
