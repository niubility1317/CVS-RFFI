"""Source-only post hoc stability study. No new fitting, inference or target access."""
import json,sys
from pathlib import Path
import torch
torch.set_num_threads(2)
release,run=map(Path,sys.argv[1:3])
sys.path.insert(0,str(release))
import dynamic_replay_run as r

result=[]
for side in ("wisig","lora"):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    all_ids=[]
    all_events=[]
    metrics=[]
    for j in range(8):
        info,ids=r.source(side,j)
        a,b,_=r.stored.paired_indices(info)
        parent=r.b.RUNS/r.stored.RUN/side/("shard"+str(j)+".pt")
        rec=torch.load(str(parent),map_location="cpu",mmap=True,weights_only=True)
        t=rec["data"][3]
        events=[torch.stack((t[a,:,0],t[b,:,0]))]
        for n in (j,j+8,j+16):
            bank=torch.load(str(run/side/f"shard{n}.pt"),map_location="cpu",mmap=True,weights_only=True)
            assert bank['index']==n and bank['meta']==r.metadata(side,"DYN0") and torch.equal(ids,bank['ids'])
            for _,_,target,_,extra in bank['rows']:
                e=target[:,:,:,0].long()
                events.append(e)
                dirs=r.stable.signed(e)
                # Equal-weight time/frequency reduction, then the five original same-segment distances.
                scores=torch.cat([extra[:,:,:,:16].mean(-1,True),extra[:,:,:,16:32].mean(-1,True),
                                  extra[:,:,:,32:],extra[:,:,:,32:].mean(-1,True)],-1)
                change=dirs!=0
                m=scores[change]
                metrics.append(torch.cat((dirs[change][:,None],m),1))
        all_ids.append(ids)
        all_events.append(r.stable.signed(torch.cat(events).long()))
    events=torch.cat(all_events,1)
    ids=torch.cat(all_ids)
    assert events.shape==(32,21600,6) and ids[:,0].unique().numel()==1200
    assert ((events[0]*events[1])<0).any(1).sum().item()==[191,787][int(side=="lora")]
    for scene,keep in [('six',ids[:,3]>=0),('low_suburban',ids[:,3]==2),('low_urban',ids[:,3]==5)]:
        t=events[:,keep]
        assert not ((t>0).any(2)&(t<0).any(2)).any()
        for mode in ('any','raw','detail'):
            indices={'any':slice(None),'raw':slice(0,1),'detail':slice(1,None)}[mode]
            reward=t[:,:,indices]
            def n(q):return int(q.sum())
            # Keep PDV4 on ties with zero. Remaining ties use the pre-existing candidate order.
            def choose(block):
                scores=block.sum(0)
                return torch.cat((scores.new_zeros(len(scores),1),scores),1).argmax(1)
            def apply(block,idx):
                complete=torch.cat((block.new_zeros(*block.shape[:2],1),block),2)
                return complete.gather(2,idx[None,:,None].expand(len(block),-1,-1)).squeeze(-1)
            first,last=reward.chunk(2)
            train=choose(first)
            test=choose(last)
            inside=torch.cat((apply(first,train),apply(last,test)))
            other=torch.cat((apply(first,test),apply(last,train)))
            one=apply(reward,choose(reward))
            rev=((reward>0).any(0)&(reward<0).any(0)).any(1)
            item=dict(side=side,category='stability',name=mode,scene=scene,slots=len(rev),observations=32*len(rev),
                      any_opportunity=n((reward>0).any(2)),at_risk=n((reward<0).any(2)),
                      sometimes_useful=n((reward>0).any(0).any(1)),both_signs=n(rev),
                      pooled_best=n(one),inside_net=n(inside),outside_net=n(other),
                      outside_fix=n(other==1),outside_harm=n(other==-1),
                      chosen_both=n((train>0)&(test>0)),chosen_same=n((train>0)&(train==test)),
                      train_only=n((train>0)&(test==0)),test_only=n((train==0)&(test>0)),
                      held_forward=n(apply(last,train)),held_backward=n(apply(first,test)))
            assert item['outside_fix']-item['outside_harm']==item['outside_net']
            result.append(item)
    z=torch.cat(metrics)
    for k,name in enumerate(('time_error','frequency_error','sequence','time_branch','PA','frequency_branch','reference','mean_branches')):
        pos=z[z[:,0]>0,1+k]
        neg=z[z[:,0]<0,1+k]
        hit=(pos>0).double().mean()
        saved=(neg<0).double().mean()
        result.append(dict(side=side,category='auxiliary',name=name,fix=len(pos),harm=len(neg),
            positive_on_fix=float(hit),negative_on_harm=float(saved),balanced=float(.5*(hit+saved)),
            mean_fix=float(pos.mean()),mean_harm=float(neg.mean()),zero_on_fix=n(pos==0),zero_on_harm=n(neg==0)))
print(json.dumps(result,allow_nan=False))
