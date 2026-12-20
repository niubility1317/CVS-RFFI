"""Post-hoc source check on the disjoint, unused R148 block 5. No target data."""
import json,sys
import torch
import torch.nn.functional as F
import window_action as m
import window_action_run as r
from fit import policy,load
from detail_residual import rms
b=r.b


@torch.no_grad()
def probe(side,index):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    key=m.ARMS[8*index]
    folder=b.RUNS/r.RUN/side/key
    meta=b.read(folder/'frozen.json')
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    model=load(folder/'final.pt',m.Recovery(key,b.N[side])).cuda().eval().requires_grad_(False)
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    ids=r.ids_for(side)
    collected=[]
    def read(z):
        return torch.cat([b.forward(ref,exact(v),side)[0].argmax(1)
                          for v in z.split(64 if side=='lora' else 256)])
    names=('own','twin','pair_mean','constant','shift_time','shift_packet','half','no_novel','ideal')
    used=[]
    for j in range(8):
        q=r.cache(side,j,ids[j])[5]
        packet=q['ids'][::18,0]
        assert len(packet)==75
        used.append(packet)
        rx=q['ids'][::18,1]
        rotate=torch.arange(75).reshape(5,15).roll(1,1).flatten()
        assert torch.equal(rx,rx[rotate]) and (packet!=packet[rotate]).all()
        clean=q['x'].cuda()
        labels=read(clean)
        scene_id=q['ids'][:,3].view(-1,18)
        for scene in range(6):
            slot=(scene_id==scene).long().argmax(1)+torch.arange(75)*18
            assert (q['ids'][slot,3]==scene).all() and torch.equal(q['ids'][slot,0],packet)
            obs,base=q['raw'][0]
            y=obs[:,slot].flatten(0,1).cuda()
            a=base[:,slot].flatten(0,1).cuda()
            label=labels.repeat(2)
            d,x=model.inputs(y,a)
            change,w,extra=model.heads[5](a,d,x)
            prediction=read(a+change)
            anchor=read(a)
            scale=rms(a)
            goal=r.normalized_target(side,clean.repeat(2,1),a)
            teacher=r.oracle_weight(d/scale[:,None],(goal-a)/scale)
            partner=w.roll(75,0)
            other=w.view(2,75,2,16)[:,rotate.cuda()].flatten(0,1)
            fixed=torch.full_like(w,.5)
            options=(w,partner,.5*(w+partner),w.mean(2,True).expand_as(w),
                     w.roll(8,2),other,fixed,w,teacher)
            records=[]
            for name,weights in zip(names,options,strict=True):
                correction=m.gain_edit(a,d,weights)
                if name!='no_novel':correction=correction+extra
                if name=='own':torch.testing.assert_close(correction,change,atol=1.e-7,rtol=1.e-5)
                picked=prediction if name=='own' else read(a+correction)
                hit=picked==label
                own=prediction==label
                q0=(a+correction-goal)/scale
                corr=(correction-change)/scale
                fields=dict(prior=anchor==label,own=own,hit=hit,won=hit&~own,lost=own&~hit,
                         switched=picked!=prediction,wave_error=r.energy(q0),rms=r.energy(corr).sqrt(),
                         action_mse=(weights-teacher).square().mean((1,2)),
                         skill_num=((weights-weights.roll(75,0))-(teacher-teacher.roll(75,0))).square().mean((1,2)),
                         skill_den=(teacher-teacher.roll(75,0)).square().mean((1,2)))
                records.append(torch.stack(tuple(fields.values()),1))
            collected.append(torch.stack(records,1).reshape(2,75,len(names),-1).cpu())
    assert torch.cat(used).unique().numel()==600
    data=torch.stack(collected).view(8,6,2,75,len(names),len(fields)).double()
    assert data.isfinite().all()
    rows=[]
    for scene,view in enumerate(b.VIEWS[1:]):
        for i,name in enumerate(names):
            z=data[:,scene,:,:,i].reshape(-1,len(fields))
            row=dict(side=side,key=m.group(key)[5],scene=view,mode=name,n=len(z))
            row.update({k:float(v) for k,v in zip(fields,z.sum(0),strict=True)})
            assert row['own']+row['won']-row['lost']==row['hit']
            rows.append(row)
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
