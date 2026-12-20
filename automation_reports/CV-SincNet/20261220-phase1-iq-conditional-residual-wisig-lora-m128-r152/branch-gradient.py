"""Source-only sensitivity of the four PAMF branch losses at a frozen F waveform.
No fitting, optimizer, U identity labels, target inputs or changes to reader state.
"""
import sys,json
import torch
import conditional_residual as m
import conditional_residual_run as r
from fit import policy,load
b=r.b


def direction(y,objective):
    g=torch.autograd.grad(objective.sum(),y,retain_graph=True)[0].detach()
    return torch.view_as_real(g).flatten(1)


@torch.no_grad()
def probe(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    key=m.ARMS[8*index]
    folder=b.RUNS/r.RUN/side/key
    for name in m.group(key):
        meta=b.read(folder.parent/name/'frozen.json')
        assert all(meta[k]==v for k,v in r.metadata(side,name).items())
    model=load(folder/'final.pt',m.Recovery(key,b.N[side])).cuda().eval().requires_grad_(False)
    ref,_,project=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    ids=r.ids_for(side)
    collected=[[] for _ in range(6)]
    used=[]
    for j in range(8):
        q=r.cache(side,j,ids[j])[5]
        packet=q['ids'][::18,0]
        assert len(packet)==75
        used.append(packet)
        x=q['x'].cuda()
        scene_id=q['ids'][:,3].view(-1,18)
        for scene in range(6):
            slot=(scene_id==scene).long().argmax(1)+torch.arange(75)*18
            assert (q['ids'][slot,3]==scene).all() and torch.equal(q['ids'][slot,0],packet)
            y,a=[v[:,slot].flatten(0,1).cuda() for v in q['raw'][0]]
            quiet=q['q'][slot].repeat(2,1).cuda()
            clean=x.repeat(2,1)
            z,_,cf=r.readout(reader,project,side,clean)
            trust,label=z.softmax(1).max(1)
            zq,_,qf=r.readout(reader,project,side,quiet)
            zp,h,bf=r.readout(reader,project,side,a)
            before=r.margin(zp,label)
            valid=zq.argmax(1)==label
            good=zp.argmax(1)==label
            goal=torch.minimum(r.changed_margins(reader,h,bf,cf,label),
                               r.changed_margins(reader,h,bf,qf,label))-before[:,None]
            d,features=model.inputs(y,a)
            first=a+model.heads[5](a,d,features)[0]
            second=a+model.heads[7](a,d,features)[0]
            hhit=r.readout(reader,project,side,second)[0].argmax(1)==label
            with torch.enable_grad():
                iq=first.detach().requires_grad_(True)
                scores,_,features=r.readout(reader,project,side,iq)
                joint=r.margin(scores,label)
                delta=r.changed_margins(reader,h,bf,features,label)-before[:,None]
                target_grad=direction(iq,joint)
                grads=torch.stack([direction(iq,delta[:,i]) for i in range(4)],1)
            delta=delta.detach()
            inc=joint.detach()-before
            hit=scores.detach().argmax(1)==label
            del iq,scores,features,joint
            # On an active hinge, the descent direction is positive branch margin.
            # Use autograd's native derivative of the clipped teacher hinge.
            need=goal.clamp(0.,.4)
            active=valid[:,None]&torch.where(good[:,None],delta<-.01,(need>0)&(delta<need))
            combined=(grads*active[:,:,None]).sum(1,keepdim=True)
            g=torch.cat((grads,combined),1)
            active=torch.cat((active,active.any(1,keepdim=True)),1)
            denom=target_grad.norm(dim=1,keepdim=True)*g.norm(dim=2)
            cosine=(target_grad[:,None]*g).sum(2)/denom.clamp_min(1.e-18)
            valid_grad=active&(denom>1.e-18)
            restored=(~good&hit)[:,None]
            damaged=(good&~hit)[:,None]
            lost=(hit&~hhit)[:,None]
            won=(~hit&hhit)[:,None]
            rows=[]
            for mask in (torch.ones_like(good),good,~good):
                take=mask[:,None]
                obj=dict(total=take.expand_as(active),trusted=take&valid[:,None],
                         active=take&active,usable=take&valid_grad,
                         aligned=take&valid_grad&(cosine>0),opposed=take&valid_grad&(cosine<0),
                         cosine_sum=take*valid_grad*cosine,flat=take&active&~valid_grad,
                         gradient_norm=take*active*g.norm(dim=2),
                         improved=take&active&(inc>0)[:,None],worse=take&active&(inc<0)[:,None],
                         f_fix=take&restored,f_harm=take&damaged,
                         exposed_fix=take&active&restored,exposed_harm=take&active&damaged,
                         h_won=take&won,h_lost=take&lost,
                         h_active_won=take&active&won,h_active_lost=take&active&lost)
                rows.append(torch.stack([v.expand_as(active) for v in obj.values()],2).double().sum(0))
            collected[scene].append(torch.stack(rows).cpu())
    assert torch.cat(used).unique().numel()==600
    labels=('seq','tf','pa','response','combined')
    result=[]
    for scene,logs in enumerate(collected):
        values=torch.stack(logs).sum(0)
        assert values.isfinite().all()
        for group,mat in zip(('all','base_hit','base_miss'),values,strict=True):
            for name,v in zip(labels,mat,strict=True):
                row=dict(side=side,key=m.group(key)[5],scene=b.VIEWS[1+scene],group=group,branch=name,
                         **dict(zip(obj,v.tolist(),strict=True)))
                assert row['active']==row['usable']+row['flat'] and row['total']>=row['trusted']>=row['active']
                if group=='all':assert row['total']==1200
                result.append(row)
    assert not any(p.grad is not None for p in ref.parameters())
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
