"""Post-training diagnostic on fixed source U composites. No labels, no optimization, no target."""
import json,sys
import torch
from torch.nn import functional as F
from fit import load,policy
import multi_reference_run as r
import multi_reference as m
b=r.b


def auc(x,h):
    # Empirical Mann-Whitney AUC with midpoint credit for equal scores.
    a=x[h==1].double().contiguous()
    v=x[h==-1].double().sort().values
    assert len(a)>0 and len(v)>0
    return float((torch.searchsorted(v,a)+torch.searchsorted(v,a,right=True)).double().mean()/(2*len(v)))


@torch.no_grad()
def probe(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    key=m.ARMS[8*index]
    path=b.RUNS/r.RUN/side/key
    meta=b.read(path/'frozen.json')
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    net=load(path/'final.pt',m.Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    results=[]
    mode=m.config(key)["teacher_mode"]
    for i in range(8):
        q=r.load_source(side,i)
        data=r.cache(side,i,q)
        ids=q['ids']
        r.validate_ids(ids)
        # One original slot per scene, both noise realizations from epoch 1.
        loc=ids[:,3].reshape(150,18)
        pick=(loc[:,:,None]==torch.arange(6)).long().argmax(1)+18*torch.arange(150)[:,None]
        slot=pick.flatten()
        assert torch.equal(ids[slot,3],torch.arange(6).repeat(150))
        clean=data['clean'][3][:,1].cuda()
        teacher=q["clean"][1].argmax(1).cuda()
        for draw in (0,1):
            contexts=r.partners(ids,slot,draw,mode) if mode!="clean" else []
            for j in range(0,len(slot),64):
                sl=slice(j,j+64)
                chosen=slot[sl]
                pos=(chosen//18).cuda()
                x,f,current,real,z=[t[chosen].cuda() for t in data["draws"][draw][:5]]
                ref=clean[pos]
                if contexts:
                    target=F.normalize(torch.stack([data['draws'][d][2][k[sl]].cuda() for d,k in contexts]).mean(0),dim=-1)
                else:
                    target=ref
                out=net.editor.assessor(x,f)
                hit=(z.argmax(2)==teacher[pos,None]).float()
                h=hit[:,1:]-hit[:,:1]
                delta=f[:,1:]-f[:,:1]
                actual=real[:,1:]-real[:,:1]
                predicted=out["ref"]
                masked=F.normalize(predicted[:,[2,1,1]]+predicted[:,[3,3,2]],dim=-1)
                def score(shift,guide):
                    return (shift*guide).sum(-1).mean((2,3))
                marginal=m.marginals(out['events'])
                columns=[h,score(actual,ref[:,None]),score(delta,ref[:,None]),score(delta,current[:,None]),
                         score(delta,target[:,None]),score(delta,masked),score(actual,masked),
                         marginal[:,1:]-marginal[:,:1],score(actual,masked-ref[:,None]),
                         (masked*ref[:,None]).sum(-1).mean((2,3)),
                         (target[:,None]*ref[:,None]).sum(-1).mean((2,3)).expand(-1,3),
                         (torch.arange(j,j+len(chosen),device=x.device)%6)[:,None].expand(-1,3).float()]
                results.append(torch.stack(columns,-1).cpu())
    results=torch.cat(results).double()
    assert results.shape==(14400,3,12) and results.isfinite().all()
    rows=[]
    for j,name in enumerate(('literal','native','detail')):
        for section in ('six','low_suburban','low_urban'):
            sub=results[:,j]
            if section!='six':
                sub=sub[sub[:,-1]==(2 if section=='low_suburban' else 5)]
            h,base,oracle,current,context,student,true_change,posterior,err,sim,t_sim,_=sub.unbind(1)
            event=h!=0
            rows.append(dict(side=side,key=key,branch=name,scene=section,n=len(h),fix=int((h==1).sum()),
                             harm=int((h==-1).sum()),teacher_clean=auc(base,h),student_clean=auc(oracle,h),
                             same_draw=auc(current,h),context=auc(context,h),student_masked=auc(student,h),
                             true_change=auc(true_change,h),marginal=auc(posterior,h),
                             projected_error_rms=float(err[event].square().mean().sqrt()),
                             clean_signal=float((base*h)[event].mean()),error_signal=float((err*h)[event].mean()),
                             student_cos=float(sim.mean()),teacher_cos=float(t_sim.mean())))
    print("SOURCE_ONLY_FIXED",side,key)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
