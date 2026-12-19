"""Frozen source diagnostic. Decompose existing calibration intervals without refitting."""
import sys,json
import torch
from fit import policy,load
import direct_paired_run as r
import direct_paired as m
b=r.b


@torch.no_grad()
def audit(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    key=m.ARMS[index*8]
    p=b.RUNS/r.RUN/side/key
    meta=b.read(p/'frozen.json')
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    model=load(p/'final.pt',m.Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    ref,_,project=b.get_reader(side)
    guard=r.FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    selected=r.ids_for(side)
    bank=[r.cache(side,i,selected[i]) for i in range(8)]
    x,states,ids,scenes=r.policy_set(model,reader,project,side,bank,5)
    selector=model.editor.selector
    score=m.expected(selector(x))
    bins=(score[:,:,None]>selector.cuts[None]).long().sum(2).cpu()
    _,packet=ids.cpu().unique(return_inverse=True)
    weights=torch.tensor([.25,.25,.125,.25,.25,1./12.,1.],dtype=torch.float64)[scenes.cpu()]
    labels=((states==1).float()-(states==2).float()).cpu().double()
    clean=scenes.cpu()==6
    assert clean.sum()==600 and len(labels)==22200
    rows=[]
    names=('channel','local','total','half','literal')
    for g in meta['bins']:
        arm=g['action']-1
        lo,hi=g['start'],g['end']
        mask=(bins[:,arm]>=lo)&(bins[:,arm]<hi)
        label=labels[:,arm]
        def summarize(sel):
            z=weights*sel
            mass=torch.bincount(packet,weights=z,minlength=600)
            net=torch.bincount(packet,weights=z*label,minlength=600)
            den=float(mass.sum())
            rate=float(net.sum())/den if den else 0.
            se=float((net-rate*mass).norm())*(600./599.)**.5/den if den else 0.
            return den,float(net.sum()),rate,rate-se
        den,total,rate,low=summarize(mask)
        wc,nc,_,_=summarize(mask&clean)
        wd,nd,rd,ld=summarize(mask&~clean)
        assert abs(den-wc-wd)<1e-6
        for j in range(lo,hi):
            assert abs(float(selector.utility[arm,j])-g['rate'])<1e-6
            single=bins[:,arm]==j
            rows.append(dict(side=side,key=key,branch=names[arm],bin=j,start=lo,end=hi,
                 clean_count=int((single&clean).sum()),noisy_count=int((single&~clean).sum()),
                 clean_fix=int((single&clean&(label>0)).sum()),clean_harm=int((single&clean&(label<0)).sum()),
                 weight=g['weight'],rate=g['rate'],lower=g['rate']-g['se'],check_weight=den,
                 check_rate=rate,check_lower=low,clean_weight=wc,clean_net=nc,
                 noisy_weight=wd,noisy_net=nd,noisy_rate=rd,noisy_lower=ld))
    assert len(rows)==60
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    audit(sys.argv[1],int(sys.argv[2]))
