"""Post-hoc evaluation of the four proxy probabilities without target queries."""
import sys,json
import torch
import action_control_run as r
import action_control as m
from fit import policy,load
from complex_wave_run import normalized_target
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
    grouped=[[] for _ in range(6)]
    all_ids=[]
    for j in range(8):
        q=r.cache(side,j,ids[j])[5]
        pos=q['ids'][::18,0]
        assert len(pos)==75
        all_ids.append(pos)
        x=q['x'].cuda()
        cl=r.prior.readout(reader,project,side,x)[0]
        trust,lab=cl.softmax(1).max(1)
        scenes=q['ids'][:,3].view(-1,18)
        for scene in range(6):
            slots=(scenes==scene).long().argmax(1)+torch.arange(75)*18
            assert torch.equal(pos,q['ids'][slots,0]) and (q['ids'][slots,3]==scene).all()
            y,a=[t[:,slots].cuda() for t in q['raw'][0]]
            ids_head=range(4,20)
            for obs,base in zip(y,a,strict=True):
                d,f=model.inputs(obs,base)
                shared=model.bank(base,d,f)
                prior=r.prior.readout(reader,project,side,base)[0].argmax(1)==lab
                raw=r.prior.readout(reader,project,side,obs)[0].argmax(1)==lab
                logits=torch.stack([model.heads[i].predict(base,f,model.heads[i].actions(base,d,f,shared))[1][1] for i in ids_head])
                assert torch.isfinite(logits).all()
                grouped[scene].append((prior.long().mul(2).add(raw.long()).cpu(),logits.cpu()))
    assert torch.cat(all_ids).unique().numel()==600
    reader.close()
    guard.end_reader(ref)
    def auc(y,v):
        pos=v[y]
        neg=v[~y].sort().values
        if not len(pos) or not len(neg):return None
        return float((torch.searchsorted(neg,pos)+torch.searchsorted(neg,pos,right=True)).double().mean()/(2*len(neg)))
    rows=[]
    for ix,pieces in enumerate([*grouped,sum(grouped,[])]):
        status=torch.cat([u for u,_ in pieces])
        probs=torch.cat([z for _,z in pieces],1).softmax(-1)
        assert len(status)==(1200 if ix<6 else 7200)
        for i,pr in zip(ids_head,probs,strict=True):
            pred=pr.argmax(1)
            row=dict(side=side,key=m.group(lead)[i],code='ABCDEFGHIJKLMNOPQRST'[i],
                     scene=b.VIEWS[ix+1] if ix<6 else 'six',n=len(status))
            for c in range(4):
                t=status==c
                top=pr[:,c].argsort(stable=True)[-len(t)//10:]
                row['n'+str(c)]=int(t.sum())
                row['hit'+str(c)]=int(((pred==c)&t).sum())
                row['predicted'+str(c)]=int((pred==c).sum())
                row['auc'+str(c)]=auc(t,pr[:,c])
                row['top'+str(c)]=int(t[top].sum())
                row['sum'+str(c)]=float(pr[:,c].double().sum())
            take=(status==1)|(status==2)
            odds=pr[take,1]/(pr[take,1]+pr[take,2]).clamp_min(1.e-30)
            row['disagree_auc']=auc(status[take]==1,odds)
            row['prefer_raw']=int((odds>.5).sum())
            row['correct_raw']=int(((status[take]==1)&(odds>.5)).sum())
            row['correct_base']=int(((status[take]==2)&(odds<=.5)).sum())
            rows.append(row)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
