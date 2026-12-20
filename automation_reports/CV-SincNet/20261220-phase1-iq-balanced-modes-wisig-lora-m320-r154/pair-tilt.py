"""Source-only paired class-margin changes on two original noise draws."""
import sys,json
import torch
import balanced_modes_run as r
import balanced_modes as m
from fit import policy,load
from detail_residual import rms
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
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    ids=r.ids_for(side)
    names='ABCDEFGHIJKLMNOPQRST'
    comparisons=[["A","base"],["B","base"],["C","base"],["D","base"],["E","base"],["F","base"],["G","base"],["H","base"],["I","base"],["J","base"],["K","base"],["L","base"],["M","base"],["N","base"],["O","base"],["P","base"],["Q","base"],["R","base"],["S","base"],["T","base"],["C","A"],["C","B"],["D","C"],["C","E"],["F","C"],["H","C"],["G","C"],["K","J"],["L","K"],["L","I"],["N","M"],["N","I"],["N","L"],["O","N"],["P","N"],["P","O"],["R","Q"],["S","R"],["T","S"],["T","R"]]
    outputs=[]
    all_ids=[]
    for j in range(8):
        q=r.cache(side,j,ids[j])[5]
        packet=q['ids'][::18,0]
        assert len(packet)==75
        all_ids.append(packet)
        x=q['x'].cuda()
        clean=r.prior.readout(reader,exact,side,x)[0].argmax(1).repeat(2)
        ids_scene=q['ids'][:,3].view(-1,18)
        for scene in range(6):
            slot=(ids_scene==scene).long().argmax(1)+torch.arange(75)*18
            assert torch.equal(packet,q['ids'][slot,0]) and (q['ids'][slot,3]==scene).all()
            y,a=[v[:,slot].flatten(0,1).cuda() for v in q['raw'][0]]
            d,features=model.inputs(y,a)
            base=r.prior.readout(reader,exact,side,a)
            logits=base[0]
            k=logits.size(1)
            assert k==(6 if side=='wisig' else 10)
            left,right=torch.triu_indices(k,k,offset=1,device='cuda')
            pair=logits.topk(2).indices.sort(1).values
            boundary=(pair[:,0,None]==left)&(pair[:,1,None]==right)
            assert boundary.sum()==len(a)
            def gap(z):
                return z[...,right]-z[...,left]
            values={'base':base}
            for idx,code in enumerate(names):
                delta=model.heads[idx](a,d,features)[0]
                values[code]=r.prior.readout(reader,exact,side,a+delta)
            records=[]
            for code,refcode in comparisons:
                z1,h1,f1=values[code]
                z0,h0,f0=values[refcode]
                alt=reader.r.classify_features((h0[:,None]+(f1-f0)).flatten(0,1)).reshape(len(a),4,k)
                delta=gap(z1-z0)
                swap=gap(alt-z0[:,None])
                p=z0.argmax(1)[:,None]
                y1=z1.argmax(1)[:,None]
                forward=(p==left)&(y1==right)
                reverse=(p==right)&(y1==left)
                flips=forward|reverse
                measures=dict(count=torch.ones_like(boundary),top2=boundary,
                              signed=delta,abs_total=delta.abs(),positive=delta>0,
                              signed_top2=delta*boundary,abs_top2=delta.abs()*boundary,
                              forward=forward,reverse=reverse,
                              proxy_gain=flips&(y1==clean[:,None]),proxy_lost=flips&(p==clean[:,None]))
                for ix,name in enumerate(('seq','tf','pa','response')):
                    effect=swap[:,ix]
                    measures[name]=effect
                    measures[name+'_top2']=effect*boundary
                records.append(torch.stack(tuple(measures.values()),-1).double().sum(0))
            outputs.append(torch.stack(records).cpu())
    assert torch.cat(all_ids).unique().numel()==600
    totals=torch.stack(outputs).sum(0)
    assert totals.isfinite().all()
    pairs=list(zip(left.tolist(),right.tolist(),strict=True))
    rows=[]
    for (a,b0),data in zip(comparisons,totals,strict=True):
        assert data[:,1].sum()==7200
        for (i,j),v in zip(pairs,data,strict=True):
            row=dict(side=side,group='CPK'+str(g*8),a=a,b=b0,old=i,new=j,**dict(zip(measures,v.tolist(),strict=True)))
            assert row['count']==7200
            rows.append(row)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
