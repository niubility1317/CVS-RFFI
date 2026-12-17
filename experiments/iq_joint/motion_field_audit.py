"""Post-score source diagnostics, reuse the candidate measurements and the held-out fold."""
import json
import torch
from motion_field import Motion,ARMS as ORIGINAL
import motion_field_run as mt
import bindings as b


@torch.no_grad()
def analyze(side,twins=False):
    if twins:
        from motion_twins_run import ARMS,RUN,metadata,original,features,design
    else:
        ARMS,RUN,metadata=ORIGINAL,mt.RUN,mt.metadata
    if side=="wisig":
        import rx_run
        rx_run.bind()
    folder=b.RUNS/RUN/side
    parts=[]
    extra=[]
    for i in range(4):
        record=torch.load(b.RUNS/mt.RUN/side/f"shard{i}.pt",weights_only=True,map_location="cpu")
        if record["meta"]!=mt.metadata(side,ORIGINAL[0]) or record["index"]!=i:
            raise ValueError("Unmatched source record")
        parts.append(record["data"])
        if twins:
            y,z=original(side,i,record["data"][-1])
            extra.extend(features(a,c,True) for a,c in zip(y.split(64),z.split(64),strict=True))
    x,gains,_,info=[torch.cat(t) for t in zip(*parts,strict=True)]
    mt.coverage(side,info)
    extended=torch.cat(extra) if twins else None
    ids,rx,code,scene=info.unbind(1)
    rows=[]
    for k in ARMS[::2]:
        rich=twins and design(k)[0]
        inputs=extended if rich else x[:,0]
        net=Motion(inputs.size(2)).eval()
        meta=b.read(folder/k/"frozen.json")
        if any(meta.get(a)!=v for a,v in metadata(side,k).items()):
            raise ValueError("Wrong fit")
        full=torch.load(folder/k/"final.pt",map_location="cpu",weights_only=True)
        net.load_state_dict({a[5:]:v for a,v in full.items() if a.startswith("head.")},strict=True)
        scores=torch.cat([net(z)[0] for z in inputs.split(256)],1)
        # Take only the calibration head that never fitted this source receiver.
        pred=scores[rx,torch.arange(len(rx))]
        for n in (6,12):
            idx=ARMS.index(k)+int(n==12)
            identity=gains[:,:n,1]
            option=torch.cat((torch.zeros(len(identity),1),identity),1)
            best,bix=option.max(1)
            action=pred[:,:n].max(1)
            picked=torch.where(action.values>0,action.indices+1,0)
            realized=option.gather(1,picked[:,None])[:,0]
            left=(code<6).nonzero().flatten()
            right=((code>=18)&(code<24)).nonzero().flatten()
            left=left[(ids[left]*25+code[left]).argsort()]
            right=right[(ids[right]*25+code[right]).argsort()]
            if not (torch.equal(ids[left],ids[right]) and torch.equal(code[left]+18,code[right])):
                raise ValueError("Invalid matched noise pair")
            for name,m in (("all",scene>=0),("low_suburban",scene==2),("low_urban",scene==5)):
                twin=m[left]
                i,j=left[twin],right[twin]
                viable=best[m]>.05
                usable=(best[i]>.05)|(best[j]>.05)
                both=(best[i]>.05)&(best[j]>.05)
                held=picked[m]>0
                row=dict(side=side,key=ARMS[idx],part=name,n=int(m.sum()),viable=int(viable.sum()),
                         best=float(best[m].mean()),chosen=int(held.sum()),
                         useful=int((realized[m]>.05).sum()),harm=int((realized[m]<-.05).sum()),
                         achieved=float(realized[m].mean()),hit=int(((picked[m]==bix[m])&viable).sum()),
                         pairs=len(i),either=int(usable.sum()),both=int(both.sum()),
                         changed=int(((bix[i]!=bix[j])&both).sum()),
                         flip=int(((best[i]>.05)^(best[j]>.05)).sum()),
                         opposite=int(((option[i].gather(1,bix[j,None])[:,0]<-.05)&(best[j]>.05)).sum()))
                rows.append(row)
    return rows


if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    if sys.argv[1] not in b.SIDES:
        raise ValueError("Unknown side")
    if sys.argv[2:] not in ([],["motion_twins"]):
        raise ValueError("Invalid source study")
    print(json.dumps(analyze(sys.argv[1],bool(sys.argv[2:]))))
