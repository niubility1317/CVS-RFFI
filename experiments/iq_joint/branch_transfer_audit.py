"""Post-test diagnostic using only the precomputed source branch interventions."""
import json
import sys
import torch
import torch.nn.functional as F
import bindings as b
import branch_impact_run as original
import branch_replicas_run as repeats
from branch_impact import Impact


def modes(gain,branch):
    v=branch[...,:2].mean(-1)
    return dict(utility=gain,seq=v[...,0],pa=v[...,1],tf=v[...,2],response=v[...,3],
                joint=v.sum(-1),distance=branch[...,2].mean(-1))


def correlation(p,t):
    x=p.double().flatten()
    y=t.double().flatten()
    x=x-x.mean()
    y=y-y.mean()
    denom=x.norm()*y.norm()
    return float(x.dot(y)/denom) if denom>0 else None


def decisions(score,hit):
    choice=F.pad(score,(1,0)).argmax(1)
    ok=hit.gather(1,choice[:,None])[:,0]
    anchor=hit[:,0]
    return [int((ok&~anchor).sum()),int((~ok&anchor).sum()),int(ok.sum()-anchor.sum())]


@torch.no_grad()
def analyze(side,suffix):
    root=b.RUNS/(repeats.RUN if suffix else original.RUN)/side
    definition=repeats.metadata if suffix else original.metadata
    folder=root/("BIP9"+suffix)
    saved=b.read(folder/"frozen.json")
    if any(saved.get(k)!=v for k,v in definition(side,"BIP9"+suffix).items()):
        raise ValueError("Mismatched source fit")
    state=torch.load(str(folder/"final.pt"),map_location="cpu",weights_only=True,mmap=True)
    model=Impact().eval()
    model.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith("head.")},strict=True)
    parts=[]
    for i in range(4):
        bank=torch.load(str(root/f"shard{suffix}{i}.pt"),map_location="cpu",weights_only=True,mmap=True)
        if bank["index"]!=i or bank["meta"]!=definition(side,"BIP0"+suffix):
            raise ValueError("Mismatched source bank")
        x,gain,br,_,hit,info=bank["data"]
        folds=[]
        for v,r in zip(x.split(128),info[:,1].split(128),strict=True):
            q,a,_=model(v)
            j=torch.arange(len(r))
            # Compare two single models. Only the second saw this receiver during training.
            folds.append((q[r,j],a[r,j],q[(r+1)%5,j],a[(r+1)%5,j]))
        parts.append((gain,br,hit,info,*(torch.cat(t) for t in zip(*folds,strict=True))))
    gain,br,hit,info,out,aux,seen,seen_aux=(torch.cat(t) for t in zip(*parts,strict=True))
    original.coverage(side,info)
    truth=modes(gain,br)
    held=modes(out,aux)
    fitted=modes(seen,seen_aux)
    ids,_,code,scene=info.unbind(1)
    left=(code<6).nonzero().flatten()
    right=((code>=18)&(code<24)).nonzero().flatten()
    left=left[(ids[left]*25+code[left]).argsort()]
    right=right[(ids[right]*25+code[right]).argsort()]
    if not (len(left)==9600 and torch.equal(ids[left],ids[right]) and
            torch.equal(scene[left],scene[right]) and torch.equal(code[left]+18,code[right])):
        raise ValueError("Noise pairing differs")
    rows=[]
    for label,m in (("all",scene>=0),("low_suburban",scene==2),("low_urban",scene==5)):
        ix=m[left]
        i,j=left[ix],right[ix]
        for key,t in truth.items():
            q,p=held[key],fitted[key]
            row=dict(side=side,seed=suffix or "A",scene=label,metric=key,n=int(m.sum()),pairs=len(i))
            for name,signal in (("oracle",t),("held",q),("seen",p)):
                fix,harm,net=decisions(signal[m],hit[m])
                row.update({name+"_fix":fix,name+"_harm":harm,name+"_net":net})
            for name,signal in (("held",q),("seen",p)):
                row[name+"_rho"]=correlation(signal[m],t[m])
                row[name+"_redraw_rho"]=correlation(signal[i]-signal[j],t[i]-t[j])
            rows.append(row)
    check=b.read(folder/"receiver.json")["all"]
    if [rows[0]["held_fix"],rows[0]["held_harm"]]!=[check["fixed"],check["lost"]]:
        raise ValueError("Recomputed source actions differ from pre-test calibration")
    return rows


if __name__=="__main__":
    torch.set_num_threads(3)
    side=sys.argv[1]
    if side not in b.SIDES:
        raise ValueError("Wrong side")
    if side=="wisig":
        import rx_run
        rx_run.bind()
    print(json.dumps([r for d in ("","B","C") for r in analyze(side,d)]))
