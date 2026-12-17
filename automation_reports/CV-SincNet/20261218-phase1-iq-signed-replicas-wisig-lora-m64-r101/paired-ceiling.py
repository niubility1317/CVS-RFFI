"""Analyze measured source-U actions. No target, waveform, reader or model."""
import sys,json,torch
from pathlib import Path
torch.set_num_threads(2)
out=[]
for side in ("wisig","lora"):
    src=Path(sys.argv[1])/side
    values=[]
    for j in range(8):
        q=torch.load(src/f"shard{j}.pt",weights_only=True,map_location="cpu")
        assert q["index"]==j and q["meta"]["side"]==side and q["meta"]["stage"]=="AVP0"
        _,target,info,prior=q["data"]
        event=target[...,0].long()
        assert event.shape==(10000,20) and not ((event==1)&prior[:,None]).any() and not ((event==2)&~prior[:,None]).any()
        values.append((info,prior,(event==1).long()-(event==2).long()))
    info,prior,gains=[torch.cat(t) for t in zip(*values)]
    packet,rx,code,view=info.unbind(1)
    a=torch.where(code<6)[0]
    b=torch.where((code>=18)&(code<24))[0]
    a=a[(packet[a]*25+code[a]).argsort()]
    b=b[(packet[b]*25+code[b]).argsort()]
    assert len(a)==len(b)==19200 and packet[a].unique().numel()==3200
    assert torch.equal(info[a]+info.new_tensor([0,0,18,0]),info[b])
    assert torch.equal(view[a].reshape(-1,6).sort(1).values,torch.arange(6).expand(3200,-1))
    x,y=gains[a],gains[b]
    fix0=x.max(1).values.clamp_min(0)
    fix1=y.max(1).values.clamp_min(0)
    independent=fix0+fix1
    shared=(x+y).max(1).values.clamp_min(0)
    def keep(m,n):return (m.max(2).values.clamp_min(0)+n.max(2).values.clamp_min(0)).max(1).values
    family=keep(x.reshape(-1,5,4),y.reshape(-1,5,4))
    scale=keep(x.reshape(-1,5,4).transpose(1,2),y.reshape(-1,5,4).transpose(1,2))
    assert (independent>=family).all() and (independent>=scale).all() and (independent-shared<=1).all()
    for v in range(-1,6):
        for kind,cond in [("all",torch.ones_like(a,dtype=torch.bool)),("both_wrong",~prior[a]&~prior[b]),
                          ("one_wrong",prior[a]^prior[b]),("both_match",prior[a]&prior[b])]:
            mask=cond if v<0 else cond&(view[a]==v)
            n=lambda z:int(z[mask].sum())
            out.append(dict(side=side,view=v,prior=kind,pairs=int(mask.sum()),
                            mismatch=n((~prior[a]).long()+(~prior[b]).long()),independent=n(independent),
                            shared_index=n(shared),loss_index=n(independent-shared),
                            loss_family=n(independent-family),loss_scale=n(independent-scale),
                            opposite=n(((x*y)<0).any(1)),both_possible=n(fix0*fix1)))
print(json.dumps(out))
