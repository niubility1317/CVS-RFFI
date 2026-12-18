"""Post-fit source analysis only. Each row is scored by its held receiver fold."""
import os,sys,json
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
release=Path(sys.argv[1])
sys.path.insert(0,str(release))
import torch
import step_response as m
import replay_correction_run as run

torch.set_num_threads(2)
torch.set_grad_enabled(False)
rows=[]
for side in ("lora","wisig"):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    banks,counts=run.original.bank(side)
    for key in run.ARMS[::8]:
        p=run.b.RUNS/run.RUN/side/key
        meta=run.b.read(p/"frozen.json")
        assert all(meta[k]==v for k,v in run.metadata(side,key).items())
        trained=torch.load(str(p/"final.pt"),map_location="cpu",mmap=True,weights_only=True)
        net=m.Curve().eval().requires_grad_(False)
        net.load_state_dict({k[5:]:v for k,v in trained.items() if k.startswith("head.")},strict=True)
        records=[]
        for x,t,info,iq,extra,avp in banks:
            ref,raw,points,impact=m.unpack(t,extra)
            hit=points[:,1:,:,0].bool()
            missing=~avp&~raw[:,0,0].bool()&~ref[:,0,0].bool()
            positive=hit[:,:,1:].flatten(1).any(1)
            old=hit[:,:,-1].any(1)
            negative=hit[:,:,0].any(1)
            only_neg=missing&negative&~positive
            only_short=missing&positive&~old
            out=[]
            for j in range(0,len(x),200):
                sl=slice(j,j+200)
                score,eff,_=net(x[sl],iq[sl])
                rx=info[sl,1]
                q=torch.arange(len(rx))
                score=score[rx,q,1:]
                out.append((m.nd.expected(score)[0],eff[rx,q,1:,0].tanh()))
            v,eff=(torch.cat(xs) for xs in zip(*out,strict=True))
            assert torch.isfinite(v).all() and torch.isfinite(eff).all()
            best,choice=v.max(2)
            enabled=best>0
            mask_hit=hit.gather(2,choice[:,:,None]).squeeze(2)&enabled
            winner=best.argmax(1)
            top=mask_hit.gather(1,winner[:,None]).squeeze(1)
            chosen=enabled.any(1)
            neg=enabled&(choice==0)
            short=enabled&(choice>0)&(choice<3)
            lost=ref[:,0,0].bool()&chosen&~top
            fixed=~ref[:,0,0].bool()&top
            labels=impact[:,1:,0]
            displacement=(eff-labels).square().mean(1)
            zero=labels.square().mean(1)
            # The same-shard IDs for the six paired observations are explicit.
            code=info[:,2]
            left=(code<6).nonzero().flatten()
            right=((code>=18)&(code<24)).nonzero().flatten()
            def ordered(ix):
                return ix[(info[ix,0]*25+code[ix]).argsort()]
            left,right=ordered(left),ordered(right)
            assert torch.equal(info[left]+info.new_tensor([0,0,18,0]),info[right])
            true=labels[left]-labels[right]
            pred=eff[left]-eff[right]
            compared=torch.zeros(len(x))
            same=torch.zeros_like(compared)
            compared[left]=(true!=0).float().sum(1)
            same[left]=((true*pred)>0).float().sum(1)
            fields=dict(n=torch.ones(len(x)),missed=missing,reachable=missing&(negative|positive),
                        only_negative=only_neg,only_short=only_short,
                        neg_proposed=only_neg&neg.any(1),negative_reached=only_neg&(neg&hit[:,:,0]).any(1),
                        short_reached=only_short&(short&mask_hit).any(1),negative_first=only_neg&top,
                        any_reached=missing&mask_hit.any(1),top_reached=missing&top,
                        active=chosen,top_fixed=fixed,top_lost=lost,all_negative=neg.any(1),
                        zero_error=zero,estimate_error=displacement,paired_nonzero=compared,paired_agree=same)
            names=list(fields)
            records.append((info[:,3],torch.stack(list(fields.values()),1).double()))
        scene,values=(torch.cat(t) for t in zip(*records,strict=True))
        for j in range(-1,7):
            keep=scene==j if j!=6 else scene>=0
            row=dict(zip(names,values[keep].sum(0).tolist()))
            if j!=6:
                assert row["only_negative"]==counts["step_response"][str(j)]["only_negative"]
            rows.append(dict(side=side,lead=key,scene=j,**row))
print(json.dumps(rows))
