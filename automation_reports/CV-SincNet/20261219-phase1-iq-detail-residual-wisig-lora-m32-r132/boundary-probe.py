"""Post-fit directional probe on source U only. Both references use frozen PAMF decisions."""
import json,sys,torch
from torch.nn import functional as F
import detail_residual_run as r
from detail_residual import Recovery,rms
from fingerprint_preserve import margin
from fit import load,policy

b=r.b


@torch.no_grad()
def run(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    root=b.RUNS/r.RUN/side/"LDR12"
    meta=b.read(root/"frozen.json")
    assert all(meta[k]==v for k,v in r.metadata(side,"LDR12").items())
    net=load(root/"final.pt",Recovery("LDR12",b.N[side])).editor.cuda().eval().requires_grad_(False)
    parts,_=r.bank(side)
    ref,exact,_=b.get_reader(side)
    watch=r.FrozenStudy("FG04")
    watch.begin_reader(ref)
    saved=[]
    for values,(left,right,_) in parts:
        for ix in torch.cat((left,right)).split(50):
            y,a,c=[t[ix].cuda() for t in values[:3]]
            teacher,anchor,other=[values[k][ix].cuda() for k in (5,9,10)]
            target=teacher.argmax(1)
            state=r.strata(target,anchor,other)
            top=anchor.argmax(1)
            first=margin(anchor,top)
            delta,_=net(y,a,c)
            size=(rms(delta)/rms(a)).flatten()
            fields=[state,top,target,first,margin(teacher,target),size]
            for amount in (-1.,.25,1.):
                logits,_=b.forward(ref,exact(a+amount*delta),side)
                fields.extend([logits.argmax(1),margin(logits,top),margin(logits,target)])
            saved.append(torch.stack(fields,1).cpu())
    watch.end_reader(ref)
    z=torch.cat(saved)
    assert z.shape==(21600,15) and z.isfinite().all()
    state,top,label,border,confidence,size=z[:,:6].T
    win=label==top
    rows=[]
    for tag,take in [('all',torch.ones_like(win)),('both_miss',state==0),
                     ('second_only',state==1),('first_only',state==2),('both_hit',state==3),
                     ('near',border<=1),('mid',(border>1)&(border<=3)),('far',border>3),
                     ('high_conf',confidence>=3)]:
        n=int(take.sum())
        assert n>0
        for i,t in enumerate((-1.,.25,1.)):
            pred,final,score=z[:,6+i*3:9+i*3].T
            hit=pred==label
            matrix=torch.bincount((top*b.CLASSES[side]+pred)[take&win&~hit].long(),minlength=b.CLASSES[side]**2)
            def count(v):
                return int((v&take).sum())
            rows.append(dict(side=side,subset=tag,strength=t,n=n,agree=count(win),corrected=count(~win&hit),
                             harmed=count(win&~hit),net=count(hit)-count(win),changed=count(pred!=top),
                             avg_size=float(size[take].mean()),avg_margin_change=float((final-border)[take].mean()),
                             margin_down=count(final<border),largest_loss=int(matrix.max()),
                             lost_from=int(matrix.argmax()//b.CLASSES[side]),lost_to=int(matrix.argmax()%b.CLASSES[side])))
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    run(sys.argv[1])
