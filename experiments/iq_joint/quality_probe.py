"""Offline diagnostics only. Each packet is from the held-out source bank."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from export_long import held, read_continuation, policy
from iq_inverse import power
from path_n5 import scaled_targets


def projection(base, target, y, group, spectral, held_out, complex_gain):
    # The same basis y - base is used in each comparison. No fitted model.
    def arrange(a):
        if spectral:
            a=torch.fft.fft(a.reshape(len(a),-1,64),norm="ortho")
        return a.reshape(len(a),-1,group//2,2)
    e=arrange(target-base)
    d=arrange(y-base)
    numer=(d.conj()*e).sum(-2,keepdim=True)
    denom=power(d).sum(-2,keepdim=True)
    if held_out:
        # Even and odd positions serve as each other's coefficient donors.
        numer,denom=numer.flip(-1),denom.flip(-1)
    else:
        numer,denom=numer.sum(-1,True),denom.sum(-1,True)
    a=numer/(denom+1e-5)
    a=a.real.clamp(-.5,.5)+(1j*a.imag.clamp(-.5,.5) if complex_gain else 0.)
    return power(e-a*d).mean((1,2,3))


def intervene(model,y,q):
    hook=model.path.head.register_forward_hook(lambda *_:q.transpose(1,2))
    try:
        return model(y,aux=True)[:2]
    finally:
        hook.remove()


def summarize(v):
    return v.double().mean().item()


@torch.inference_mode()
def run(folder,refs,writer):
    for side in ("wisig","lora"):
        y,tr=held(folder,side)
        y=y.cuda()
        q=scaled_targets(tr.cuda())[...,[11,12,14,15]]
        with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as f:
            if str(f["side"])!=side:
                raise ValueError("Wrong reference domain")
            signal=torch.from_numpy(f["s"]).cuda()
            target=torch.from_numpy(f["x"]).cuda().repeat(6,1) if side=="wisig" else signal
        for j,v in ((11,signal),(12,y-signal)):
            torch.testing.assert_close(tr[...,j].cuda(),power(v).reshape(len(y),-1,64).mean(-1),
                rtol=3e-5,atol=3e-6)
        for arm in ("O4","O5","O6","O7"):
            model=read_continuation(folder,side,arm).cuda()
            buf={}
            def put(k,*args):
                buf.setdefault(k,[]).append(torch.stack(args,dim=-1))
            predicted=torch.cat([model.training_parts(t)[-1] for t in y.split(12)])
            donor=predicted.reshape(6,50,*q.shape[1:])
            cases={"estimated":predicted, "exact":q,
                   "other_in_scene":donor.roll(1,1).reshape_as(q),
                   "other_scene_same_packet":donor.roll(3,0).reshape_as(q),
                   "zero":torch.zeros_like(q)}
            for i in range(0,len(y),12):
                sl=slice(i,i+12)
                yb,rx,tgt=y[sl],signal[sl],target[sl]
                z,s,_=model(yb,aux=True)
                def errors(k,out,est):
                    put(k,power(out-tgt).mean(1),power(est-rx).mean(1),power(out-z).mean(1),
                        power(est-s).mean(1),power(z).mean(1))
                errors("default",z,s)
                errors("no_path",*model(yb,aux=True,omit="path")[:2])
                for key,items in cases.items():
                    out,est=intervene(model,yb,items[sl])
                    if key=="estimated":
                        torch.testing.assert_close(out,z,rtol=1e-4,atol=1e-5)
                    errors(key,out,est)
                for spec in (False,True):
                    for g in (16,64):
                        for cv in (False,True):
                            for cm in (False,True):
                                val=projection(s,rx,yb,g,spec,cv,cm)
                                label=f"{'fft' if spec else 'time'}{g}_{'cross' if cv else 'known'}_{'complex' if cm else 'real'}"
                                put(label,val)
            rows={k:torch.cat(v) for k,v in buf.items()}
            for scene in range(7):
                sl=slice(None) if scene==6 else slice(50*scene,50*(scene+1))
                base=rows["default"][sl]
                path=rows["no_path"][sl][:,2].mean()
                for k,data in rows.items():
                    vec=data[sl]
                    pre=vec[:,1] if vec.shape[1]>1 else vec[:,0]
                    fields=[""]*3
                    if vec.shape[1]>1:
                        fields=[100*(summarize(vec[:,0])/summarize(base[:,0])-1),
                                100*(summarize(vec[:,2])/summarize(base[:,4]))**.5,
                                100*(summarize(vec[:,2])/path.item())**.5]
                    writer.writerow([side,arm,scene if scene<6 else "all",k,len(vec),summarize(pre),
                        100*(summarize(pre)/summarize(base[:,1])-1),*fields])
            print(side,arm,"complete",flush=True)


if __name__=="__main__":
    policy()
    folder,refs=map(Path,sys.argv[1:])
    with (refs/"interventions.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","arm","scene","intervention","n","rx_mse","rx_error_change_pct",
                    "output_error_change_pct","rms_edit_pct","edit_vs_full_path_pct"])
        run(folder,refs,w)
