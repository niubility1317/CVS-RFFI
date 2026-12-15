"""Split a local block before estimating the potential of post-fusion updates."""
import csv
import sys
from pathlib import Path
import numpy as np
import torch
from export_long import held,read_net,policy
from iq_inverse import delay,power
from repeat_fusion import repeated_reference, PERIOD


def compare(z,t,bases,g,cv,ridge=.04):
    # Shared real coefficients, bounded for conditioning. No target data used.
    def chunks(v):
        return v.reshape(len(z),-1,g//2,2)
    x=torch.stack([chunks(v) for v in bases],-1)
    x=torch.view_as_real(x).permute(0,1,3,2,5,4).flatten(3,4)
    b=torch.view_as_real(chunks(t-z)).transpose(2,3).flatten(3)[:,:,:,:,None]
    gram=x.transpose(-1,-2)@x
    rhs=x.transpose(-1,-2)@b
    if cv:
        gram,rhs=gram.flip(2),rhs.flip(2)
    else:
        gram,rhs=gram.sum(2,True),rhs.sum(2,True)
    penalty=torch.diag_embed(ridge*gram.diagonal(dim1=-2,dim2=-1)+g*1e-6)
    coeff=torch.linalg.solve(gram+penalty,rhs).clamp(-.5,.5)
    return ((b-x@coeff).square().mean((1,2,3,4))*2)


@torch.inference_mode()
def scan(weights,refs,writer):
    for side,k in (("wisig","Z0"),("lora","N5")):
        y=held(weights,side)[0].cuda()
        net=read_net(weights,side,k).cuda()
        with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as f:
            if str(f["side"])!=side:
                raise ValueError("Domain mismatch")
            target=torch.from_numpy(f["x"]).cuda().repeat(6,1) if side=="wisig" else torch.from_numpy(f["s"]).cuda()
        acc={}
        for i in range(0,len(y),12):
            obs=y[i:i+12]
            t=target[i:i+12]
            b,s,p=net.base.recover(obs,True,"",net.repeat)
            a,c=net.context.components(obs,b,p)
            z=b+a+c
            torch.testing.assert_close(z,net(obs))
            mix=p.softmax(1)[:,1:]
            residual=obs-s
            noise=residual+mix*(delay(residual,-24)-residual)
            repeated=repeated_reference(z,PERIOD[z.shape[-1]])[0]-z
            combos={"noise":[noise],"primary":[a],"secondary":[c],"joint":[a,c],
                    "total":[a+c],"repeat":[repeated],"signal":[z],"quadrature":[1j*z],
                    "energy_phase":[z,1j*z],"pair":[noise,repeated],"all":[a,c,noise,repeated],
                    "joint_energy":[a,c,z],"joint_noise":[a,c,noise],"joint_repeat":[a,c,repeated]}
            base=power(t-z).mean(1)
            for name,bases in combos.items():
                for g in (64,128,256):
                    for cv in (False,True):
                        err=compare(z,t,bases,g,cv)
                        acc.setdefault((name,g,cv),[]).append(torch.stack((err,base),1))
        for (key,g,cv),items in acc.items():
            e=torch.cat(items).double().cpu().numpy()
            assert np.isfinite(e).all()
            for j in range(7):
                arr=e if j==6 else e[j*50:j*50+50]
                a,b=arr.mean(0)
                writer.writerow([side,key,g,"cross" if cv else "known",j if j<6 else "all",
                                 len(arr),a,b,100*(1-a/b),sum(arr[:,0]<arr[:,1])])
        print(side,len(acc),flush=True)


if __name__=="__main__":
    policy()
    weights,refs=map(Path,sys.argv[1:])
    with (refs/"basis.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["side","basis","block","estimate","scene","n","mse","initial","error_drop_pct","improved"])
        scan(weights,refs,w)
