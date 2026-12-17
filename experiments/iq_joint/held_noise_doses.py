"""Local source-only intervention on held packets. No fitting, no TX identity labels."""
import csv
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from export_long import held
from export_unified_g import native_model,policy
from probe_pamf_layers import Readout
from iq_inverse import power


def rms(z):
    return power(z).mean(1,True).sqrt().clamp_min(1.e-8)


def held_observations(side,baseline,refs):
    y,trace=held(baseline,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Mismatched simulator source")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    n=y-s
    g=torch.Generator().manual_seed(2026122301)
    eps=torch.randn(n.shape,generator=g,dtype=n.dtype)
    # Same underlying packet across scenes. Exchange the noise shape, preserving received noise RMS.
    across=n.roll(50,0)
    return dict(clean=x,channel=s,half=s+.5*n,observed=y,
                independent=s+rms(n)*eps/rms(eps),cross_scene=s+rms(n)*across/rms(across))


@torch.inference_mode()
def study(side,baseline,refs,readers,stats,folder,key,out):
    start=time.monotonic()
    inputs=held_observations(side,baseline,refs)
    reader=Readout(side,readers)
    before={k:v.detach().clone() for k,v in reader.f.state_dict().items()}
    net=native_model(side,key,folder).eval().requires_grad_(False).cuda()
    if side=="lora":
        sys.path.insert(0,str(stats/"Joint"))
        from identify import lora_features
        with np.load(stats/"lora-stats.npz",allow_pickle=False) as d:
            median,scale=d["median"],d["scale"]
    def encode(q):
        data=(torch.view_as_real(q).transpose(1,2).contiguous() if side=="wisig" else
              torch.from_numpy(lora_features(q.numpy(),median,scale)))
        all_logits,all_h=[],[]
        for part in data.split(10):
            h=reader.encode(part)["joint"]
            logits=reader.f(part)
            torch.testing.assert_close(reader.logits(h),logits,atol=4.e-5,rtol=1.e-4)
            all_logits.append(logits)
            all_h.append(h)
        return torch.cat(all_logits),torch.cat(all_h)
    result=[]
    with torch.jit.optimized_execution(False):
        teacher,embedding=encode(inputs["clean"])
        label=teacher.argmax(1)
        for condition,y in inputs.items():
            obs=y[:50] if condition=="clean" else y
            z=torch.cat([net(t.cuda()).cpu() for t in obs.split(16)])
            if condition=="clean":
                z=z.repeat(6,1)
            raw,_=encode(y)
            scores,h=encode(z)
            correct=scores.argmax(1)==label
            direct=raw.argmax(1)==label
            cos=F.cosine_similarity(h,embedding)
            edit=(rms(z-y)/rms(y)).flatten()
            if condition=="observed":
                original=(z,h,scores.argmax(1))
            for group,span in (("all",slice(0,50 if condition=="clean" else 300)),
                               ("low_suburban",slice(100,150)),("low_urban",slice(250,300))):
                if condition=="clean" and group!="all":
                    continue
                row=dict(side=side,version=key,condition=condition,group=group,n=len(correct[span]),
                         direct=int(direct[span].sum()),restored=int(correct[span].sum()),
                         lost=int((direct&~correct)[span].sum()),found=int((~direct&correct)[span].sum()),
                         joint_cosine=float(cos[span].mean()),median_edit_pct=100*float(edit[span].median()))
                if condition in ("independent","cross_scene"):
                    orig,orig_h,choice=original
                    row.update(same_choice=int((choice==scores.argmax(1))[span].sum()),
                               cross_cosine=float(F.cosine_similarity(orig_h,h)[span].mean()),
                               noise_response=float((rms(z-orig)/rms(y-inputs["observed"]))[span].median()))
                result.append(row)
    if any(not torch.equal(v,before[k]) for k,v in reader.f.state_dict().items()):
        raise ValueError("Modified reader")
    for r in result:
        if r["restored"]-r["direct"]!=r["found"]-r["lost"]:
            raise ValueError("Incorrect pairing")
    with out.open("x",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(result[-1].keys()))
        writer.writeheader()
        writer.writerows(result)
    print("DOSES",side,key,len(result),len(before),round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    policy()
    study(sys.argv[1],*map(Path,sys.argv[2:7]),sys.argv[7],Path(sys.argv[8]))
