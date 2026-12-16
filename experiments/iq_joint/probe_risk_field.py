"""Held source diagnostic for calibrated risk. No test waveforms or labels."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from risk_field import observations, RiskNet, ARMS, energy
from export_unified_g import native_model, policy
from export_long import held
from coherent_consensus import phase_tie
from probe_unified_g import source_reader
from iq_inverse import power, delay
from bindings import VIEWS,read
from risk_field_run import metadata


@torch.inference_mode()
def probe(side,base,parent,root,refs,readers,stats,output):
    score=source_reader(side,readers,stats)
    y,trace=held(base,side)
    with np.load(refs/(side+"-ref.npz"),allow_pickle=False) as d:
        if str(d["side"])!=side:
            raise ValueError("Wrong diagnostic side")
        x=torch.from_numpy(d["x"]).repeat(6,1)
        s=torch.from_numpy(d["s"])
    for col,w in ((11,s),(12,y-s)):
        torch.testing.assert_close(trace[...,col],power(w).reshape(len(y),-1,64).mean(2),rtol=2.e-5,atol=2.e-6)
    net=native_model(side,"PM0",parent).cuda()
    chunks=[observations(net,v.cuda()) for v in y.split(12)]
    a,delta,feat,size,gap=[torch.cat(q).cpu() for q in zip(*chunks,strict=True)]
    target=x if side=="wisig" else phase_tie(a,x,torch.zeros(len(x),1))[0]
    # SNR bins describe the received frame. Only the supervised noise field
    # is aligned to the recovery frame, exactly as in risk_field_run.prepare.
    noise_field=energy(delay(y-s,-24)) if side=="wisig" else trace[...,12]
    noise=trace[...,12].mean(1)
    signal=trace[...,11].mean(1)
    snr=10*(signal/noise.clamp_min(1.e-10)).log10()
    levels={"below10":snr<10,"10to20":(snr>=10)&(snr<20),"atleast20":snr>=20}
    teacher=score(x)
    truth=teacher.argmax(1)
    original=score(a).argmax(1)==truth
    base_error=power(a-target).reshape(len(x),-1,64).mean(2)
    with output.open("x",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["side","key","scene","n","agree","fixed","damaged","kl","alpha","sigma",
                         "mse","mse_gain","fraction_blocks_harmed","noise_log_mae"])
        for key in ("O7","PM0",*ARMS):
            sigma=log_err=None
            if key in ARMS:
                directory=root/side/key
                m=read(directory/"frozen.json")
                if any(k not in m or m[k]!=v for k,v in metadata(side,key).items()):
                    raise ValueError("Wrong side or risk configuration")
                model=RiskNet(key).eval()
                weights=torch.load(directory/"final.pt",map_location="cpu",weights_only=True)
                model.load_state_dict({k[5:]:v for k,v in weights.items() if k.startswith("risk.")})
                predicted=model(feat)
                alpha,sigma=model.rule(predicted,size,gap)
                if not model.packet:
                    alpha=F.interpolate(alpha[:,None],size=y.size(1),mode="linear",align_corners=False).squeeze(1)
                expected=noise_field.mean(1,True) if model.packet else noise_field
                log_err=(6*predicted[...,2].mean(0)-expected.clamp_min(1.e-7).log()).abs()
                z=a+alpha*delta
                restored=native_model(side,key,root).cuda()
                torch.testing.assert_close(z[:4],restored(y[:4].cuda()).cpu(),atol=2.e-5,rtol=1.e-4)
                del restored,weights
            else:
                alpha=torch.full((len(x),1),float(key=="PM0"))
                z=a+alpha*delta
            scores=score(z)
            agreement=scores.argmax(1)==truth
            kl=F.kl_div(scores.log_softmax(1),teacher.softmax(1),reduction="none").sum(1)
            error=power(z-target).reshape(len(x),-1,64).mean(2)
            for name,idx in [("six",slice(None)),*levels.items(),
                             *((v,slice(i*50,i*50+50)) for i,v in enumerate(VIEWS[1:]))]:
                if not len(z[idx]):
                    continue
                writer.writerow([side,key,name,len(z[idx]),int(agreement[idx].sum()),
                        int((agreement&~original)[idx].sum()),int((original&~agreement)[idx].sum()),
                        float(kl[idx].mean()),float(alpha[idx].mean()),
                        "" if sigma is None else float(sigma[idx].mean()),float(error[idx].mean()),
                        float((base_error-error)[idx].mean()),float((error>base_error)[idx].float().mean()),
                        "" if log_err is None else float(log_err[idx].mean())])
            stream.flush()
            print(side,key,int(agreement.sum()),float(alpha.mean()),flush=True)


if __name__=="__main__":
    policy()
    probe(sys.argv[1],*map(Path,sys.argv[2:]))
