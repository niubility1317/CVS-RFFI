"""Source-only branch interventions on 300 unused packets. No target data or TX labels."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from torch.nn import functional as F
import detail_residual_run as r
from detail_residual import Recovery,render_pair
from fingerprint_preserve import FrozenReadout,margin,SEQ,TIME,PA,RESPONSE,TF
from fit import load,policy
from sample_field import rms

b=r.b
BRANCHES=(("sequence",SEQ),("time",TIME),("PA",PA),("response",RESPONSE),("TF",TF))


@torch.no_grad()
def run(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    source=b.source_parent(side)/"R0"
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    x=b.tensor(b.roles(side,"U_s")[0][ids])
    x=x/rms(x)
    for i in (0,):
        key="LDR"+str(i)
        root=b.RUNS/r.RUN/side/key
        meta=b.read(root/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,key).items())
        model=load(root/"final.pt",Recovery(key,b.N[side])).eval().requires_grad_(False)
        physical=model.parent.cuda()
    ref,exact,_=b.get_reader(side)
    watch=r.FrozenStudy("FG04")
    watch.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    total=[]
    for view in b.VIEWS[1:]:
        arr=np.load(source/(view+".npy"),mmap_mode="r",allow_pickle=False)
        assert arr.shape==(300,2 if side=="wisig" else 4,b.N[side])
        records={}
        for start in range(0,len(x),24):
            ix=slice(start,start+24)
            y=b.tensor(arr[ix,0])
            clean=reader(exact(x[ix]))
            lab=clean[0].argmax(1)
            a,c=render_pair(*physical.proposals(y))
            signal=b.tensor(arr[ix,1])
            quiet,_=render_pair(*physical.proposals(signal))
            cur=reader(exact(a))
            original=cur[0].argmax(1)==lab
            for key,donor in [("clean",clean),("signal",reader(exact(signal))),
                              ("restored_signal",reader(exact(quiet))),
                              ("raw",reader(exact(y))),("NRW25",reader(exact(c)))]:
                clean_delta=clean[1]-cur[1]
                pred=donor[0].argmax(1)==lab
                for name,layers in [("sequence",[SEQ]),("PA",[PA]),("sequence_PA",[SEQ,PA]),
                                    ("sequence_PA_response",[SEQ,PA,RESPONSE]),
                                    ("sequence_PA_response_TF",[SEQ,PA,RESPONSE,TF]),("joint",[])]:
                    delta=(donor[2][:,:,layers]-cur[2][:,:,layers]).sum(2).mean(1) if layers else donor[1]-cur[1]
                    h=cur[1]+delta
                    change=reader.r.classify_features(h)
                    match=change.argmax(1)==lab
                    if not layers:
                        assert torch.equal(match,pred)
                    projection=(delta*clean_delta).sum(1)
                    excess=(2*projection-delta.square().sum(1))/clean_delta.square().sum(1).clamp_min(.000001)
                    distance=1-F.cosine_similarity(h,clean[1],dim=1)
                    z=torch.stack((original,match,~original&match,original&~match,pred,excess,distance),1)
                    records.setdefault((key,name),[]).append(z.cpu())
        for (key,name),pieces in records.items():
            z=torch.cat(pieces).double()
            assert z.isfinite().all() and len(z)==300
            prior,match,fix,harm,donor_count,projection,dist=z.sum(0).tolist()
            total.append(dict(side=side,scene=view,donor=key,layer=name,n=300,prior=int(prior),
                              agree=int(match),fix=int(fix),harm=int(harm),net=int(fix-harm),
                              donor_agree=int(donor_count),relative_error_gain=projection/300,
                              joint_distance=dist/300))
    reader.close()
    watch.end_reader(ref)
    print(json.dumps(total,allow_nan=False))


if __name__=="__main__":
    policy()
    run(sys.argv[1])
