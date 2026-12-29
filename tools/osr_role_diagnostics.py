"""Truth-side three-state error attribution on completed WiSig tables. No rule fitting."""
import json
from pathlib import Path
import numpy as np

from experiments.osr import three_state_verifier as model


def audit(root,cfg):
    read=lambda f:json.loads(f.read_text(encoding="utf8"))
    status=read(root/"summary/status.json")
    assert status["complete"] and status["queries"]==1728 and status["predictions"]==4
    n=cfg["stages"][-1]
    with np.load(root/"osr"/f"pred-{n}.npz",allow_pickle=False) as d:
        assert str(d["split"])==cfg["splits"][-1]
        ids,p,actual,arms,names=d["ids"],d["y"],d["score"],list(d["arms"]),d["names"]
    truth=read(root.parent/cfg["reference_run"]/"private/truth.json")
    roster=truth["roster"]
    lookup={q["id"]:q for q in truth["queries"]}
    assert roster[:n]==list(names) and len(set(ids))==len(ids)==len(lookup)==1728 and set(ids)==set(lookup)
    y=np.array([lookup[i]["y"] for i in ids])
    day=np.array([lookup[i]["day"] for i in ids])
    assert len(np.unique(day))==2
    report=dict(three_devices=[],three_extremes=[])
    events=[]
    for label,key,fs,ps in (("current","pagr_ref","",""),("historical","dura_plane","dura-","dura_")):
        with np.load(root/"osr"/f"{fs}state-{n}.npz",allow_pickle=False) as d:
            assert d["version"]==model.SPACE and np.array_equal(d["names"],names)
            prior,mean,cov=model.unpack(d["cuts"][-1])
        with np.load(root.parent/cfg[key]/"osr"/f"choices-{n}.npz",allow_pickle=False) as d:
            assert np.array_equal(d["ids"],ids) and np.array_equal(d["names"],names)
            z=d["predictive"][:,:6]
        x=model.features(z)[np.arange(len(y)),p]
        def col(k):
            return actual[:,arms.index(ps+k)]
        logp=model.densities(x,mean[0],cov[0])
        score=model.combine(logp,prior[0])[0]
        np.testing.assert_allclose(score,col("mixture"),atol=1.e-8)
        posterior=model.posterior(logp,prior[0])
        high=(1.-posterior[:,2])>=.9
        accepted=col("birth_mixture")>=0
        # Squared Mahalanobis distance, with no distributional cutoff or feedback to the predictor.
        diff=x[:,None,:]-mean[0]
        d2=np.einsum("nki,kij,nkj->nk",diff,np.linalg.inv(cov[0]),diff)
        for role,region in (("hit",p==y),("wrong",(y<n)&(p!=y)),("foreign",y>=n)):
            for group,mask in (("all",region),("high",region&high),("not_high",region&~high)):
                if not mask.any():
                    continue
                report["three_extremes"].append(dict(frontend=label,role=role,group=group,
                   count=int(mask.sum()),accepted=int((mask&accepted).sum()),
                   hit_larger=int((posterior[mask,0]>posterior[mask,1]).sum()),
                   nearest_sq=float(np.median(d2[mask].min(1))),
                   hit_sq=float(np.median(d2[mask,0])),wrong_sq=float(np.median(d2[mask,1])),
                   unknown_sq=float(np.median(d2[mask,2]))))
        events.append(high&(y>=n))
        for t in range(n,len(roster)):
            region=y==t
            selected=region&high
            votes=np.bincount(p[selected],minlength=n)
            days=[int((selected&(day==d)).sum()) for d in np.unique(day)]
            report["three_devices"].append(dict(frontend=label,tx=roster[t],count=int(region.sum()),
                    high=int(selected.sum()),accepted=int((region&accepted).sum()),
                    high_accepted=int((selected&accepted).sum()),first=days[0],second=days[1],
                    main_name=names[votes.argmax()] if votes.sum() else "",main_count=int(votes.max())))
    report["three_overlap"]=[dict(current=int(events[0].sum()),historical=int(events[1].sum()),
                                  both=int((events[0]&events[1]).sum()))]
    return report


if __name__=="__main__":
    cfg=json.loads(Path("configs/osr_aligned_166.json").read_text(encoding="utf8"))
    print(json.dumps(audit(Path.cwd().parents[1]/"runs"/cfg["run_id"],cfg),allow_nan=False))
