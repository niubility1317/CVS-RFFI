"""Post-score diagnostic. Read only fully scored, matching prediction panels on N607."""
import json
import sys
import numpy as np
from bindings import SIM, RUNS, SPLITS, VIEWS, read
from score_coordinate_seeds import HISTORY
from score import load, validate
from predict import modes

RUN_MAP = {"83":"20261217-phase1-iq-coordinate-fusion-wisig-lora-m34-r83","84":"20261217-phase1-iq-coordinate-seeds-wisig-lora-m68-r84","87":"20261217-phase1-iq-branch-impact-wisig-lora-m26-r87","88":"20261217-phase1-iq-branch-replicas-wisig-lora-m52-r88","89":"20261217-phase1-iq-sample-sensitivity-wisig-lora-m24-r89","90":"20261217-phase1-iq-sample-replicas-wisig-lora-m48-r90","91":"20261217-phase1-iq-noise-reentry-lag64-wisig-lora-m32-r91","92":"20261217-phase1-iq-noise-response-wisig-lora-m32-r92","93":"20261218-phase1-iq-identity-repair-wisig-lora-m16-r93"}
sys.path.insert(0, str(SIM))
from experiments.pamf_lora_main.data import TARGET
meta=read(HISTORY/"config.json")


def folder(side,arm):
    if arm=="TC1":
        return ((HISTORY/"scores"/meta["mapping"][arm]) if side=="lora" else
                RUNS/meta["wisig_mapping"][arm])/side/arm
    k={"CFX":83,"BIP":87,"SFD":89,"NRE":91,"NRT":92,"IDP":93}[arm[:3]]
    if arm[-1] in "BC":
        k+=1
    run=RUN_MAP[str(k)]
    dest=RUNS/run
    if side=="lora":
        dest=RUNS/(run+"-scores")
        if k==83:
            dest=dest/"scores"/run
    return dest/side/arm


def audit(side):
    group=SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    direct,truth,strata=load(folder(side,"TC1"),side,"TC1",HISTORY/"official-target.zip")
    raw=direct[:,:,0]==truth
    _,ids=validate(folder(side,"TC1"),side,"TC1",group)
    banks={}
    def hit(arm):
        if arm in banks:
            return banks[arm]
        dest=folder(side,arm)
        record=read(dest/"metrics.json")
        assert record["side"]==side and record["arm"]==arm
        a,ii=validate(dest,side,arm,group)
        assert all(np.array_equal(ids[k],ii[k]) for k in ids) and np.array_equal(direct[:,:,0],a[:,:,0])
        h=a[:,:,modes(arm).index("restored")]==truth
        assert all(int(h[i].sum())==record["summary"][v]["restored"]["correct"] for i,v in enumerate(VIEWS))
        banks[arm]=h
        return h
    repeat=lambda k:np.stack([hit(k+t) for t in ("","B","C")])
    s=repeat("SFD11")
    base=repeat("BIP12")
    cf=repeat("CFX5")
    prev=np.logical_or.reduce([hit("TC1"),cf[0],base[0],*[hit("SFD"+str(j)) for j in range(12)]])
    nre=np.logical_or.reduce([hit("NRE"+str(j)) for j in range(16)])
    nrt=np.logical_or.reduce([hit("NRT"+str(j)) for j in range(16)])
    allpool=prev|nre|nrt
    new=np.stack([hit("IDP"+str(i)) for i in range(8)])
    masks={"all":np.ones_like(truth,bool)}
    for name in ("rx","day"):
        if name in strata:
            for v in np.unique(strata[name]):
                masks[name+"-"+str(v)]=strata[name]==v
    rows=[]
    for scene,view in [("six",slice(1,None))]+[(v,slice(i,i+1)) for i,v in enumerate(VIEWS) if i]:
        for split,mask in masks.items():
            for population,subset in (("harm",raw[view]),("miss",~raw[view])):
                eligible=mask&raw[0]&subset
                loss=eligible&~s[0,view]
                common=eligible&~s[:,view].any(0)
                count=lambda a:int(a.sum())
                r=dict(side=side,scene=scene,split=split,population=population,eligible=count(eligible),
                       lost_A=count(loss),lost_ABC=count(common),also_TC1=count(common&~hit("TC1")[view]),
                       also_all_CFX_BIP=count(common&~cf[:,view].any(0)&~base[:,view].any(0)))
                for name,m in (("early",prev),("NRE",nre),("NRT",nrt),("union",allpool)):
                    r[name+"_cover"]=count(common&m[view])
                r["no_candidate"]=count(common&~allpool[view])
                gap=common&~allpool[view]
                vote=new[:,view].sum(0)
                r["extra_any"]=count(gap&(vote>0))
                r["extra_all"]=count(gap&(vote==8))
                r["still_uncovered"]=count(gap&(vote==0))
                r["all_new_lose_vs_SFD11_A"]=count(eligible&s[0,view]&(vote==0))
                for i in range(8):
                    r["novel_IDP"+str(i)]=count(gap&new[i,view])
                assert r["no_candidate"]+r["union_cover"]==r["lost_ABC"]
                assert r["extra_any"]+r["still_uncovered"]==r["no_candidate"]
                rows.append(r)
    return rows

print(json.dumps(audit("wisig")+audit("lora")))
