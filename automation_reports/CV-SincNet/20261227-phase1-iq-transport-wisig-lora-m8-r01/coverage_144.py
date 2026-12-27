"""Retrospective scorer of completed rows, never a selector or prediction input."""
import sys
import json
import numpy as np
import bindings as b
from score import validate,load
from score_coordinate_seeds import HISTORY

GROUPS = [('CGR', 8, '20261224-phase1-iq-cyclefield-wisig-lora-m16-r01'), ('RPA', 8, '20261224-phase1-iq-rampfield-wisig-lora-m16-r01'), ('PNF', 2, '20261224-phase1-iq-pairedfront-wisig-lora-m4-r01'), ('BVC', 2, '20261224-phase1-iq-biasfront-wisig-lora-m4-r01'), ('LRC', 2, '20261224-phase1-iq-localrisk-wisig-lora-m4-r01'), ('RCF', 2, '20261224-phase1-iq-rxfilter-wisig-lora-m4-r01'), ('FMC', 2, '20261224-phase1-iq-foldmask-wisig-lora-m4-r01'), ('NBD', 2, '20261224-phase1-iq-noisebias-wisig-lora-m4-r02'), ('SPC', 2, '20261224-phase1-iq-packetchoice-wisig-lora-m4-r01'), ('CSP', 2, '20261224-phase1-iq-conditionalchoice-wisig-lora-m4-r01'), ('XEQ', 4, '20261224-phase1-iq-transfer-eq-wisig-lora-m8-r01'), ('ECP', 3, '20261224-phase1-iq-edge-completion-wisig-lora-m6-r01'), ('PMR', 4, '20261224-phase1-iq-packet-memory-wisig-lora-m8-r01'), ('RLM', 4, '20261224-phase1-iq-relational-wave-wisig-lora-m8-r01'), ('RXT', 4, '20261224-phase1-iq-reader-transfer-wisig-lora-m8-r01'), ('PHC', 4, '20261224-phase1-iq-phase-projection-wisig-lora-m8-r01'), ('ORC', 4, '20261224-phase1-iq-coherent-phase-wisig-lora-m8-r01'), ('NRV', 4, '20261224-phase1-iq-repeat-risk-wisig-lora-m8-r01'), ('APS', 4, '20261224-phase1-iq-antithetic-wisig-lora-m8-r01'), ('RPG', 4, '20261224-phase1-iq-repairguard-wisig-lora-m8-r01'), ('SFQ', 4, '20261226-phase1-iq-frameguard-wisig-lora-m8-r01'), ('SFP', 3, '20261226-phase1-iq-framephase-wisig-lora-m6-r01'), ('WNR', 4, '20261226-phase1-iq-covariance-wisig-lora-m8-r01'), ('GMR', 3, '20261226-phase1-iq-groupmargin-wisig-lora-m6-r01'), ('NSE', 4, '20261226-phase1-iq-extrapolate-wisig-lora-m8-r01'), ('FNG', 4, '20261226-phase1-iq-fisher-wisig-lora-m8-r01'), ('FSV', 4, '20261226-phase1-iq-folded-wisig-lora-m8-r01'), ('JSP', 4, '20261226-phase1-iq-midpoint-wisig-lora-m8-r01'), ('FLV', 4, '20261226-phase1-iq-flow-wisig-lora-m8-r01'), ('SJR', 3, '20261226-phase1-iq-repeatmargin-wisig-lora-m6-r01'), ('DMX', 4, '20261226-phase1-iq-modecouple-wisig-lora-m8-r01'), ('OPR', 4, '20261227-phase1-iq-oddprobe-wisig-lora-m8-r01'), ('ZNT', 4, '20261227-phase1-iq-channelteacher-wisig-lora-m8-r01'), ('HPA', 4, '20261227-phase1-iq-hardware-wisig-lora-m8-r01'), ('SNG', 4, '20261227-phase1-iq-bandnoise-wisig-lora-m8-r01'), ('CMX', 4, '20261227-phase1-iq-cycleblend-wisig-lora-m8-r01'), ('PVS', 4, '20261227-phase1-iq-svdfront-wisig-lora-m8-r01'), ('PWB', 4, '20261227-phase1-iq-subspace-wisig-lora-m8-r01'), ('WCT', 4, '20261227-phase1-iq-transport-wisig-lora-m8-r01')]
BASE = "20261222-phase1-btf23-factor-wisig-lora-m48-r01"


def compare(side):
    sys.path.insert(0,str(b.SIM))
    from experiments.pamf_lora_main.data import TARGET
    groups = b.SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    parent = b.RUNS/BASE/side/"BTL1"
    old,ids = validate(parent,side,"BTL1",groups)
    preds,counts = [],[]
    for stem,n,run in GROUPS:
        root = b.RUNS/run
        if b.read(root/"finished.json")["rows"]!=2*n:
            raise ValueError("Incomplete two-sided trial")
        for j in range(n):
            key = stem+str(j+int(stem in ('SFP','GMR','SJR')))
            d = root/side/key
            candidate,order = validate(d,side,key,groups)
            if (not np.array_equal(old[:,:,0],candidate[:,:,0]) or
                    any(not np.array_equal(ids[k],order[k]) for k in groups)):
                raise ValueError("Different physical observations or raw column")
            preds.append(candidate[:,:,1].astype(np.int16))
            scores = b.read(d/"metrics.json")["summary"]
            counts.append([scores[v]["restored"]["correct"] for v in b.VIEWS])
    assert len(preds)==144
    _,truth,_ = load(parent,side,"BTL1",HISTORY/"official-target.zip" if side=="lora" else None)
    hits = np.stack(preds)==truth[None,None,:]
    if hits.sum(-1).tolist()!=counts:
        raise ValueError("Independent scores disagree with saved outputs")
    before = old[:,:,1]==truth
    raw = old[:,:,0]==truth
    if int(before[1:].sum())!={"wisig":159934,"lora":28442}[side]:
        raise ValueError("Changed reference")
    edges = np.cumsum([0]+[n for _,n,_ in GROUPS])
    assert edges[31]==112 and edges[-1]==144
    family = np.stack([hits[a:b].any(0) for a,b in zip(edges[:-1],edges[1:])])
    primary = np.stack([hits[i-1] for i in edges[32:]])
    records = []
    for j,v in enumerate((*b.VIEWS,"six")):
        pick = slice(1,None) if v=="six" else slice(j,j+1)
        good = before[pick]
        wrong = ~good
        available = family[:,pick].sum(0)
        overlap = hits[:,pick].sum(0)
        old_cover = family[:31,pick].any(0)
        new_cover = family[31:,pick].any(0)
        additions = wrong & ~old_cover & new_cover
        repaired = good & ~raw[pick]
        lost = wrong & before[0]
        def count(a):
            return int(a.sum())
        def rates(mask):
            return dict(correct=count(good & mask),wrong=count(wrong & mask))
        summary = dict(side=side,view=v,n=int(good.size),correct=count(good),errors=count(wrong),
             needed=max(0,(85*good.size+99)//100-count(good)),old_cover=count(wrong & old_cover),
             new_only=count(additions),new_only_raw_wrong=count(additions & ~raw[pick]),
             new_primary_only=count(wrong & ~old_cover & primary[:,pick].any(0)),
             persistent=count(wrong & (overlap==0)),persistent_even_with_raw=count(wrong & (overlap==0) & ~raw[pick]),
             lost_since_clean=count(lost),lost_uncovered=count(lost & (overlap==0)),
             repairs=count(repaired),repairs_at_risk=count(repaired & (overlap<144)),
             reach_one=count(wrong & (available>=1)),reach_two=count(wrong & (available>=2)),
             reach_five=count(wrong & (available>=5)),reach_ten=count(wrong & (available>=10)))
        assert summary['errors']==summary['old_cover']+summary['new_only']+summary['persistent']
        trend = []
        for idx,(stem,n,run) in enumerate(GROUPS[31:],31):
            any_hit = family[idx,pick]
            chosen = hits[edges[idx+1]-1,pick]
            gain = chosen & wrong
            harm = ~chosen & good
            trend.append(dict(side=side,view=v,group=stem,primary=stem+"3",variants=n,
                         group_gain=count(wrong & any_hit),only_here=count(any_hit & wrong & (available==1)),
                         extends_old=count(additions & any_hit),gain=count(gain),harm=count(harm),
                         net=count(gain)-count(harm),lost_repairs=count(harm & repaired),
                         sole_repair=count(gain & (overlap==1)),new_primary=count(gain & ~old_cover)))
        per_group = primary[:,pick]
        shared = (per_group & wrong).sum(0)
        risk = (~per_group & good).sum(0)
        current = per_group[4]
        summary.update(primary_new_correct=int((shared>0).sum()),primary_harmed=int((risk>0).sum()),
                       majority_gain=int((shared>4).sum()),majority_harm=int((risk>4).sum()),
                       cmx_recoverable=int((~current & (shared>0) & wrong).sum()),
                       stable_harm=int((risk==8).sum()),stable_gain=int((shared==8).sum()),
                       matched_gains=int((shared>=2).sum()),matched_harms=int((risk>=2).sum()))
        records.append((summary,trend))
    return records


if __name__=="__main__":
    print(json.dumps(compare(sys.argv[1])))
