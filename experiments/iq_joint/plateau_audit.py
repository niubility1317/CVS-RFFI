"""Descriptive post-score analysis of already frozen, identically indexed predictions."""
import json
import sys
from pathlib import Path
import numpy as np
from bindings import SPLITS, VIEWS, read
from predict import modes
from score import load, validate


def audit(side,paths,archive=None,additions=None):
    groups=SPLITS
    if side=="lora":
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        from experiments.pamf_lora_main.data import TARGET
        groups=dict.fromkeys(TARGET,2000)
    blocks={}
    for arm,path in paths.items():
        folder=Path(path)
        metric=read(folder/"metrics.json")
        if metric["side"]!=side or metric["arm"]!=arm:
            raise ValueError("Wrong completed score")
        item,ids=validate(folder,side,arm,groups)
        if not blocks:
            order,raw=ids,item[:,:,0]
        if any(not np.array_equal(ids[k],order[k]) for k in groups) or not np.array_equal(raw,item[:,:,0]):
            raise ValueError("Unmatched IDs or direct readout")
        blocks[arm]=item[:,:,modes(arm).index("restored")]
    _,truth,_=load(Path(paths["O7"]),side,"O7",archive)
    for arm,p in blocks.items():
        saved=read(Path(paths[arm])/"metrics.json")["summary"]
        for i,v in enumerate(VIEWS):
            if (p[i]==truth).sum()!=saved[v]["restored"]["correct"]:
                raise ValueError("Frozen score mismatch")
    if additions:
        result=[]
        baseline=np.stack([v[1:]==truth for v in blocks.values()])
        none=~baseline.any(0)
        every=baseline.all(0)
        old=blocks["O7"][1:]==truth
        for arm,path in additions.items():
            folder=Path(path)
            saved=read(folder/"metrics.json")
            if (saved["side"],saved["arm"])!=(side,arm):
                raise ValueError("Mismatched completed score")
            item,ids=validate(folder,side,arm,groups)
            if any(not np.array_equal(ids[k],order[k]) for k in groups) or not np.array_equal(raw,item[:,:,0]):
                raise ValueError("Unmatched observation cohort")
            p=item[:,:,modes(arm).index("restored")]
            for i,v in enumerate(VIEWS):
                if (p[i]==truth).sum()!=saved["summary"][v]["restored"]["correct"]:
                    raise ValueError("Mismatched intervention score")
            correct=p[1:]==truth
            change=correct.astype(np.int8)-old
            for i,v in enumerate((*VIEWS[1:],"six")):
                sl=slice(i,i+1) if i<6 else slice(None)
                details=dict(recovered_common_error=correct&none,lost_unanimous=~correct&every,
                    gained_on_dispute=(change>0)&~none,lost_on_dispute=(change<0)&~every,
                    fixed_vs_o7=change>0,harmed_vs_o7=change<0,
                    same_decision=p[1:]==blocks["O7"][1:])
                counts={k:int(value[sl].sum()) for k,value in details.items()}
                if (counts["fixed_vs_o7"]!=counts["recovered_common_error"]+counts["gained_on_dispute"] or
                        counts["harmed_vs_o7"]!=counts["lost_unanimous"]+counts["lost_on_dispute"]):
                    raise ValueError("Partition mismatch")
                result.append(dict(side=side,arm=arm,scene=v,n=change[sl].size,
                    baseline_all_wrong=int(none[sl].sum()),baseline_all_correct=int(every[sl].sum()),**counts))
        return result
    records=[]
    for i,v in enumerate((*VIEWS[1:],"six")):
        span=slice(i+1,i+2) if i<6 else slice(1,None)
        bank=np.stack([p[span] for p in blocks.values()])
        raw_ok=raw[span]==truth
        clean_ok=np.broadcast_to(raw[0]==truth,raw_ok.shape)
        direct=blocks["O7"][span]
        reference=direct==truth
        clean_class=np.broadcast_to(raw[0],raw_ok.shape)
        right=(bank==truth)
        miss=~right.any(0)
        common=(bank==bank[:1]).all(0)
        rows=dict(clean_correct=clean_ok,direct_correct=raw_ok,ref_correct=reference,
                  corrected=(~raw_ok)&reference,harmed=raw_ok&~reference,
                  missing_clean=clean_ok&~reference,unexpected_recovery=(~clean_ok)&reference,
                  any_correct=right.any(0),all_correct=right.all(0),all_miss=miss,
                  same_wrong=miss&common,same_choice=common,
                  all_miss_clean_ok=miss&clean_ok,all_miss_raw_ok=miss&raw_ok,
                  all_miss_clean_raw_ok=miss&clean_ok&raw_ok,
                  same_wrong_as_clean=(direct==clean_class)&~reference,
                  missed_clean_raw_wrong=clean_ok&~raw_ok&~reference,
                  missed_clean_raw_right=clean_ok&raw_ok&~reference)
        record=dict(side=side,view=v,n=raw_ok.size,**{k:int(mask.sum()) for k,mask in rows.items()})
        records.append(record)
    return records


if __name__=="__main__":
    print(json.dumps(audit(sys.argv[1],json.loads(sys.argv[2]),sys.argv[3],
                           json.loads(sys.argv[4]) if len(sys.argv)>4 else None)))
