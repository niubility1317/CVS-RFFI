"""Compare completed frozen scores on a matched packet, clean and scene index."""
import json
from pathlib import Path
import sys
import numpy as np
from bindings import SPLITS,VIEWS,read
from predict import modes
from score import load,validate


def damage(side,paths,archive=None):
    groups=SPLITS
    if side=="lora":
        sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
        from experiments.pamf_lora_main.data import TARGET
        groups=dict.fromkeys(TARGET,2000)
    saved={}
    for arm,folder in paths.items():
        row=read(Path(folder)/"metrics.json")
        if (row["side"],row["arm"])!=(side,arm):
            raise ValueError("Incomplete same-row scores")
        saved[arm]=row["summary"]
    _,truth,_=load(Path(paths["TC1"]),side,"TC1",archive)
    bank={}
    for arm,folder in paths.items():
        item,ids=validate(Path(folder),side,arm,groups)
        if not bank:
            order,raw=ids,item[:,:,0]
        if any(not np.array_equal(ids[k],order[k]) for k in groups) or not np.array_equal(raw,item[:,:,0]):
            raise ValueError("Nonidentical direct readout or physical IDs")
        correct=item[:,:,modes(arm).index("restored")]==truth
        for i,scene in enumerate(VIEWS):
            if int(correct[i].sum())!=saved[arm][scene]["restored"]["correct"]:
                raise ValueError("Frozen accuracy mismatch")
        bank[arm]=correct
    results=[]
    for key,correct in bank.items():
        for i,v in enumerate((*VIEWS[1:],"six")):
            view=slice(i+1,i+2) if i<6 else slice(1,None)
            a,b=raw[view]==truth,correct[view]
            row=dict(arm=key,side=side,scene=v,n=b.size)
            for name,condition in (("ok",raw[0]==truth),("miss",raw[0]!=truth)):
                for cell,mask in (("kept",a&b),("damaged",a&~b),("fixed",~a&b),("missed",~a&~b)):
                    row[name+"_"+cell]=int((mask&condition).sum())
            for ref in ("TC1","PR5"):
                other=bank[ref][view]
                row["fix_vs_"+ref]=int((b&~other).sum())
                row["harm_vs_"+ref]=int((~b&other).sum())
                row["clean_ok_fix_vs_"+ref]=int((b&~other&(raw[0]==truth)).sum())
                row["clean_ok_harm_vs_"+ref]=int((~b&other&(raw[0]==truth)).sum())
            score=saved[key][v]["restored"]
            if (row["ok_fixed"]+row["miss_fixed"]!=score["fix"] or
                    row["ok_damaged"]+row["miss_damaged"]!=score["harm"]):
                raise ValueError("Clean strata did not recover original fix/harm")
            results.append(row)
    return results


if __name__=="__main__":
    print(json.dumps(damage(sys.argv[1],json.loads(sys.argv[2]),sys.argv[3])))
