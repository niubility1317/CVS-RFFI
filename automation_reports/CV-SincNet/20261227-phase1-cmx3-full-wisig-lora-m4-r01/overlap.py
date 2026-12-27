"""Post-score decomposition of fixed paper results on panel and complementary packet IDs."""
import sys
import json
import numpy as np
import cmx3_full as plan
import score
import panel
import pagr_ablate_score as paper
from bindings import RUNS, SIM, SPLITS, VIEWS, read
from noise_extrapolation_run import ROOT as DEV
from btf23_factor_run import ROOT as LARGE


def partition(side):
    if read(plan.ROOT/"finished.json")!={"tasks":20,"rows":4}:
        raise ValueError("Paper predictions or independent scores missing")
    sys.path.extend([str(SIM),str(SIM/"code")])
    from experiments.pamf_lora_main.data import TARGET
    groups = SPLITS if side=="wisig" else dict.fromkeys(TARGET,2000)
    current,order = score.validate(DEV/side/plan.KEY,side,plan.KEY,groups)
    control,old = score.validate(LARGE/side/plan.PARENT,side,plan.PARENT,groups)
    _,_,full = paper.frozen(plan.ROOT/side/"main",side,"main",groups,plan)
    blocks,_,labels,_ = paper.checked_rows(side,"main",plan)
    dev = np.stack((current[:,:,1],control[:,:,1]),axis=2)
    teacher = int(side=="lora")
    start = panel_start = 0
    records = []
    for j,(name,n) in enumerate(groups.items()):
        if not np.array_equal(order[name],old[name]):
            raise ValueError("Old and new development order differ")
        if side=="wisig":
            lookup = {k:i for i,k in enumerate(full[name].tolist())}
            pick = np.array([lookup[x] for x in order[name].tolist()])
        else:
            pick = panel.positions(side,j,n)
            if not np.array_equal(pick,order[name]):
                raise ValueError("LoRa physical positions differ")
        if len(np.unique(pick))!=n//5 or len(pick)!=n//5:
            raise ValueError("Wrong physical panel")
        values = blocks[1:,start:start+n,:,-2:]
        truth = labels[start:start+n]
        population = name if side=="wisig" else "cross_rx"
        masks = {"panel":pick,"complement":np.setdiff1d(np.arange(n),pick)}
        def measure(v,subset,seed,contract,t):
            a,c = (v==t[None,:,None]).transpose(2,0,1)
            records.append(dict(population=population,subset=subset,seed=seed,contract=contract,
                 n=a.size,correct=int(a.sum()),base=int(c.sum()),gain=int((a&~c).sum()),
                 harm=int((~a&c).sum()),net=int(a.sum())-int(c.sum())))
        original = dev[1:,panel_start:panel_start+len(pick)]
        paperblock=values[:,pick,teacher,:]
        for j,model in enumerate((plan.KEY,plan.PARENT)):
            devhit=original[:,:,j]==truth[pick][None]
            paperhit=paperblock[:,:,j]==truth[pick][None]
            for ix,view in enumerate(VIEWS[1:]):
                records.append(dict(population=population,cohort=name,model=model,seed=plan.SEEDS[teacher],view=view,
                  n=len(pick),argmax_change=int((original[ix,:,j]!=paperblock[ix,:,j]).sum()),
                  added_correct=int((paperhit[ix]&~devhit[ix]).sum()),lost_correct=int((~paperhit[ix]&devhit[ix]).sum())))
        start += n
        panel_start += len(pick)
    if start!=len(labels) or panel_start!=dev.shape[1]:
        raise ValueError("Incomplete cohort")
    return records


if __name__=="__main__":
    print(json.dumps({s:partition(s) for s in ("wisig","lora")}))
