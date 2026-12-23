"""Frozen PGT2 for both paper populations. Only WiSig has ablation rows."""
import sys
import paper_main as paper

DEPLOY = "20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01"
sys.path.insert(1,str(paper.PROJECT/"releases"/(DEPLOY+"-release")))

import torch
from torch.nn.functional import linear
import pagr_ablate as old
from pagr_ablate import b, gain, bag, SEEDS, BASELINES, policy, decide, COLUMNS
import pagr_direct_run as direct
import pagr_edit_balance_run as deployment
from pagr_edit_balance import render, LCF_CONFIG

RUN = "20261223-phase1-pgt2-paper-wisig-lora-m20-r01"
ROOT = b.RUNS/RUN
REFS = ("Raw","BAG42")
RECIPE = LCF_CONFIG["PGT2"]
GAINS,MIX = (1.,1.04,1.,2.25),.25
OUTPUTS = {
    "main": ("PGT2",),
    "stage": ("A1","A2","A3","A4","A4b"),
    "fixed": ("A5","TC","Last","A6"),
    "edit": ("PGD0","M50","Equal","Swap"),
    "gain": ("B1","B2","B3","B4"),
    "bridge": ("BAGnew",),
}
GROUPS = {"wisig":tuple(OUTPUTS),"lora":("main",)}


def modes(group):
    return OUTPUTS[group]


def pairs(side):
    main=[("PGT2","Raw"),("BAG42","Raw"),("PGT2","BAG42")]
    if side=="lora":
        return main
    return main+[
        ("A1","Raw"),("A2","A1"),("A3","A2"),("A4","A3"),("A4b","A3"),
        ("A5","A4"),("A5","A4b"),("A5","A3"),("TC","A5"),("Last","A5"),
        ("A6","TC"),("A6","Last"),("A6","A5"),("PGT2","A6"),
        ("PGT2","Equal"),("PGT2","Swap"),("PGT2","M50"),
        ("B1","A6"),("B2","B1"),("B3","B1"),("B4","A6"),
        ("PGT2","B1"),("PGT2","B2"),("PGT2","B3"),("PGT2","B4"),
        ("PGD0","BAG42"),("PGT2","PGD0"),("BAGnew","BAG42"),("PGT2","BAGnew"),
    ]


def restore(side):
    model=deployment.restore(side,"PGT2",root=b.RUNS/DEPLOY)
    if model.recipe!=("PGD0",*GAINS[1:],MIX):
        raise ValueError("Wrong PGT2 recipe")
    return model.cuda()


def source(side,j,ids):
    return direct.source(side,j,ids,name="LCF1")["data"]


def source_sample(side):
    return source(side,0,direct.physical(side))["y"][:36].cuda()


@torch.no_grad()
def calibrate(side):
    if side!="wisig":
        raise ValueError("WiSig calibration only")
    folder=ROOT/side/"gain"
    folder.mkdir()
    model=restore(side)
    ids=direct.physical(side)
    def batches():
        for j in range(16):
            data=source(side,j,ids)
            for i in range(0,3900,128):
                yield data["y"][i:i+128].cuda(),data["final"][i:i+128].cuda()
            print("LCF1_SOURCE",side,j+1,flush=True)
    total=torch.zeros(4,device="cuda",dtype=torch.float64)
    def observe(x):
        total.add_(model.adjust(x).clamp(-.6,.6).double().sum(0))
    lhs,rhs,count=gain.moments(model,batches(),observe=observe)
    if count!=62400:
        raise ValueError("Incomplete WiSig U observations")
    coef={k:old.restrict(lhs,rhs,count,cols) for k,cols in COLUMNS.items()}
    coef["B4"]=torch.zeros(4,76)
    coef["B4"][:,75]=(total/count).cpu().float()
    with (folder/"heads.pt").open("xb") as f:
        torch.save(coef,f)
    b.save(folder/"calibration.json",dict(side=side,observations=count,columns=COLUMNS,
        teacher="LCF1",clipped_source_mean=coef["B4"][:,75].tolist(),target_reads=0,U_label_reads=0))


def expand(net,group,y,heads):
    initial,logit=net.core.observe(y)
    out,obs,z,edits,h=net.run(y,initial,logit)
    pack=gain.packet_features(initial,logit,out,obs,z,edits,h)
    shift=net.adjust(pack[2])
    def read(a=1.04,left=1.,right=2.25,mix=MIX,layer=net.adjust):
        return render(pack,layer,("PGD0",a,left,right,mix))
    if group=="main":
        results={"PGT2":render(pack,net.adjust,RECIPE)}
    elif group=="stage":
        results=dict(A1=initial,A2=obs,A3=z,A4=z+edits[:,0],A4b=z+edits[:,1])
    elif group=="fixed":
        results=dict(A5=out,TC=read(right=1.,mix=0.),Last=read(a=1.,mix=0.),A6=read(mix=0.))
    elif group=="edit":
        results=dict(PGD0=read(1.,1.4,1.4,.5),M50=read(mix=.5),
                     Equal=read(left=1.625,right=1.625),Swap=read(left=2.25,right=1.))
    elif group=="gain":
        results={k:read(layer=lambda x:linear(x,c[:,:75],c[:,75])) for k,c in heads.items()}
    elif group=="bridge":
        # Keep the old learned body AND its own ridge head. Change only the readout.
        results=dict(BAGnew=read())
    else:
        raise ValueError(group)
    return results,shift


@torch.no_grad()
def smoke(side):
    net=restore(side)
    y=source_sample(side)[:2]
    main=net(y)
    torch.testing.assert_close(main,expand(net,"main",y,{})[0]["PGT2"])
    if side=="wisig":
        fixed=expand(net,"fixed",y,{})[0]
        zeros={k:y.real.new_zeros(4,76) for k in modes("gain")}
        torch.testing.assert_close(fixed["A6"],expand(net,"gain",y,zeros)[0]["B1"])
        pgd0=direct.restore(side,"PGD0").cuda()
        torch.testing.assert_close(expand(net,"edit",y,{})[0]["PGD0"],pgd0(y))
        if not torch.isfinite(expand(bag.restore(side,"BAG42").cuda(),"bridge",y,{})[0]["BAGnew"]).all():
            raise ValueError("Bad bridge input")
    readers=[]
    for seed,model,exact in paper.readers(side):
        decide(model,exact(main),side)
        readers.append(seed)
    if tuple(readers)!=SEEDS:
        raise ValueError("Wrong paper readers")
    b.save(ROOT/side/"source.json",dict(target_reads=0,U_label_reads=0,side=side,teacher="LCF1",
           anchor="PGT2",seeds=readers,groups=GROUPS[side],status="PASS"))
    print("SOURCE_CHECKPOINT_PASS",side,flush=True)


def predict(side,group):
    folder=ROOT/side/group
    net=bag.restore(side,"BAG42").cuda() if group=="bridge" else restore(side)
    heads={}
    if group=="gain":
        info=b.read(folder/"calibration.json")
        if (info["side"],info["teacher"],info["observations"],info["target_reads"],info["U_label_reads"])!=(
                "wisig","LCF1",62400,0,0):
            raise ValueError("Wrong calibration")
        heads=torch.load(folder/"heads.pt",map_location="cuda:0",weights_only=True)
        if tuple(heads)!=modes(group):
            raise ValueError("Missing gain head")
    else:
        folder.mkdir()
    old.paired_predict(side,group,ROOT,RUN,net,heads,modes(group),expand,
                       source_sample if group=="main" else None)


def tasks():
    jobs=[]
    for side in ("lora","wisig"):
        def add(stage,key,deps,files):
            name=side+"-"+stage+"-"+key
            args=[side,key] if stage=="score" else [stage,side,key]
            jobs.append((name,stage,args,[side+"-"+x for x in deps],[ROOT/side/f for f in files]))
        add("prepare","source",[],["source.json"])
        for group in GROUPS[side]:
            if group=="gain":
                add("fit","gain",["prepare-source"],["gain/calibration.json","gain/heads.pt"])
            deps=["fit-gain"] if group=="gain" else ["prepare-source"]
            add("predict",group,deps,[group+"/complete.json",group+"/predictions.npz"])
            add("score",group,["predict-"+group],[group+"/summary.csv",group+"/scored.json"])
        add("score","summary",["score-"+g for g in GROUPS[side]],["contrasts.csv","summary.csv","report.md"])
    return jobs


if __name__=="__main__":
    if len(sys.argv)==1:
        from lcd6_shared_dispatch import dispatch
        count=sum(len(modes(k)) for groups in GROUPS.values() for k in groups)
        dispatch(ROOT,tasks(),count,"pgt2_paper.py","pgt2_score.py",set,old.Capacity())
    else:
        stage,side,group=sys.argv[1:]
        if (stage,side,group) not in [tuple(job[2]) for job in tasks() if job[1]!="score"]:
            raise ValueError("Outside PGT2 matrix")
        policy()
        if side=="wisig":
            import rx_run
            rx_run.bind()
        if stage=="prepare":
            smoke(side)
        elif stage=="fit":
            calibrate(side)
        else:
            predict(side,group)
