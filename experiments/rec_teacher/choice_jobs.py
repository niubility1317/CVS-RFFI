"""One side, one controller. Sharing is restricted to fixed candidates on that side."""
from common import SIDE, BASE, CYCLE, VIEWS


def matrix():
    root=BASE/SIDE
    smoke=["smoke-"+SIDE+"-ALL"]
    yield "smoke",SIDE,"ALL",[],root/"smoke.json"
    yield "cycle",SIDE,"NEXT",smoke,BASE/f"cycle{CYCLE+1}"/SIDE/"complete.json"
    for visit in range(6):
        yield "cache",SIDE,str(visit),smoke,root/f"v{visit}"/"complete.json"
    yield "fit",SIDE,"GATES",[f"cache-{SIDE}-{j}" for j in range(6)],root/"selected.json"
    for v in VIEWS:
        yield "predict",SIDE,v,["fit-"+SIDE+"-GATES"],root/(v+".json")
    yield "merge",SIDE,"ALL",["predict-"+SIDE+"-"+v for v in VIEWS],root/"merged.json"
    for a in ("WAVE","SOFT","PAIR","GUARD","DRO","FOLD"):
        yield "score",SIDE,a,["merge-"+SIDE+"-ALL"],root/a/"scored.json"


def execute(stage,arm):
    if stage=="smoke":
        from choice_fit import smoke
        smoke()
    elif stage=="cache":
        from choice_fit import cache
        cache(int(arm))
    elif stage=="fit":
        from choice_fit import fit
        fit()
    elif stage=="predict":
        from choice_eval import predict
        predict(arm)
    elif stage=="merge":
        from choice_eval import merge
        merge()
    else:
        raise ValueError(stage)
