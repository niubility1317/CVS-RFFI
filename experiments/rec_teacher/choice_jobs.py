"""One side, one controller. Sharing is restricted to fixed candidates on that side."""
from common import DOSE, REFIT, BLEND, COMMITTEE, STACK, STACK_ARMS, RXSCORE, RXOUT, RX_ARMS, PERIODIC, PERIODIC_ARMS, CONSENSUS, CONSENSUS_ARMS, MODAL, MODAL_ARMS, SIDE, BASE, CYCLE, VIEWS


def matrix():
    root=BASE/SIDE
    smoke=["smoke-"+SIDE+"-ALL"]
    yield "smoke",SIDE,"ALL",[],root/"smoke.json"
    if COMMITTEE:
        arms=STACK_ARMS
        yield "validate",SIDE,"GATES",smoke,root/"selected.json"
        freeze="validate"
    elif RXSCORE:
        arms=RX_ARMS
        freeze="smoke"
    elif PERIODIC or (BLEND and not DOSE):
        arms=STACK_ARMS if BLEND else RX_ARMS if RXOUT else PERIODIC_ARMS
        fits=arms if BLEND else arms[:6] if RXOUT else arms[:3]
        if REFIT:
            fits=("FULL","XA","XB","XC","XD","XE")
        yield "cycle",SIDE,"NEXT",smoke,BASE/f"cycle{CYCLE+1}"/SIDE/"complete.json"
        for arm in fits:
            yield "fit",SIDE,arm,smoke,root/arm/"frozen.json"
        yield "validate",SIDE,"GATES",[f"fit-{SIDE}-{a}" for a in fits],root/"selected.json"
        freeze="validate"
    elif CONSENSUS:
        arms=CONSENSUS_ARMS
        yield "validate",SIDE,"GATES",smoke,root/"selected.json"
        freeze="validate"
    else:
        yield "cycle",SIDE,"NEXT",smoke,BASE/f"cycle{CYCLE+1}"/SIDE/"complete.json"
        for visit in range(6):
            yield "cache",SIDE,str(visit),smoke,root/f"v{visit}"/"complete.json"
        deps=[f"cache-{SIDE}-{j}" for j in range(6)]
        if MODAL:
            arms=MODAL_ARMS
            for a in arms:
                yield "fit",SIDE,a,deps,root/a/"frozen.json"
            yield "validate",SIDE,"GATES",[f"fit-{SIDE}-{a}" for a in arms],root/"selected.json"
            freeze="validate"
        else:
            arms=STACK_ARMS if STACK else ("WAVE","SOFT","PAIR","GUARD","DRO","FOLD")
            yield "fit",SIDE,"GATES",deps,root/"selected.json"
            freeze="fit"
    for v in VIEWS:
        deps=smoke if RXSCORE else [freeze+"-"+SIDE+"-GATES"]
        yield "predict",SIDE,v,deps,root/(v+".json")
    yield "merge",SIDE,"ALL",["predict-"+SIDE+"-"+v for v in VIEWS],root/"merged.json"
    for a in arms:
        yield "score",SIDE,a,["merge-"+SIDE+"-ALL"],root/a/"scored.json"


def execute(stage,arm):
    if DOSE and stage in ("smoke","cache","fit"):
        from dose_fit import cache,fit,smoke
        if stage=="cache":
            cache(int(arm))
        else:
            (smoke if stage=="smoke" else fit)()
    elif BLEND and stage in ("smoke","fit","validate"):
        if REFIT:
            from receiver_fit import fit
            from refit_fit import smoke,validate_all
        else:
            from blend_fit import smoke,fit,validate_all
        if stage=="fit":
            fit(arm)
        elif stage=="smoke":
            smoke()
        else:
            validate_all()
    elif COMMITTEE and stage in ("smoke","validate"):
        from committee import smoke,validate_all
        (smoke if stage=="smoke" else validate_all)()
    elif RXSCORE and stage=="smoke":
        from receiver_inference import smoke
        smoke()
    elif PERIODIC and stage in ("smoke","fit","validate"):
        if RXOUT:
            from receiver_fit import smoke,fit,validate_all
        else:
            from periodic_fit import smoke,fit,validate_all
        if stage=="fit":
            fit(arm)
        else:
            (smoke if stage=="smoke" else validate_all)()
    elif CONSENSUS and stage in ("smoke","validate"):
        from consensus import smoke,validate_all
        (smoke if stage=="smoke" else validate_all)()
    elif MODAL and stage in ("smoke","fit","validate"):
        from modal_fit import smoke,fit,validate_all
        if stage=="smoke":
            smoke()
        elif stage=="fit":
            fit(arm)
        else:
            validate_all()
    elif stage=="smoke":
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
