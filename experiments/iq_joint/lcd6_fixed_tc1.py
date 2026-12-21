"""Matched source distillation with the original TC1 throughout training and inference."""
import sys
import bindings as b
import lcd6_shared_run as r
from lcd6_shared import FIXED
from lcd6_shared_dispatch import dispatch, jobs
from fit import policy


def plan():
    return jobs(r.FIXED_ROOT, FIXED, ("feature","identity"))


if __name__=="__main__":
    if len(sys.argv)==1:
        dispatch(r.FIXED_ROOT, plan(), 2*len(FIXED), "lcd6_fixed_tc1.py", "lcd6_fixed_tc1.py", set)
    else:
        policy()
        args = sys.argv[1:]
        if args[0] in b.SIDES:
            from score_lcd6_shared import run
            run(*args, r.FIXED_ROOT, FIXED, controls=("SFX2","SFX5"))
        else:
            stage, side, *rest = args
            if side not in b.SIDES:
                raise ValueError("Unknown side")
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if stage=="prepare":
                r.reuse(side, fixed=True)
            elif stage=="fit":
                r.fit(side, *rest, fixed=True)
            elif stage=="predict" and rest[0] in FIXED:
                r.predict(side, *rest)
            else:
                raise ValueError("Unexpected fixed TC1 operation")
