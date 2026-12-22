"""Focused single-stage deployment gains on the original direct LCF1 fit."""
import sys
import time
from functools import partial

import bindings as b
import pagr_direct_run as direct
import pagr_edit_balance_run as prior
from fit import policy
from lcd6_shared_dispatch import dispatch
from pagr_edit_balance import (LCF_CONFIG as CONFIG, LCF_PLANS as PLANS,
                               PAGR_LCF_ARMS as KEYS, grouped)


ROOT = b.RUNS/"20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01"
SOURCES = ("PGD0",)


def group_keys(group):
    if group not in range(len(KEYS)//8):
        raise ValueError("Invalid LCF1 gain group")
    return KEYS[8*group:8*group+8]


def tasks():
    return prior.tasks(root=ROOT,recipe=sys.modules[__name__])


class Capacity:
    def __init__(self):
        self.since = {}

    def __call__(self,job,running):
        _,stage,(_,side,_),_,_ = job
        if stage=="fit":
            return [None] if sum(g is None for _,g,_,_ in running.values())<3 else []
        # Reserve space for new processes in both other queues. Limit this
        # shorter run to one additional GPU worker per physical card.
        occupied = {g for _,g,_,_ in running.values()}
        cards = direct.bank.gpu_choices(job,running,budget=prior.required,priority=direct,
                                        other_queues=(prior,),defer_pending=False)
        now = time.monotonic()
        old = self.since.get((stage,side),{})
        ready = {g:old.get(g,now) for g in cards if g not in occupied}
        self.since[stage,side] = ready
        return [g for g,stamp in ready.items() if now-stamp>=30]


if __name__=="__main__":
    recipe = sys.modules[__name__]
    if len(sys.argv)==1:
        dispatch(ROOT,tasks(),2*len(KEYS),"pagr_lcf_gain_run.py","pagr_lcf_gain_run.py",set,Capacity())
    else:
        policy()
        mode,side,key = sys.argv[1:]
        if side not in b.SIDES:
            raise ValueError("Wrong dataset")
        if mode=="score":
            direct.score_one(side,key,root=ROOT,keys=KEYS)
        elif mode=="fit":
            prior.freeze(side,int(key[1:]),root=ROOT,recipe=recipe)
        else:
            if side=="wisig":
                import rx_run
                rx_run.bind()
            if mode=="prepare":
                prior.prepare(side,root=ROOT,recipe=recipe)
            elif mode=="predict":
                direct.predict(side,int(key[1:]),root=ROOT,recipe=recipe,
                               loader=partial(prior.restore,root=ROOT))
            else:
                raise ValueError("Unknown stage")
