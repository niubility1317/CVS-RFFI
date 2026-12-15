"""Two continuation draws for every preregistered observable recipe, same N5 parents."""
import sys
import observable_run as first
from panel import OBSERVABLE_REPEATS as ARMS

RUN = "20261216-phase1-iq-observable-seeds-wisig-lora-m32-r38"
SEEDS = {"B":2026121662,"C":2026121663}


def recipe(side,arm,training):
    if arm not in ARMS:
        raise ValueError("Unknown continuation repeat")
    key = arm[:-1]
    cfg = first.recipe(side,key,training,seed=SEEDS[arm[-1]])
    cfg.RUN,cfg.ARMS = RUN,(arm,)
    cfg.model = lambda row: first.Observable(key)
    if training:
        init,loss = cfg.init_net,cfg.loss
        cfg.init_net = lambda row,folder: init(key,folder)
        cfg.loss = lambda net,row,*args: loss(net,key,*args)
    return cfg


if __name__=="__main__":
    action,side = sys.argv[1:3]
    if side=="wisig":
        import rx_run
        rx_run.bind()
        first.joint.N5_RUN = first.WISIG_PARENT
    if action=="smoke":
        first.policy()
        first.smoke(side,recipe,"O7C")
    else:
        first.rr.main(recipe(side,sys.argv[3],action=="train"))
