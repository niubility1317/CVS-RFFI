"""Expected signed change of the clean pseudo-decision, equal actions including abstention."""
import sys
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import step_choice_run as old
from step_choice import av,risk,choose,Recovery
from panel import EXPECTED_UTILITY_ARMS as ARMS
from fit import policy

RUN="20261218-phase1-iq-expected-utility-wisig-lora-m64-r106"


def original(key):
    if key not in ARMS:
        raise ValueError("Unknown expected-utility row")
    return old.ARMS[ARMS.index(key)]


def first(key):
    original(key)
    return ARMS[ARMS.index(key)&~7]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def metadata(side,key):
    cfg=old.metadata(side,original(key))
    return dict(cfg,stage=key,origin=first(key),shared_prediction=first(key),
                policy_loss="expected_gain",inverse_temperature=32.,decision_weight=.1)


def expectation(logits,gains):
    # The leading candidate is keep (reward=0); harmful changes have reward -1.
    return -(logits.softmax(2)*gains[None]).sum(2)


def selection(raw,t,prior,rx,label,cfg):
    fix,harm=risk.probabilities(raw,cfg["factor"])
    logits=F.pad(32.*(fix-harm),(1,0))
    event=t[...,0]
    gains=F.pad((event==1).float()-(event==2).float(),(1,0))
    mask=(torch.arange(av.FOLDS,device=rx.device)[:,None]!=rx[None])&(gains!=0).any(1)[None]
    weights=mask.float()
    if cfg["balanced"]:
        relation=(label[:,None]==label[None])&(prior[:,None]==prior[None])
        counts=(weights@relation.float()).clamp_min(1)
        weights=weights/counts
    weights=weights/weights.sum(1,True).clamp_min(1)
    return (expectation(logits,gains)*weights).sum()


def objective(raw,t,prior,rx,label,cfg):
    loss,parts=risk.objective(raw,t,prior,rx,dict(factor=cfg["factor"],ranking=False))
    value=selection(raw,t,prior,rx,label,cfg)
    return loss+.1*value,torch.cat((parts[:2],value.detach().view(1)/av.FOLDS))


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Wrong dataset")
    if stage=="smoke":
        return old.prepare(side,0,True)
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Not an owner")
    if stage=="train":
        old.fit(side,original(key),loss_fn=objective,run_id=RUN,definition=metadata,outputs=group(key))
    elif stage=="predict":
        old.predict_group(side,group(key),b.RUNS/RUN/side,metadata,old.group(original(key)),Recovery,
              evaluator=partial(old.old.evaluate,selector=choose),summarize=old.stats,
              held_evaluator=partial(old.old.held_group,selector=choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
