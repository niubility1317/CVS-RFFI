"""Train on four source receivers per fold, with optional loss and proposal reweighting."""
import sys
from functools import partial
import torch
import bindings as b
import independent_harm as model
import independent_harm_run as fixed
from panel import RECEIVER_RISK_ARMS as ARMS
from fit import policy

old=fixed.old
RUN="20261218-phase1-iq-receiver-risk-wisig-lora-m96-r111"


def first(key):
    return ARMS[ARMS.index(key)//12*12]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+12]


def original(key):
    return model.ARMS[12+ARMS.index(key)%12]


def options(key):
    i=ARMS.index(key)//12
    return dict(receiver_weight=i!=1,shortlist=i!=0,equal_scene=i==3)


def metadata(side,key):
    return dict(fixed.metadata(side,original(key)),stage=key,origin=first(key),
                shared_prediction=first(key),baseline=original(key),**options(key))


def scene_weight(scene):
    # One clean and 24 disturbed records per packet. Keep total nominal mass 25.
    return torch.tensor([1.,4/3,4/3,4/5,4/3,4/3,4/7],device=scene.device)[scene+1]


class Weighted:
    def __init__(self,receiver_weight,shortlist):
        self.robust=receiver_weight
        self.shortlist=shortlist
        self.ema=None
        self.steps=0

    @torch.no_grad()
    def weights(self,loss):
        # Tower x held-out fold x training receiver. Use only previous steps.
        n=model.FOLDS
        if self.ema is None:
            self.ema=torch.zeros_like(loss)
            self.total=torch.zeros_like(loss)
            self.allowed=~torch.eye(n,dtype=torch.bool,device=loss.device)
        base=self.allowed.to(loss)/(n-1)
        w=base.expand_as(loss)
        if self.robust:
            center=(self.ema*base).sum(-1,keepdim=True)
            diff=(self.ema-center)*self.allowed
            scale=(diff.square()*base).sum(-1,keepdim=True).sqrt().clamp_min(.05)
            logits=(.75*diff/scale).masked_fill(~self.allowed,-torch.inf)
            w=.5*(w+logits.softmax(-1))
        current=loss.masked_fill(~self.allowed,0.)
        self.ema.lerp_(current,.02 if self.steps else 1.)
        self.total.add_(w)
        self.steps+=1
        return w

    def reduce(self,raw,valid,rx,importance,benefit,protection):
        if self.shortlist:
            with torch.no_grad():
                gain,loss,_=model.probabilities(raw)
                top=(gain-loss).masked_fill(~valid[None],-torch.inf).topk(4,dim=3).indices

        def per(cost):
            dense=(cost*valid[None]).sum((2,3))/(2*(model.N-1))
            if self.shortlist:
                return .5*(dense+cost.gather(3,top).mean((2,3)))
            return dense

        values=torch.stack((per(benefit),per(protection)))*importance[None,None]
        # Both replay and base batches have exactly twenty packets per receiver.
        assignment=(rx[:,None]==torch.arange(model.FOLDS,device=rx.device)).to(values)
        loss=(values@assignment)/20
        a,b=(loss*self.weights(loss)).sum(-1).unbind()
        return a,b

    def objective(self,raw,target,indices,rx,importance,guide):
        a,b,stats=model.loss_terms(raw,target,indices,rx,importance,reducer=self.reduce)
        return a.sum()+b.sum(),stats


def fit(side,lead):
    banks,counts=fixed.replay.bank(side)
    cfg=model.config(original(lead))
    spec=options(lead)
    task=Weighted(spec["receiver_weight"],spec["shortlist"])
    net,hist,secs=old.optimize(side,lead,banks,counts,cfg,
               factory=lambda: model.Comparator(True),loss_fn=task.objective,clip=fixed.clip,
               scene_weight=scene_weight if spec["equal_scene"] else None)
    counts["receiver_weights"]=dict(steps=task.steps,mean=(task.total/task.steps).tolist(),
                                    final_ema=task.ema.tolist())
    diag=old.validate(net,banks,lead,group=group,config=lambda k:model.config(original(k)),
                      utility=model.scores,select=model.select)
    old.freeze(side,lead,fixed.assemble(side,original(lead)),net,hist,secs,diag,counts,
               run_id=RUN,group=group,metadata=metadata)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Unknown dataset")
    if stage=="smoke":
        return fixed.smoke(side)
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if key!=lead:
        raise ValueError("Not an owner")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        old.predict_group(side,group(key),b.RUNS/RUN/side,metadata,model.group(original(key)),
                model.Recovery,evaluator=partial(old.evaluate,config=model.config,
                select=model.select,choose=model.choose),summarize=old.stats,
                held_evaluator=partial(old.prev.old.held_group,selector=model.choose))
    else:
        raise ValueError("Invalid stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
