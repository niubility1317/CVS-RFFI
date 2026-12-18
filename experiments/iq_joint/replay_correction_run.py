"""Probability-corrected paired replay and controlled IQ-direction transfer."""
import sys
from functools import partial
import torch
import bindings as b
import step_response as m
import step_response_run as original
import paired_ranking_run as paired
from panel import REPLAY_CORRECTION_ARMS as ARMS
from fit import export,policy
from motion_field_run import predict_group
from risk_field_run import clip_folds

RUN="20261218-phase1-iq-replay-correction-wisig-lora-m64-r119"
SEED=original.SEED
RULES=("unit_norm","signed","signed_norm","positive","fixed_unit","fixed_signed",
       "fixed_positive","fixed_flex")
FIELDS=(*original.FIELDS,"mean_importance","extra_negative_only","extra_low","extra_at_risk")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    g,j=divmod(ARMS.index(key),8)
    return dict(hard=True,power=.5 if g%2 else 1.,counterfactual=g>=2,identity=False,
                swap=False,rule=RULES[j])


def metadata(side,key):
    spec=original.metadata(side,m.ARMS[0])
    control=(b.RUNS/original.RUN/side/"SIR0"/"final.pt").as_posix()
    return dict(spec,stage=key,origin=first(key),shared_prediction=first(key),
                control=control,sources=[*spec["sources"],control],
                replay_seed=paired.REPLAY_SEED,updates=original.UPDATES if key==first(key) else 0,
                **config(key))


class Train(paired.Train):
    def __init__(self,banks,cfg):
        super().__init__(banks,cfg)
        self.importance=torch.empty(10000)
        self.weighted=torch.zeros(5,dtype=torch.double)

    def __call__(self,net,data,ix,cfg):
        take,count=self.sample(data,cfg,importance=self.importance,power=cfg["power"])
        weight=self.importance[take]
        w=weight.double()
        self.weighted+=torch.cat((w.sum().view(1),w.square().sum().view(1),
                                  (w[:,None]*self.flags[id(data)][take]).sum(0)))
        device=next(net.parameters()).device
        indices=torch.cat((ix,take))
        x,t,info,iq,extra=[v.index_select(0,indices).to(device) for v in data[:5]]
        out=net(x,iq)
        def block(sl,importance):
            return m.objective(tuple(v[:,sl] for v in out),t[sl],extra[sl],
                               info[sl,1],cfg,importance=importance)
        reg,reg_stats=block(slice(0,100),None)
        replay,replay_stats=block(slice(100,200),weight.to(device))
        loss=.5*(reg+replay)
        stats=.5*(reg_stats+replay_stats)
        if not stats.isfinite().all():
            raise FloatingPointError("Invalid corrected replay loss")
        loss.backward()
        clip_folds(net)
        return torch.cat((stats,weight.mean().reshape(1).to(stats),count.to(stats)))


def fixed_energy(base,proposal,atoms):
    # The zero edit and exact per-packet RMS decision belong to the native fit.
    # A missing alternative keeps the original vector, including its direction.
    def rms(w):
        return (w[:,:,None]*atoms).sum(1).abs().square().mean(1,True).sqrt()
    target=rms(base)
    actual=rms(proposal)
    ratio=target/actual.clamp_min(1.e-20)
    return torch.where(actual>1.e-12,proposal*ratio,base)


def choose(key,z,atoms,scores):
    rule=config(key)["rule"]
    natural,proposal=scores.unbind(0)
    if rule in ("positive","fixed_positive"):
        proposal=proposal.clone()
        proposal[:,:,:,0,0]=0
    if rule.startswith("fixed_"):
        base=m.weights("signed" if rule=="fixed_flex" else "unit_norm",natural,atoms)
        direction=m.weights("unit" if rule=="fixed_unit" else "signed",proposal,atoms)
        w=fixed_energy(base,direction,atoms)
    else:
        w=m.weights("signed" if rule=="positive" else rule,proposal,atoms)
    return z+(w[:,:,None]*atoms).sum(1),w


class Recovery(m.Recovery):
    def __init__(self,key,n):
        super().__init__(m.ARMS[0],n)
        first(key)
        self.key=key
        self.control=m.Curve().eval().requires_grad_(False)

    @torch.no_grad()
    def proposals(self,y):
        z=self.parent(y)
        waves,coherence=m.nd.transplant(y,z)
        x=m.nd.local_features(y,z,waves,coherence)
        iq=m.nd.waveform(self.parent.library.dsp,y,z)
        def scores(net):
            return torch.stack(m.nd.expected(net(x,iq)[0]),-1)
        return z,waves[:,m.BASIS:]-z[:,None],torch.stack((scores(self.control),scores(self.head)))

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]


def assemble(side,key):
    native=original.fixed.old.frozen(side,original,"SIR0",m.Recovery)
    model=Recovery(key,b.N[side])
    model.parent=native.parent
    model.control=native.head
    return model


def fit(side,key):
    banks,counts=original.bank(side)
    cfg=config(key)
    train=Train(banks,cfg)
    net,hist,secs,peak=original.fixed.optimize(banks,side,key,cfg,factory=m.Curve,update=train,seed=SEED)
    if train.order is not None or int(train.exposure.sum())!=240000:
        raise ValueError("Incomplete replay exposure")
    sw,sq,neg,low,risk=train.weighted.tolist()
    counts["additional"]=dict(scenes=train.exposure.tolist(),twins=57600,
                                negative_only=int(train.totals[0]),low=int(train.totals[1]),
                                vulnerable=int(train.totals[2]),sum_weight=sw,kish_records=sw*sw/sq,
                                weighted_negative=neg,weighted_low=low,weighted_vulnerable=risk)
    model=assemble(side,key)
    model.head=net.cpu()
    for k in group(key):
        dest=b.RUNS/RUN/side/k
        b.save(dest/"coverage.json",counts)
        export(dest/"final.pt",model)
        b.save(dest/"frozen.json",dict(metadata(side,k),history=hist,fields=FIELDS,
           params=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in net.parameters()),
           peak_MiB=peak if k==key else 0,seconds=secs if k==key else 0.))
        print("FROZEN",side,k,flush=True)


evaluate=partial(original.fixed.evaluate,selector=choose)


def smoke(side):
    banks,_=original.bank(side)
    key=ARMS[24]
    model=assemble(side,key)
    model.cuda()
    cfg=config(key)
    trial=Train(banks,cfg)
    batch=original.fixed.old.training.paired_order(banks[0][2],torch.Generator().manual_seed(SEED))[0]
    opt=torch.optim.AdamW(model.head.parameters(),lr=.0005,fused=True)
    vals=trial(model.head,banks[0],batch,cfg)
    opt.step()
    print("UPDATE",side,vals.tolist(),flush=True)
    model.eval().requires_grad_(False)
    prior=original.fixed.old.prior
    _,y,_,info,_=next(prior.pool.source_batches(side,0,sampler=prior.fresh,draw=prior.DRAW))
    if not torch.equal(banks[0][2][:len(y)],info.cpu()):
        raise ValueError("Mismatched source observations")
    ref,exact,_=b.get_reader(side)
    guard=original.FrozenStudy("FG04")
    guard.begin_reader(ref)
    with torch.no_grad():
        parts=model.proposals(y)
        native=m.weights("unit_norm",parts[2][0],parts[1])
        for k in group(key):
            model.key=k
            if config(k)["rule"] in ("fixed_unit","fixed_signed","fixed_positive"):
                expected=(native[:,:,None]*parts[1]).sum(1)
                result=choose(k,*parts)[0]-parts[0]
                torch.testing.assert_close(result.norm(dim=1),expected.norm(dim=1),rtol=.001,atol=.0001)
            with torch.inference_mode():
                torch.testing.assert_close(model(y[:1]),choose(k,*parts)[0][:1],atol=.001,rtol=.001)
        values,_=evaluate(model,group(key),y,ref,exact,side)
        if len(values)!=8 or any(v.shape!=(len(y),3) for v in values):
            raise ValueError("Invalid paired output")
    guard.end_reader(ref)
    print("REAL_CHECKPOINT_NO_QUERY_PASS",side,flush=True)


def run(stage,side,key=None):
    if side not in b.SIDES:
        raise ValueError("Invalid side")
    if stage=="smoke":
        return smoke(side)
    lead=first(key)
    if stage=="score" and side=="wisig":
        from score import score
        return score(b.RUNS/RUN/side/key,side,key)
    if lead!=key:
        raise ValueError("Only the group lead may fit or predict")
    if stage=="train":
        fit(side,key)
    elif stage=="predict":
        predict_group(side,group(key),b.RUNS/RUN/side,metadata,group(key),Recovery,
                      evaluator=evaluate,summarize=original.stats,
                      held_evaluator=partial(original.fixed.old.held_group,selector=choose))
    else:
        raise ValueError("Unknown stage or scoring location")


if __name__=="__main__":
    policy()
    if sys.argv[2]=="wisig":
        import rx_run
        rx_run.bind()
    run(*sys.argv[1:])
