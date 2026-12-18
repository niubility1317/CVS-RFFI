"""Training-only targeted replay and within-packet ranking of signed IQ edits."""
import sys
from functools import partial
import torch
from torch.nn import functional as F
import bindings as b
import step_response as m
import step_response_run as original
from panel import PAIRED_RANKING_ARMS as ARMS
from fit import export,policy
from motion_field_run import predict_group
from risk_field_run import clip_folds

RUN="20261218-phase1-iq-paired-ranking-wisig-lora-m64-r118"
SEED=original.SEED
REPLAY_SEED=2026123127
RULES=(*m.RULES,"positive","reverse")
FIELDS=(*original.FIELDS,"ranking","extra_negative_only","extra_low","extra_at_risk")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    g,j=divmod(ARMS.index(key),8)
    return dict(hard=bool(g&1),rank=bool(g&2),rule=RULES[j])


def metadata(side,key):
    spec=original.metadata(side,m.ARMS[0])
    return dict(spec,stage=key,origin=first(key),shared_prediction=first(key),
                replay_seed=REPLAY_SEED,updates=original.UPDATES if key==first(key) else 0,
                **config(key))


def flags(data):
    observed,info,extra,avp=data[1],data[2],data[4],data[5]
    ref,raw,curves,_=m.unpack(observed,extra)
    hit=curves[:,1:,:,0].bool()
    prior=ref[:,0,0].bool()
    common=~prior&~raw[:,0,0].bool()&~avp
    unique=common&hit[:,:,0].any(1)&~hit[:,:,1:].flatten(1).any(1)
    low=(info[:,3]==2)|(info[:,3]==5)
    vulnerable=prior&~hit.flatten(1).all(1)
    return torch.stack((unique,low,vulnerable),1)


def replay_indices(info,flags,hard,gen,*,importance=None,power=1.):
    # Draw pairs as indivisible units, reserving the original slots for each RX.
    # Sampling is independent within RX. A held receiver cannot displace other records.
    ids,rx,code,scene=info.unbind(1)
    out=torch.empty(100,100,dtype=torch.long)
    score=1.+flags.float()@torch.tensor([11.,1.,2.]) if hard else torch.ones(len(ids))
    for r in range(5):
        def ordered(allow):
            ix=((rx==r)&allow).nonzero().flatten()
            return ix[(ids[ix]*25+code[ix]).argsort()]
        left=ordered(code<6)
        right=ordered((code>=18)&(code<24))
        other=ordered(((code>=6)&(code<18))|(code==24))
        if not torch.equal(info[left]+info.new_tensor([0,0,18,0]),info[right]):
            raise ValueError("Missing noise mate")
        slots=(torch.arange(24)[None]+torch.arange(100)[:,None]+1)%5==r
        loose=torch.cat((torch.arange(50)[None].expand(100,-1)%5,
                          torch.arange(100)[:,None].expand(-1,2)%5),1)==r
        pair_score=torch.maximum(score[left],score[right])
        if importance is not None:
            def correction(s):
                # Normalize over the sampling distribution within this RX and stratum.
                ratio=(s.mean()/s).pow(power)
                return ratio*(s.sum()/(s*ratio).sum())
            importance[left]=importance[right]=correction(pair_score)
            importance[other]=correction(score[other])
        index=torch.multinomial(pair_score,480,True,generator=gen)
        random=torch.multinomial(score[other],1040,True,generator=gen)
        out[:,:24][slots]=left[index]
        out[:,24:48][slots]=right[index]
        out[:,48:][loose]=other[random]
    return out


def ranking(logits,observed,extra,rx):
    # All 64 local alternatives AND the zero edit. Compare correct vs wrong
    # within each observation only. Ties in the paired outcome have zero weight.
    ref,_,curves,_=m.unpack(observed,extra)
    hit=torch.cat((ref[:,:,0],curves[:,1:,:,0].flatten(1)),1).bool()
    estimated=m.nd.expected(logits[:,:,1:])[0].flatten(2)
    values=F.pad(estimated,(1,0))*12.
    # Average the positive scores against the most competitive wrong choices.
    # Normalizing by each set size prevents a bias toward sets with many ties.
    good=hit[None]
    count=good.sum(2)
    bad=(~good).sum(2)
    competitor=torch.logsumexp(values.masked_fill(good,-1.e4),2)-bad.clamp_min(1).log()
    loss=(F.softplus(competitor[:,:,None]-values)*good).sum(2)/count.clamp_min(1)
    allowed=(torch.arange(m.FOLDS,device=rx.device)[:,None]!=rx[None])&(count>0)&(bad>0)
    return (loss*allowed).sum(1)/allowed.sum(1).clamp_min(1)


class Train:
    def __init__(self,banks,cfg):
        self.gen=torch.Generator().manual_seed(REPLAY_SEED)
        self.flags={id(d):flags(d) for d in banks}
        self.cfg=cfg
        self.order=None
        self.exposure=torch.zeros(7,dtype=torch.long)
        self.totals=torch.zeros(3,dtype=torch.long)

    def sample(self,data,cfg,**kwargs):
        f=self.flags[id(data)]
        if self.order is None:
            self.order=iter(replay_indices(data[2],f,cfg["hard"],self.gen,**kwargs))
            self.shard=id(data)
            self.left=100
        if self.shard!=id(data):
            raise ValueError("Unfinished replay")
        take=next(self.order)
        self.left-=1
        if not self.left:
            self.order=None
        self.exposure+=torch.bincount(data[2][take,3]+1,minlength=7)
        count=f[take].sum(0)
        self.totals+=count
        return take,count

    def __call__(self,net,data,ix,cfg):
        take,count=self.sample(data,cfg)
        device=next(net.parameters()).device
        indices=torch.cat((ix,take))
        x,t,info,iq,extra=[v.index_select(0,indices).to(device) for v in data[:5]]
        out=net(x,iq)
        # The matched SIR0 objective has no pair term. Evaluate each 100-draw
        # block separately so paired slices stay aligned if inspected.
        terms=[]
        for sl in (slice(0,100),slice(100,200)):
            terms.append(m.objective(tuple(v[:,sl] for v in out),t[sl],extra[sl],
                                     info[sl,1],m.config("SIR0")))
        core=(terms[0][0]+terms[1][0])*.5
        stats=(terms[0][1]+terms[1][1])*.5
        rank=ranking(out[0],t,extra,info[:,1])
        total=core+(.25*rank.sum() if cfg['rank'] else 0.)
        if not (torch.isfinite(total) and rank.isfinite().all()):
            raise FloatingPointError("Invalid paired loss")
        total.backward()
        clip_folds(net)
        stats[0]=total.detach()/m.FOLDS
        return torch.cat((stats,rank.mean().detach().reshape(1),count.to(stats)))


def choose(key,z,atoms,scores):
    rule=config(key)['rule']
    if rule in ("positive","reverse"):
        scores=scores.clone()
        if rule=="positive":
            scores[:,:,:,0,0]=0
        else:
            scores[:,:,:,1:,0]=0
        rule="signed"
    weights=m.weights(rule,scores,atoms)
    return z+(weights[:,:,None]*atoms).sum(1),weights


class Recovery(m.Recovery):
    def __init__(self,key,n):
        super().__init__(m.ARMS[0],n)
        first(key)
        self.key=key

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]


def fit(side,key):
    banks,counts=original.bank(side)
    cfg=config(key)
    train=Train(banks,cfg)
    net,hist,secs,peak=original.fixed.optimize(banks,side,key,cfg,factory=m.Curve,update=train,seed=SEED)
    if train.order is not None or int(train.exposure.sum())!=240000:
        raise ValueError("Incomplete replay exposure")
    counts["additional"]=dict(scenes=train.exposure.tolist(),twins=57600,
                                negative_only=int(train.totals[0]),low=int(train.totals[1]),
                                vulnerable=int(train.totals[2]))
    model=original.assemble(side,m.ARMS[0])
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
    model=Recovery(key,b.N[side])
    model.parent=original.assemble(side,m.ARMS[0]).parent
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
        for k in group(key):
            model.key=k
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
