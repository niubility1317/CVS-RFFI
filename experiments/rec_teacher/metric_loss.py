"""Train with rotating cross-receiver source episodes. No gallery is used at deployment."""
from itertools import combinations
import numpy as np
import torch
from torch.nn import functional as F
from carrier import reference_rotation
from common import BATCHES,CYCLE,K,SIDE,check,source,validate_bank
from inherited import rms
from receiver import RECEIVERS,omitted
from refit_loss import fraction
from train import tensor

PAIRS=tuple(combinations(range(K[SIDE]),2))
SEED=2026123118 if SIDE=="wisig" else 2026123119


def select_rows(tx,rx,n,skip):
    check(len(tx)==len(rx)==n and np.all((tx>=0)&(tx<K[SIDE])),"L-only support")
    eligible=tuple(j for j in range(5) if j!=skip)
    g=np.random.default_rng(SEED)
    width=n//(5*K[SIDE])
    rows=np.stack([[g.permutation(np.flatnonzero((rx==RECEIVERS[j])&(tx==k)))
                    for k in range(K[SIDE])] for j in eligible])
    check(rows.shape==(len(eligible),K[SIDE],width) and width>=5,"support cells")
    return eligible,rows


class Support:
    def __init__(self,eligible,h):
        # h: permitted receiver, class, unique record, unit embedding
        self.eligible=eligible
        self.measure=h
        self.depth=h.size(2)
        self.info=dict(receivers=[RECEIVERS[j] for j in eligible],depth=self.depth,
                       seed=SEED,shots=5,classes=K[SIDE],withheld_pairs=len(PAIRS))
        self.labels=torch.arange(K[SIDE],device=h.device)
        self.shots=torch.arange(5,device=h.device)
        self.maps=[]
        for shift in range(1,len(eligible)):
            lookup=[-1]*5
            for j,r in enumerate(eligible):
                lookup[r]=(j+shift)%len(eligible)
            self.maps.append(torch.tensor(lookup,dtype=torch.long))

    def schedule(self,rx,step):
        j=step-1
        hold=PAIRS[j%len(PAIRS)]
        lookup=self.maps[(j//len(PAIRS))%len(self.maps)]
        enrollment=lookup[rx]
        check((enrollment>=0).all(),"excluded RX in training episode")
        group=j//(len(PAIRS)*len(self.maps))
        first=(5*group+j%len(PAIRS))%self.depth
        return enrollment,hold,(self.shots+first)%self.depth

    def examples(self,rx,step):
        enrollment,(a,b),rows=self.schedule(rx,step)
        pool=self.measure.index_select(2,rows).mean(2)
        positive=F.normalize(pool,dim=-1)
        known=(self.labels!=a)&(self.labels!=b)
        return positive[enrollment.to(positive.device)],known


@torch.no_grad()
def build_support(key,guide):
    root=source(SIDE,"ALL")
    validate_bank(SIDE,"ALL",root)
    n=4*BATCHES[SIDE]
    with np.load(root/"source.npz",allow_pickle=False) as p:
        eligible,rows=select_rows(p["tx"][:n],p["rx_i"][:n],n,omitted(key))
    clean=np.load(root/"clean.npy",mmap_mode="r",allow_pickle=False)
    parts=[]
    for block in np.array_split(rows.ravel(),int(np.ceil(rows.size/(160 if SIDE=="wisig" else 40)))):
        _,h=guide(tensor(clean[block]).cuda())
        parts.append(F.normalize(h.flatten(1),dim=1))
    return Support(eligible,torch.cat(parts).reshape(*rows.shape,-1))


def episodic(h,prior,logits,tx,rx,step,support):
    # Discard U before looking up any class, support, impostor or proxy-unknown membership.
    labeled=torch.where(tx>=0)[0]
    if not len(labeled):
        return h.new_zeros(3)
    refs,known=support.examples(rx[labeled],step)
    ix=labeled.to(h.device)
    k=tx[labeled].to(h.device)
    retained=known[k]
    query=h.view(len(rx),4,-1)[ix]
    similarity=query@refs.transpose(1,2)
    correct=similarity.gather(2,k[:,None,None].expand(-1,4,1)).squeeze(2)
    neg=known[None,:]&(k[:,None]!=support.labels[None,:])
    impostor=similarity.masked_fill(~neg[:,None,:],-2.).amax(2)
    anchor=(prior[ix,None,:]@refs.transpose(1,2)).masked_fill(~neg[:,None,:],-2.).amax(2)
    positive=F.softplus(12*(.08+impostor-correct))/12
    outlier=F.relu(impostor-anchor+.01)+.25*F.relu(impostor-.72)
    target=k.masked_fill(~retained,-1)
    ce=F.cross_entropy(logits.reshape(len(rx),4,-1)[ix].flatten(0,1),target.repeat_interleave(4),
                       ignore_index=-1,reduction="none").view(-1,4)
    scale=10./(4*len(rx))
    return scale*torch.stack(((positive*retained[:,None]).sum(),
                              (outlier*(~retained)[:,None]).sum(),(ce*retained[:,None]).sum()))


def objective(model,parts,x,tx,extra,which,guide,rx,step):
    z=parts[-1]
    delta,quality=model(parts)
    moved=z+delta
    n=len(x)
    with torch.no_grad():
        gold=(x/rms(x)).repeat_interleave(4,0)
        base=z/rms(z)
        ramp=reference_rotation(z,gold)
        phase=(gold*(base*ramp).conj()).mean(1,True).angle()
        align=ramp*torch.polar(torch.ones_like(phase),phase)
        origin=base*align
        old=(origin-gold).abs().square().mean(1)
        clean=F.normalize(guide(x)[1].flatten(1),dim=1)
    after=moved/rms(moved)*align
    error=(after-gold).abs().square().mean(1)
    change=(error/(old+.005)).reshape(n,4)
    wave=change[:,1:].mean()+change[:,0].mean()
    replay=after.view(n,4,-1)
    siblings=replay[torch.arange(n,device=x.device),1+which.clamp_min(0)]
    twin=2*((siblings-replay[:,3]).abs().square().mean(1)*(extra==0)).mean()
    logits,h=guide(moved)
    h=F.normalize(h.flatten(1),dim=1)
    # Every record, including U, has one clean reference and its own three replays only.
    dist=1.-(h.reshape(n,4,-1)*clean[:,None]).sum(-1)
    identity=dist[:,0].mean()+.75*dist[:,1:].mean()+.25*dist[:,1:].amax(1).mean()
    pos,unknown,ce=episodic(h,clean,logits,tx,rx,step,guide.support)
    power=(rms(delta)/rms(z)).square().view(n,4)
    stay=power.mean()+3*power[:,0].mean()
    with torch.no_grad():
        target=fraction(gold,origin,after)
        changed=target.new_ones((n,4))
        changed[:,0]=0
    safe,amount=quality.unbind(1)
    # Balance the one clean and three disturbed views. No scene or receiver ID goes into the head.
    noisy=F.binary_cross_entropy_with_logits(safe,changed.flatten(),reduction="none").reshape(n,4)
    risk=.5*(noisy[:,0].mean()+noisy[:,1:].mean())+F.binary_cross_entropy_with_logits(amount,target)
    loss=.075*wave+.16*twin+.55*identity+.27*pos+.38*unknown+.012*ce+.06*risk+.6*stay
    return loss,torch.stack((loss,wave,twin,identity,pos,unknown,ce,risk,stay)).detach()
