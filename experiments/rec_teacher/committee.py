"""Single-packet consensus with the entire fixed roster of both selector studies."""
import torch
from torch.nn import functional as F

from common import (BASE,BATCHES,COMMITTEE,N,PROJECT,RUN,SIDE,SEEDS,STACK_ARMS,check,read,
                    reader_api,save)
from inherited import PARENTS, rms
from choice import Gate,select
from stacked import ACTIONS,READER,UPDATE,Portfolio as CandidateBank,fold_edits

ARMS=STACK_ARMS
A=7
ROOT=BASE/SIDE
STUDIES=(
    ("stack",9,("INSIDE","OUT","LABEL","PAIR","GUARD","WAVE")),
    ("rank",10,("BCE","RANK","TIE","FEATURE","HYBRID","WAVE")),
)


def check_parent(d,frozen,run,cycle,key):
    c=frozen["source"]
    check(COMMITTEE and (d["run"],d["side"],d["arm"],tuple(d["actions"]),d["update"])==
          (run,SIDE,key,ACTIONS,str(UPDATE)) and
          (c["run"],c["side"],c["arm"],c["reader"],c["parent"])==
          (run,SIDE,key,READER,str(PARENTS[SIDE]/"final.pt")) and
          c["u_tx_reads"]==c["query_reads"]==frozen["query_reads"]==0 and
          frozen["cycle"]==cycle and frozen["step"]==6*BATCHES[SIDE],"selector lineage")


def roster():
    nets=[]
    for study,cycle,keys in STUDIES:
        run=f"20261230-phase1-pagr-{study}-{SIDE}-m6-r01"
        for key in keys:
            path=PROJECT/"runs"/run/SIDE/key
            d=torch.load(path/"teacher.pt",map_location="cpu",weights_only=True)
            check_parent(d,read(path/"frozen.json"),run,cycle,key)
            kind=key if key in ("PAIR","GUARD","WAVE") else "SOFT"
            net=Gate(kind)
            net.load_state_dict(d["gate"],strict=True)
            nets.append(net.cuda().eval().requires_grad_(False))
    return nets


def combine(waves,h,votes):
    # All counts are packet-local. Ties prefer the earlier action, starting with PGT2.
    counts=F.one_hot(votes,5).sum(1)
    peak,plural=counts.max(1)
    fallback=torch.zeros_like(plural)
    major=torch.where(peak>6,plural,fallback)
    by_family=F.one_hot(votes.reshape(len(votes),2,6),5).sum(2).argmax(-1)
    agree=torch.where(by_family[:,0]==by_family[:,1],by_family[:,0],fallback)
    unit=F.normalize(h,dim=-1)
    # 0.5 ||a-b||² equals cosine distance for normalized nonzero embeddings.
    # Resolve near-ties deterministically when actions differ only by IQ scale.
    distance=.5*(unit[:,:,None]-unit[:,None,:]).square().sum(-1)
    cost=(distance*counts[:,None,:]).mean(-1)*(5./12.)
    cost=cost.masked_fill(counts==0,torch.inf)
    medoid=(cost<=cost.amin(1,keepdim=True)+1.e-6).long().argmax(1)
    # The original raw signal may have an unrelated carrier and scale.
    # Never interpolate it. It can win outright on a strict majority.
    pg=waves[:,0]
    delta=waves[:,2:]-pg[:,None]
    mass=counts[:,2:,None]/12.
    step=(delta*mass).sum(1)
    second=(delta.abs().square()*mass).sum(1).mean(1,True)
    confidence=(step.abs().square().mean(1,True)/(second+1.e-9*rms(pg).square())).clamp(0.,1.)
    combined=torch.cat((waves,(pg+step)[:,None],(pg+confidence*step)[:,None]),1)
    raw=counts[:,1]>6
    mix=torch.where(raw,torch.ones_like(plural),torch.full_like(plural,5))
    shrink=torch.where(raw,torch.ones_like(plural),torch.full_like(plural,6))
    return combined,torch.stack((plural,major,agree,medoid,mix,shrink),1),None


class Portfolio:
    def __init__(self,api,source=False):
        self.bank=CandidateBank(api,source=source)
        self.base=self.bank.base
        self.exact=self.bank.exact
        self.gates=roster()

    @torch.no_grad()
    def process(self,y,rx=None):
        parts,q=self.bank.parts(y)
        delta=self.bank.update(parts) if rx is None else fold_edits(self.bank.folds,parts,rx,40)
        waves,feat,p,h=self.bank.features(parts,q,delta,return_embedding=True)
        votes=torch.stack([g(feat,p) for g in self.gates],1)
        return combine(waves,h,votes)

    def __call__(self,y):
        return self.process(y)

    def heldout(self,y,rx):
        return self.process(y,rx)

    def single(self,arm,y):
        check(arm in ARMS and y.ndim==2 and y.shape[1]==N[SIDE] and y.dtype==torch.complex64,"bad IQ")
        z,indices,_=self.process(y)
        return select(z,indices[:,ARMS.index(arm)])


def outputs():
    return {a:(lambda x,p,j=i:x[:,j]) for i,a in enumerate(ARMS)}


def load(api,arms=ARMS):
    for a in arms:
        d=torch.load(ROOT/a/"teacher.pt",map_location="cpu",weights_only=True)
        check((d["run"],d["side"],d["arm"],tuple(d["actions"]),d["roster"])==
              (RUN,SIDE,a,ACTIONS,STUDIES),"wrong consensus")
    return Portfolio(api)


def deploy(arm):
    port=load(reader_api(SIDE),[arm])
    return lambda y:port.single(arm,y)


@torch.no_grad()
def smoke():
    from train import batches,checked
    from choice_eval import shared_batch
    from choice_fit import MICRO,peak
    cpu=checked(SIDE,*next(batches(SIDE,"ALL",0)))
    api=reader_api(SIDE)
    port=Portfolio(api,source=True)
    count=sum(p.numel() for m in (port.base,port.bank.update,*port.gates) for p in m.parameters())
    count+=port.bank.guide.params
    y=torch.cat((cpu[0],cpu[0]))[:MICRO].cuda()
    waves,ix,_=port(y)
    check(torch.allclose(port.base(y),waves[:,0],atol=5.e-5,rtol=5.e-5),"incorrect PGT2")
    check(torch.isfinite(port.heldout(y[:4],cpu[4][:4])[0]).all(),"invalid fold")
    for j,a in enumerate(ARMS):
        folder=ROOT/a
        folder.mkdir()
        cfg=dict(run=RUN,side=SIDE,arm=a,parent=str(PARENTS[SIDE]/"final.pt"),reader=READER,
                 update=str(UPDATE),query_reads=0,u_tx_reads=0,start_step=0,trainable=0)
        save(folder/"config.json",cfg)
        with (folder/"teacher.pt").open("xb") as file:
            torch.save(dict(run=RUN,side=SIDE,arm=a,actions=ACTIONS,roster=STUDIES),file)
        save(folder/"frozen.json",dict(step=0,source=cfg,params=count,query_reads=0,seconds=0.,
             peak_mib=0,decode_wait_h2d_train_s=[0.]*4))
    reloaded=load(api)
    probe=reloaded(y[:1])
    check(torch.equal(ix[:1],probe[1]) and torch.isfinite(probe[0]).all(),"single-packet check")
    models=list(api.paper.readers(SIDE))
    check(tuple(m[0] for m in models)==SEEDS,"wrong readers")
    pred,_=shared_batch(api,models,reloaded,outputs(),y)
    check(pred.shape==(len(y),7,3),"wrong prediction shape")
    save(ROOT/"smoke.json",dict(side=SIDE,run=RUN,params=count,query_reads=0,peak_mib=peak()))
    print("SMOKE PASS",SIDE,count,peak(),flush=True)


def validate_all():
    from choice_validate import validate
    port=Portfolio(reader_api(SIDE),source=True)
    validate(port,outputs(),excluded=True)
    validate(port,outputs())
