"""Conditional PGT2 dosage, calibrated per fold on a fresh replay bank."""
import math
import torch
from common import (BASE,BATCHES,CYCLE,DOSE,N,PREVIOUS,PROJECT,RUN,SIDE,STACK_ARMS,
                    check,read,reader_api)
from consensus import real_gain
from inherited import PARENTS,foundation,rms
from periodic import stages
from refit import FITS,exposures,read_model,risk_features
from stacked import FOLDS

ROOT=BASE/SIDE
ARMS=STACK_ARMS
A=5+len(ARMS)
ORIGIN=PROJECT/"runs"/PREVIOUS/SIDE
SEED=2026123101 if SIDE=="wisig" else 2026123102
EMBED=128
WIDTH=42
DIM=1+WIDTH+EMBED


def outputs():
    return {a:(lambda x,p,j=i:torch.full((len(x),),j,dtype=torch.long,device=x.device))
            for i,a in enumerate(ARMS,5)}


def features(parts,delta,risk):
    z=parts[-1]
    fft=lambda x:torch.fft.fft(x,norm="ortho")
    x=fft(z/rms(z))
    d=fft(delta/rms(z))
    ratio=d*x.conj()/(x.abs().square()+.004)
    stats=[]
    for t in (ratio.real,ratio.imag,d.abs(),x.abs()):
        stats.extend((t.mean(-1),t.std(-1),t.abs().amax(-1)))
    desc=torch.stack(stats,1).asinh()
    return torch.cat((risk_features(parts,delta),risk.sigmoid(),desc),1)


def dictionary(device):
    gen=torch.Generator(device="cpu").manual_seed(SEED)
    linear=torch.randn(WIDTH,EMBED,generator=gen)*(2./math.sqrt(WIDTH))
    phase=torch.rand(EMBED,generator=gen)*(2*math.pi)
    return linear.to(device),phase.to(device)


def embed(x,bank):
    # Fixed scaling, with no batch, class or acquisition statistics at inference.
    scale=x.new_tensor([1.,1.,2.,1.,1.]*4+[10.,10.,1.,5.,2.,10.,2.,2.,2.,2.]+[4.,4.,1.]*3+[1.,1.,1.])
    h=(x*scale).clamp(-5.,5.)
    freq,phase=bank
    return torch.cat((torch.ones_like(h[:,:1]),h,(h@freq+phase).cos()),1)


def read_fold(key):
    check(DOSE and key in FITS and PREVIOUS==f"20261231-phase1-pagr-refit-{SIDE}-m6-r01",
          "incorrect C16 source")
    return read_model(key,ORIGIN,PREVIOUS,16)


def check_coef(d,arm):
    check((d["run"],d["side"],d["cycle"],d["arm"],d["previous"],d["seed"])==
          (RUN,SIDE,CYCLE,arm,PREVIOUS,SEED) and d["parent"]==str(PARENTS[SIDE]/"final.pt")
          and d["step"]==6*BATCHES[SIDE] and tuple(d["coef"])==FITS and
          d["u_tx_reads"]==d["query_reads"]==0,"invalid gain provenance")
    for key in FITS:
        check(d["counts"][key]==exposures(key) and d["coef"][key].shape==(DIM,)
              and torch.isfinite(d["coef"][key]).all(),"incorrect dosage fold")


class Portfolio:
    def __init__(self,api,base,fields,coef,bank):
        self.api,self.base,self.fields,self.coef,self.bank=api,base,fields,coef,bank

    def directions(self,y,key):
        parts=stages(self.api,self.base,y)
        delta,risk=self.fields[key](parts)
        x=embed(features(parts,delta,risk),self.bank)
        return parts[-1],delta,x

    def output(self,key,arm,z,delta,gain,x):
        amount=(x@self.coef[key][arm]).clamp(0,1.5)
        return z+amount[:,None]*(gain if arm=="REAL" else delta)

    @torch.no_grad()
    def panels(self,y,key):
        z,delta,x=self.directions(y,key)
        gain=real_gain(z,delta)
        return torch.stack((z,y,z+.5*delta,z+gain,z+delta,
                            *(self.output(key,a,z,delta,gain,x) for a in ARMS)),1)

    def __call__(self,y):
        z=self.panels(y,"FULL")
        return z,z[:,0],None

    def heldout(self,y,rx):
        check(rx.ndim==1 and len(rx)==len(y) and rx.min()>=0 and rx.max()<5,"bad held-out receiver")
        bank=y.new_empty((len(y),A,y.size(1)))
        for j,key in enumerate(FOLDS):
            use=torch.where(rx==j)[0].to(y.device)
            if len(use):
                bank[use]=self.panels(y[use],key)
        return bank,bank[:,0],None

    @torch.no_grad()
    def single(self,arm,y):
        check(arm in ARMS and y.ndim==2 and y.shape[1]==N[SIDE] and y.dtype==torch.complex64,"wrong IQ")
        z,delta,x=self.directions(y,"FULL")
        gain=real_gain(z,delta) if arm=="REAL" else None
        return self.output("FULL",arm,z,delta,gain,x)


def load(api,source=False,arms=ARMS):
    keys=FITS if source else ("FULL",)
    coeff={k:{} for k in keys}
    bank=None
    for arm in arms:
        state=torch.load(ROOT/arm/"teacher.pt",map_location="cpu",weights_only=True)
        check_coef(state,arm)
        if bank is None:
            bank=state["dictionary"]
        check(len(bank)==2 and all(torch.equal(a,b) for a,b in zip(bank,state["dictionary"])),
              "mismatched feature map")
        for k in keys:
            coeff[k][arm]=state["coef"][k].cuda()
    return Portfolio(api,foundation(SIDE,"cuda"),{k:read_fold(k) for k in keys},
                     coeff,tuple(x.cuda() for x in bank))


def deploy(arm):
    check(arm in ARMS,"unknown dose")
    port=load(reader_api(SIDE),arms=(arm,))
    return lambda y:port.single(arm,y)
