"""Frozen PGT2. Transfer of the OPR3, FPR1, CMX3 and CAG3 operator formulas."""
import math
import torch
from torch.nn import functional as F

from common import (BASE,CONSENSUS,CONSENSUS_ARMS,N,RUN,SIDE,SEEDS,check,read,reader_api,save)
from inherited import PARENTS,foundation,rms

ARMS=CONSENSUS_ARMS
A=len(ARMS)+4
ROOT=BASE/SIDE
PERIOD={256:20,8192:1024}
SEED=2026122419+N[SIDE]


def directions(n):
    check(n==N[SIDE],"wrong dataset length")
    g=torch.Generator(device="cpu").manual_seed(SEED)
    q=torch.randn((2,n),generator=g,dtype=torch.complex64)
    return q/rms(q)


def project(z,d,slope=True):
    u=z/rms(z)
    d=d-u*(d*u.conj()).mean(-1,True)
    if slope:
        t=torch.linspace(-1.,1.,z.size(1),device=z.device)
        t=t-(u.abs().square()*t).mean(1,True)
        axis=1j*u*t
        d=d-axis*(d*axis.conj()).real.mean(1,True)/axis.abs().square().mean(1,True).clamp_min(1.e-10)
    return d


def agreement(a,b,scale):
    def pool(x):
        return F.avg_pool1d(x[:,None],33,1,16,count_include_pad=False)[:,0]
    normal=pool(a.abs().square()+b.abs().square())+1.e-9*scale.square()
    return (2*pool((a*b.conj()).real)/normal).clamp(0.,1.)


def contract(step,odd):
    # Positive definite odd-response system. WiSig has two overlapping 240-point spans.
    n=step.size(1)
    p=PERIOD[n]
    m=n//p
    width=m*p
    def block(x,h):
        h=h.reshape(len(x),2,m,p).transpose(1,2).reshape(len(x),m,2*p)
        gram=(h@h.mH)/(2*p)
        lam=gram.diagonal(dim1=1,dim2=2).real.mean(1).clamp_min(1.e-10)
        matrix=torch.eye(m,device=x.device,dtype=x.dtype)+gram/lam[:,None,None]
        chol=torch.linalg.cholesky(matrix)
        v=torch.linalg.solve_triangular(chol,x.reshape(len(x),m,p),upper=False)
        return torch.linalg.solve_triangular(chol.mH,v,upper=True).flatten(1)
    first=block(step[:,:width],odd[:,:,:width])
    if n==width:
        return first
    last=block(step[:,-width:],odd[:,:,-width:])
    r=n-width
    return torch.cat((first[:,:r],.5*(first[:,r:]+last[:,:-r]),last[:,-r:]),1)


def coherent(z):
    p=PERIOD[z.size(1)]
    m=z.size(1)//p
    a=z[:,:m*p].reshape(len(z),m,p)
    a=a/rms(a)
    corr=((a@a.mH)/p).abs().square().clamp_max(1.)
    u=(corr.sum(2)-corr.diagonal(dim1=1,dim2=2))/(m-1)
    return u.clamp(0.,1.).prod(1,True)


def limit(delta,scale,max_rms):
    return delta/(1.+(rms(delta)/(max_rms*scale)).square()).sqrt()


def real_gain(z,delta):
    ref=torch.fft.fft(z,norm="ortho")
    drift=torch.fft.fft(delta,norm="ortho")
    gain=(ref.conj()*drift).real/(ref.abs().square()+.001*rms(z).square())
    return torch.fft.ifft(ref*gain.clamp(-.2,.2),norm="ortho")


class Portfolio:
    def __init__(self,api,base,vectors):
        self.api,self.base,self.vectors=api,base,vectors

    def second(self,z):
        again=self.base(z)
        d=project(z,again/rms(again)-z/rms(z))
        return rms(z)*limit(d,1.,.02)

    def response(self,y,z):
        n=y.size(1)
        idx=n//4-1
        band=torch.fft.fft(y,norm="ortho").abs().square().sort(1).values
        proxy=(band[:,idx:idx+1]/(-math.log(.75))).sqrt()
        sigma=torch.minimum(proxy,.2*rms(y))
        p,r=(self.vectors*sigma[:,None]).unbind(1)
        probes=torch.cat((y+p,y-p,y+r,y-r))
        block=192 if SIDE=="wisig" else 40
        a,b,c,d=torch.cat([self.base(x) for x in probes.split(block)]).chunk(4)
        scale=rms(z)
        even=[project(z,.5*(l+h)-z,False) for l,h in ((a,b),(c,d))]
        odd=torch.stack([project(z,.5*(l-h),False)/scale for l,h in ((a,b),(c,d))],1)
        raw=-agreement(*even,scale)*.5*(even[0]+even[1])/scale
        delta=project(z,contract(raw,odd))
        rel=sigma/rms(y)
        protect=rel.square()/(rel.square()+.04**2)
        return scale*protect*limit(delta,1.,.04),protect

    def edits(self,y,z,arm=None):
        if arm=="FPR":
            return {"FPR":self.second(z)}
        b,protect=self.response(y,z)
        if arm=="OPR":
            return {"OPR":b}
        a=self.second(z)
        w=coherent(z)
        mix=w*a+(1.-w)*b
        local=agreement(a,b,rms(z))
        step=limit(project(z,local*.5*(a+b)),rms(z),.02)
        return dict(FPR=a,OPR=b,COH=mix,CAG=mix+step,REAL=real_gain(z,mix+step),
                    SAFE=protect*limit(project(z,local*mix),rms(z),.02))

    def single(self,arm,y):
        check(arm in ARMS and y.ndim==2 and y.shape[1]==N[SIDE] and y.dtype==torch.complex64,
              "invalid single packet request")
        z=self.base(y)
        return z+self.edits(y,z,arm)[arm]

    def __call__(self,y):
        parts=self.api.gain.packet(self.base,y)
        z=self.api.render(parts,self.base.adjust,self.base.recipe)
        full,vec,q,_=parts
        tc=full-vec[:,2]-vec[:,3]
        edits=self.edits(y,z)
        return torch.stack((z,y,tc,full,*(z+edits[a] for a in ARMS)),1),q,None


def outputs():
    return {a:(lambda x,p,j=i:torch.full((len(x),),j,dtype=torch.long,device=x.device))
            for i,a in enumerate(ARMS,4)}


def check_state(d,arm):
    check(CONSENSUS and arm in ARMS and (d["run"],d["arm"],d["side"],d["parent"],d["seed"])==
          (RUN,arm,SIDE,str(PARENTS[SIDE]/"final.pt"),SEED)
          and d["vectors"].shape==(2,N[SIDE]),"wrong fixed operator")


def load(api,arms=ARMS):
    vectors=None
    for arm in arms:
        d=torch.load(ROOT/arm/"teacher.pt",map_location="cpu",weights_only=True)
        check_state(d,arm)
        if vectors is not None:
            check(torch.equal(vectors,d["vectors"]),"different same-side excitation")
        vectors=d["vectors"]
    return Portfolio(api,foundation(SIDE,"cuda"),vectors.cuda())


def deploy(arm):
    port=load(reader_api(SIDE),[arm])
    @torch.no_grad()
    def restore(y):
        return port.single(arm,y)
    return restore


@torch.no_grad()
def smoke():
    from train import batches,checked,guidance
    from choice_eval import shared_batch
    from choice_fit import MICRO,peak
    y=checked(SIDE,*next(batches(SIDE,"ALL",0)))[0].cuda()
    y=torch.cat((y,y))[:MICRO]
    api=reader_api(SIDE)
    base=foundation(SIDE,"cuda")
    v=directions(N[SIDE])
    for arm in ARMS:
        folder=ROOT/arm
        folder.mkdir()
        cfg=dict(run=RUN,side=SIDE,arm=arm,seed=SEED,parent=str(PARENTS[SIDE]/"final.pt"),
                 start_step=0,trainable=0,query_reads=0,u_tx_reads=0,precision="FP32")
        save(folder/"config.json",cfg)
        with (folder/"teacher.pt").open("xb") as file:
            torch.save(dict(**cfg,vectors=v),file)
        save(folder/"frozen.json",dict(step=0,query_reads=0,params=559019,source=cfg,
             seconds=0,peak_mib=0,decode_wait_h2d_train_s=[0.]*4))
    port=load(api)
    z,_,_=port(y)
    check(torch.allclose(base(y),z[:,0],atol=5.e-5,rtol=5.e-5),"incorrect parent")
    for i,a in enumerate(ARMS,4):
        out=port.single(a,y[:1])
        check(torch.isfinite(out).all() and float(rms(out-z[:1,i])/rms(z[:1,i]))<.002,
              "batch sensitivity "+a)
    guidance(api,SIDE)
    models=list(api.paper.readers(SIDE))
    check(tuple(m[0] for m in models)==SEEDS,"wrong readers")
    pred,_=shared_batch(api,models,port,outputs(),y)
    check(pred.shape==(len(y),7,3),"output shape")
    save(ROOT/"smoke.json",dict(side=SIDE,query_reads=0,peak_mib=peak(),run=RUN))
    print("SMOKE PASS",SIDE,peak(),flush=True)


def validate_all():
    from train import guidance
    from choice_validate import validate
    api=reader_api(SIDE)
    port=load(api)
    _,port.exact=guidance(api,SIDE)
    validate(port,outputs())
