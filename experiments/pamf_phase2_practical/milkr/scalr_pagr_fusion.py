"""Dual R88 with original physical observations and two PAMF descriptions."""
from dataclasses import dataclass
import numpy as np
from . import scalr_prism as prism

ARMS=('raw','pagr','mean','rank','dual')
GATES=('raw','pagr','add','consistent')
band,loc=prism.band,prism.loc


def kernels(a,b,x,y):
    """Two independent PAMF kernels. The subband kernel always sees received IQ."""
    left,right=(prism.pamf(t) for t in (a,b))
    k0=loc.affinity(left,prism.pamf(x)).mean(0)
    k1=loc.affinity(right,prism.pamf(y)).mean(0)
    phys=band.gram(band.wave.project(a['observed_iq']),band.wave.project(x['observed_iq']))[0]
    return np.stack([k0,k1,phys])


def gram(k):
    raw,rest,wave=k
    return (raw+rest+wave+raw*rest+.5*(raw+rest)*wave)/5


def operator(k,labels):
    n=len(labels)
    eye=np.eye(n)
    h=eye-1/n
    y=np.eye(int(labels.max())+1)[labels]
    w=np.linalg.solve(h@k@h+.1*eye,h@y)
    return w,(y-k@w).mean(0)


def fuse(x,y,z):
    """Use restored ranks on incumbents, raw ranks on arrivals and mean group peaks.
    Joint-ridge evidence changes a group comparison only on a disputed assignment.
    """
    avg=(x+y)*.5
    rank=avg.copy()
    groups=[slice(0,6)]
    if x.shape[1]>6:
        groups.append(slice(6,None))
    for g,source in zip(groups,(y,x)):
        rank[:,g]=loc.center(source[:,g])+avg[:,g].max(1,keepdims=True)
    out=rank.copy()
    for g in groups:
        a=x[:,g].argmax(1)
        b=y[:,g].argmax(1)
        c=z[:,g].argmax(1)
        gate=(a!=b)&((c==a)|(c==b))
        combined=avg[:,g]+band.normalize(z[:,g])
        adjusted=loc.center(combined)+rank[:,g].max(1,keepdims=True)
        out[:,g]=np.where(gate[:,None],adjusted,rank[:,g])
    if len(groups)>1:
        p=out[:,:6].argmax(1)
        q=6+out[:,6:].argmax(1)
        vote=z.argmax(1)
        conflict=(x.argmax(1)<6)!=(y.argmax(1)<6)
        support=(vote==p)|(vote==q)
        i=np.arange(len(out))
        norm=band.normalize(z)
        delta=.5*np.tanh(norm[i,p]-norm[i,q])
        out[:,:6]+=(conflict*support*delta)[:,None]
    return dict(raw=x,pagr=y,mean=avg,rank=rank,dual=out)


def summarize(k,labels):
    """Evidence for each class, using equal counts per class at each fold."""
    c=int(labels.max())+1
    if not np.array_equal(labels,np.repeat(np.arange(c),len(labels)//c)):
        raise ValueError('Nonuniform class-major support')
    raw,rest,phys=k
    a,b=.5*(1+raw),.5*(1+rest)
    def peak(x):
        v=x.reshape(len(x),c,-1)
        return v.max(-1),v.mean(-1)
    p,m=peak(a)
    q,n=peak(b)
    w,s=peak(phys)
    same,_=peak(a*b)
    pair,_=peak(phys*a*b)
    return np.stack([p,m,q,n,w,s,same,pair],-1)


def evidence(features,which):
    """Competing-class statistics are computed per query after any identity exclusion."""
    p,m,q,n,w,s,same,pair=features.transpose(2,0,1)
    def gap(v):
        top=np.partition(v,-2,axis=1)[:,-2:]
        return v-np.where(v==top[:,1,None],top[:,0,None],top[:,1,None])
    def component(x,y):
        return [x,y,gap(x),gap(y)]
    raw=component(p,m)
    recovered=component(q,n)
    wave=component(w,s)
    base={'raw':raw,'pagr':recovered,'add':raw+recovered,'consistent':raw+recovered}[which]
    extra=[]
    if which=='consistent':
        # Paired match on one physical support, weakest-view margin and joint agreement.
        extra=[same,pair,gap(same),gap(pair),same-p*q,-abs(p-q),np.minimum(gap(p),gap(q)),
               ((gap(p)>=0)&(gap(q)>=0)).astype(float)]
    return np.stack(base+wave+extra,-1)


@dataclass
class Gate:
    location: np.ndarray
    coef: np.ndarray
    cutoff: float

    @classmethod
    def fit(cls,pos,neg):
        features=np.concatenate([pos,neg])
        scale=features.std(0).clip(min=1e-6)
        m=features.mean(0)
        a,b=(pos-m)/scale,(neg-m)/scale
        v=np.concatenate([a-a.mean(0),b-b.mean(0)])
        cov=v.T@v/len(v)
        coef=np.linalg.solve(.5*cov+.5*np.eye(len(m)),a.mean(0)-b.mean(0))/scale
        # Fixed lower decile of held support positives; no query quantiles.
        return cls(m,coef,float(np.quantile((pos-m)@coef,.1)))

    def evaluate(self,t):
        return (t-self.location)@self.coef-self.cutoff


def fit_gates(k,labels):
    """Hold one physical slot out of every class and remove the entire true
    identity from the competing library for each simulated nonmember.
    """
    c=len(labels)//5
    if c<3 or not np.array_equal(labels,np.repeat(np.arange(c),5)):
        raise ValueError('Five physical shots per identity required')
    ids=np.arange(len(labels))
    pos={g:[] for g in GATES}
    neg={g:[] for g in GATES}
    for j in range(5):
        held=ids%5==j
        r=summarize(k[:,held][:,:,~held],labels[~held])
        other=r[~np.eye(c,dtype=bool)].reshape(c,c-1,-1)
        for g in GATES:
            positive=evidence(r,g)
            negative=evidence(other,g)
            cols={'raw':[0,4],'pagr':[2,4],'add':[0,2,4],'consistent':[0,2,4]}[g]
            rival=other[:,:,cols].mean(2).argmax(1)
            pos[g].append(positive[np.arange(c),np.arange(c)])
            neg[g].append(negative[np.arange(c),rival])
    return {g:Gate.fit(np.concatenate(pos[g]),np.concatenate(neg[g])) for g in GATES}


@dataclass
class Dual:
    raw: object
    restored: object
    ridge: tuple
    gates: dict

    @classmethod
    def fit(cls,a,b,open_set):
        if (not np.array_equal(a.methods[-1].ids,b.methods[-1].ids)
                or a.methods[-1].names!=b.methods[-1].names
                or not np.array_equal(a.waves[-1].support,b.waves[-1].support)):
            raise ValueError('Mismatched physical support or waveform')
        x,y=cls.support(a,b)
        k=kernels(x,y,x,y)
        labels=a.methods[-1].y
        return cls(a,b,operator(gram(k),labels),fit_gates(k,labels) if open_set else {})

    @staticmethod
    def support(a,b):
        # Wave.support already stores the normalized complex received signal.
        iq=a.waves[-1].support
        z=np.stack((iq.real,iq.imag),axis=1)
        return dict(a.methods[-1].features,observed_iq=z),b.methods[-1].features

    def predict(self,a,b):
        from ..scalr_dura_pair import scores
        if not np.array_equal(a['observed_iq'],b['observed_iq']):
            raise ValueError('Both physical paths require exactly the same raw record')
        k=kernels(a,b,*self.support(self.raw,self.restored))
        z=gram(k)@self.ridge[0]+self.ridge[1]
        result=fuse(scores(self.raw,a),scores(self.restored,b),z)
        verify={}
        if self.gates:
            s=summarize(k,self.raw.methods[-1].y)
            for name,gate in self.gates.items():
                verify[name]=gate.evaluate(evidence(s,name))
        return result,verify

    def save(self,folder,n):
        for suffix,state in [('raw',self.raw),('pagr',self.restored)]:
            out=folder/suffix
            out.mkdir(exist_ok=True)
            for kind,seq in [('local',state.methods),('wave',state.waves),('neighbor',state.frontiers),
                             ('resample',state.policies),('pressure',state.corrections)]:
                if seq[-1] is not None:
                    seq[-1].save(out/f'{kind}-{n}.npz')
        values={g+'_'+k:v for g,model in self.gates.items() for k,v in vars(model).items()}
        with (folder/f'dual-{n}.npz').open('xb') as f:
            np.savez_compressed(f,w=self.ridge[0],b=self.ridge[1],**values)

    @classmethod
    def load(cls,folder,n):
        from ..scalr_registration import Registration
        def load_side(t):
            d=folder/t
            return Registration.load(d,n=n,readout='neighbor',policy_dir=d,wave_dir=d,
                                     correction_dir=d,budget_dir=d)
        with np.load(folder/f'dual-{n}.npz',allow_pickle=False) as f:
            gates={g:Gate(*(f[g+'_'+k] for k in ('location','coef','cutoff')))
                   for g in GATES if g+'_coef' in f}
            return cls(load_side('raw'),load_side('pagr'),(f['w'],f['b']),gates)
