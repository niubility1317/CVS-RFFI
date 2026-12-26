"""Registration by conditional expansion. Every past decision is recomputed for ONE input."""
from pathlib import Path
import numpy as np

from .gallery import Library, views
from .verifier import unit

VERSION = 'osr-expansion-1'
PRIMARY = 'conditional'
ARMS = ('native','cycle','refresh','intersection','winner','additive','native_guard','conditional')


def real(z):
    return np.concatenate([z.real,z.imag],axis=1)


def cycle(iq):
    """Five phase-invariant probes, no extra channel simulation or reference IQ."""
    x = iq[:,0].astype(np.float64)+1j*iq[:,1]
    x /= np.maximum(np.mean(abs(x)**2,axis=1,keepdims=True)**.5,1e-10)
    # Repeated short training field at 25 MHz; ignore the two edge periods.
    b = x[:,20:180].reshape(-1,8,20)
    adj = (b[:,1:]*b[:,:-1].conj()).sum((1,2))
    aligned = b*np.exp(-1j*np.angle(adj)[:,None,None]*np.arange(8)[None,:,None])
    template = aligned.mean(1)
    autocorr = np.column_stack([(x[:,i:]*x[:,:-i].conj()).mean(1) for i in range(1,65)])
    folded = np.concatenate([template*np.roll(template.conj(),k,axis=1) for k in (0,1,2,4,8)],axis=1)
    first = np.fft.fft(aligned[:,:4].mean(1))
    last = np.fft.fft(aligned[:,4:].mean(1))
    cross = first*last.conj()/(.05+abs(first)**2+abs(last)**2)
    amp = np.concatenate([abs(template),abs(aligned-template[:,None]).mean(1),
                          np.sqrt((abs(x)**2).reshape(-1,32,8).mean(2))],axis=1)
    # Deviations from the common waveform within the same packet.
    drift = (aligned*template[:,None].conj()).mean(2)
    coherence = (b[:,1:]*b[:,:-1].conj()).mean(2)
    quality = np.concatenate([real(drift),real(coherence),np.mean(abs(b)**4,axis=2)],axis=1)
    return np.stack([np.pad(unit(v),((0,0),(0,320-v.shape[1])))
                     for v in (real(autocorr),real(folded),real(cross),amp,quality)],1)


def features(mapped,orbit,iq):
    return np.concatenate([views(mapped,orbit),cycle(iq)],axis=1)


def evidence(lib,q):
    return (lib.geometry.pair(q)-lib.mid)@lib.w


def mixture(s):
    return np.logaddexp.reduce(s,axis=1)-np.log(s.shape[1])


def innovation(s,cut):
    old,batch = s[:,:cut],s[:,cut:]
    return mixture(batch)-mixture(old),batch.max(1)-old.max(1)


def threshold(x,cut):
    c,k = x.shape[:2]
    logits = np.concatenate([evidence(Library(np.delete(x,i,axis=1)),x[:,i]) for i in range(k)])
    g = mixture(logits)
    if cut:
        # OOF probes of previous identities give the null for the new batch.
        held = logits[np.tile(np.arange(c)<cut,k)]
        d,_ = innovation(held,cut)
        limit = np.quantile(d,.98,method='higher')
    else:
        limit = 0.
    return np.array([np.quantile(g,.05),limit])


def advance(prior,current,win,gain,kind):
    if kind=='intersection':
        return np.minimum(current,prior)
    gate = win if kind=='winner' else np.minimum(win,gain)
    if kind=='additive':
        return np.maximum(prior,np.minimum(current,gate))
    return np.minimum(current,np.maximum(prior,gate))


class Expansion:
    def __init__(self,x,counts,cuts):
        self.x,self.counts,self.cuts = x,counts,cuts
        self.snapshot = [(Library(x[:n,:,:16]),Library(x[:n])) for n in counts]
        self.physical = Library(x[:,:,16:])

    @classmethod
    def register(cls,batch,previous=None):
        fresh = unit(batch)
        if fresh.ndim!=4 or fresh.shape[1:]!=(5,21,320) or not len(fresh):
            raise ValueError('Expected current C x 5 x 21 x 320')
        if previous is None:
            x,counts,old = fresh,[],[]
        else:
            x = np.concatenate([previous.x,fresh])
            counts,old = previous.counts,previous.cuts.tolist()
        cut = counts[-1] if counts else 0
        now = [threshold(x[:,:,:16],cut),threshold(x,cut),threshold(x[:,:,16:],cut)]
        return cls(x,counts+[len(x)],np.asarray(old+[now]))

    def scores(self,q):
        q = unit(q)
        internal = {}
        trace = []
        for i,(native,joint) in enumerate(self.snapshot):
            s = evidence(joint,q)
            a = evidence(native,q[:,:16])
            g = mixture(s)-self.cuts[i,1,0]
            p = mixture(a)-self.cuts[i,0,0]
            if i==0:
                internal = {name:g for name in ('intersection','winner','additive','conditional')}
                native_guard = p
                trace.append(g)
                continue
            cut = self.counts[i-1]
            d,win = innovation(s,cut)
            gain = d-self.cuts[i,1,1]
            for name,prev in internal.items():
                internal[name] = advance(prev,g,win,gain,name)
            da,wa = innovation(a,cut)
            native_guard = advance(native_guard,p,wa,da-self.cuts[i,0,1],'conditional')
            trace.extend((g,win,gain))
        phys = mixture(evidence(self.physical,q[:,16:]))-self.cuts[-1,2,0]
        values = dict(native=p,cycle=phys,refresh=g,native_guard=native_guard,**internal)
        return np.column_stack([values[k] for k in ARMS]),np.column_stack(trace)

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unknown candidate')
        score,h = self.scores(feature[None])
        margin = float(score[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),accepted=margin>=0,margin=margin,
                    evidence=h[0].tolist(),version=VERSION)

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,counts=self.counts,cuts=self.cuts)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['support']):
                raise ValueError('Invalid expansion snapshot')
            return cls(f['support'],f['counts'].tolist(),f['cuts'])
