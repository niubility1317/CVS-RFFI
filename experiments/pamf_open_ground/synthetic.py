"""Synthetic E50 episodes adapted from virtual_fields.py, project b3c92c7.
No captured packet or identity is used to generate the field or receiver.
"""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.signal import resample_poly

from .source import require
from .virtual import reference, nonlinear
from .worker import SCENES

TRAIN=2026122934
HELD=2026122935
N=36
T, KEEP, SHORT, LONG = reference()
USED = T != 0
FREQUENCIES = T[USED] % 64


def profile(x):
    return x-x.mean()


def delay(x, n):
    return np.pad(x[..., :-n], [(0, 0)] * (x.ndim - 1) + [(n, 0)])


def preamble():
    # 100 Msps. One long period spans 320 samples. Include its 160-sample GI.
    def symbol(coeff):
        a = np.zeros(320, complex)
        a[T % 320] = coeff
        return np.fft.ifft(a) * 320
    s, l = symbol(SHORT), symbol(LONG)
    return np.r_[np.tile(s[:80], 10), l[-160:], l, l]


def fifth_projection():
    def contrast(order):
        s, l = (nonlinear(x, order)[KEEP] for x in (SHORT, LONG))
        return profile(s / SHORT[KEEP] - l / LONG[KEEP])
    d3, d5 = contrast(3), contrast(5)
    return np.vdot(d3, d5) / np.vdot(d3, d3)


def basis(x):
    b3 = x * abs(x)**2
    rest = b3 * abs(x)**2 - fifth_projection() * b3
    return np.stack([delay(x, 4), x.conj(), b3, rest, delay(b3, 4)])


def rms(x):
    return np.sqrt(np.mean(abs(x)**2, axis=-1, keepdims=True))


def cn(rng, shape):
    return (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)) / np.sqrt(2)


def rx(rng):
    return .018 * cn(rng, ()), -.004 + .002 * cn(rng, ()), rng.normal()*6500


def environment(rng, count, receiver):
    # Independent packet/channel draws. Common random numbers across mechanisms.
    m = (count, 1)
    phase = np.exp(2j*np.pi*rng.random(m))
    h = np.c_[phase, .25*cn(rng, m), .13*cn(rng, m)]
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    freq = receiver[2] + rng.normal(0, 1200, m)
    noise = cn(rng, (count, X.size)) * np.sqrt(5) * 10**(-rng.uniform(25, 35, m)/20)
    return receiver, h, freq, noise


def rotate(a, freq, sample_rate):
    return a * np.exp((2j*np.pi/sample_rate) * freq * np.arange(a.shape[-1]))


def channel(a, env):
    (im, amp, _), h, freq, noise = env
    v = a*h[:, :1] + delay(a, 5)*h[:, 1:2] + delay(a, 15)*h[:, 2:3]
    v = rotate(v, freq, 1e8)
    v = v + im*v.conj() + amp*v*abs(v)**2 + noise
    return resample_poly(resample_poly(v, 1, 4, axis=1), 4, 5, axis=1)


def offset(a, lag):
    return np.angle((a[:, lag:] * a[:, :-lag].conj()).sum(1, keepdims=True))/(2*np.pi*lag)


def equalize(y):
    # Known start. Approximate CFO, LTF estimate, MMSE and frequency reinsertion.
    coarse = offset(y[:, 16:160], 16)
    v = rotate(y, -coarse, 1)
    fine = offset(v[:, 192:320], 64)
    v = rotate(v, -fine, 1)
    fft = np.fft.fft(v.reshape(-1, 5, 64), axis=2) / 64
    active = fft[:, :, FREQUENCIES]
    h = active[:, 3:5].mean(1) / LONG[USED]
    nv = np.mean(abs(active[:, 3]-active[:, 4])**2, axis=1, keepdims=True) * 52/2
    weight = h.conj() / np.maximum(abs(h)**2 + nv, 1e-12)
    out = np.zeros_like(fft)
    out[:, :, FREQUENCIES] = active * weight[:, None]
    z = np.fft.ifft(out, axis=2).reshape(-1, 320) * 64
    out = resample_poly(rotate(z, coarse+fine, 1), 5, 4, axis=1)[:, :256]
    return out/rms(out)


X=preamble()
BASIS=basis(X)


def hardware(rng,kind):
    # 18 families. A and B depart in opposite directions from the same radio.
    require(kind in ('mirror','blend'),'Unexpected field family')
    base=cn(rng,(18,5))*[.025,.025,.009,0,.004]
    base[:,2]-=.018
    unit=np.exp(2j*np.pi*rng.random((18,5)))/rms(BASIS).T
    if kind=='mirror':
        unit[:,[0,2,3,4]]=0
    diff=unit*(.02*rms(X)/rms(unit @ BASIS))
    return np.r_[base+diff,base-diff]


def synthesize(seed,kind,practical,*,paired=False,return_clean=False):
    from leo_practical.channel import Config,receiver_for_session,stable_seed,normalize_input
    from leo_practical.residual import ResidualChannel
    require(not paired or seed==TRAIN,'Matched nuisances are training-only')
    rng=np.random.default_rng(seed)
    radios=X+hardware(rng,kind)@BASIS
    blocks=[]
    clean=[]
    for j in range(6):
        env=environment(rng,N*11,rx(rng))
        if paired:
            # Match the partner to the first member, without changing the random draw stream.
            receiver,*draws=env
            env=(receiver,*(np.concatenate([x[:len(x)//2]]*2) for x in draws))
        z=equalize(channel(radios.repeat(11,axis=0),env)).reshape(N,11,256)
        if return_clean:
            clean.append(np.stack((z.real,z.imag),axis=2))
        # Five clean supports per radio. Six different query packets per receiver.
        if practical:
            for k,scene in enumerate(SCENES[1:]):
                cfg=Config(fs_hz=25e6,fc_hz=2462e6,scenario=scene,processing_route='residual',
                           mode='post_sync',equalization_enabled=False,reference_snr_db=30.,boundary='reflect')
                receiver=receiver_for_session(cfg,seed,f'virtual-rx{j}')
                for tx in range(N):
                    x,_=normalize_input(z[tx,5+k])
                    z[tx,5+k],_=ResidualChannel(cfg,stable_seed(seed,'virtual',j,tx%18 if paired else tx,scene),receiver).process(x)
        blocks.append(np.stack((z.real,z.imag),axis=2))
    a=np.array(blocks,dtype=np.float32)
    require(a.shape==(6,N,11,2,256) and np.isfinite(a).all(),'Invalid virtual IQ')
    return (a,np.array(clean,dtype=np.float32)) if return_clean else a


def schedule(seed,blocks):
    # Each radio is known once and unregistered once per block of six episodes.
    rng=np.random.default_rng(seed+100)
    plan=[]
    for _ in range(blocks):
        families=rng.permutation(18).reshape(3,6)
        flip=rng.integers(2,size=(3,6))
        scenarios=rng.permutation(6)
        for i in range(6):
            fam=families[i%3]
            side=flip[i%3] if i<3 else 1-flip[i%3]
            known=fam+18*side
            unseen=fam+18*(1-side)
            a,b=rng.choice(6,2,replace=False)
            plan.append((a,b,scenarios[i],known,unseen))
    return plan


class Episodes:
    def __init__(self,mode):
        self.mode=mode
        self.plan=schedule(TRAIN,111)
        self.samples=torch.utils.dlpack.from_dlpack(
            synthesize(TRAIN,'mirror' if mode=='vmirror' else 'blend',mode!='vclean')).cuda()
        self.shuffle=np.array([np.random.default_rng(i+TRAIN+400).permutation(12)
                               for i in range(len(self.plan))]) if mode=='vshuffle' else None

    def batch(self,i):
        a,b,s,known,unseen=self.plan[i]
        support=self.samples[int(a),known.tolist(),:5].reshape(30,2,256)
        probes=np.r_[known,unseen]
        if self.shuffle is not None:
            probes=probes[self.shuffle[i]]
        query=self.samples[int(b),probes.tolist(),5+int(s)]
        return torch.cat([support,query])


def competition(genuine,negative,ratio):
    if not ratio:
        return F.softplus(32*(negative-genuine)).mean()
    # A common contraction of both distances cannot reduce this loss above the floor.
    log_g=(1.-genuine).clamp_min(1.e-5).log()
    log_n=(1.-negative).clamp_min(1.e-5).log()
    return F.softplus(log_g-log_n).mean()


def episodic(z,*,ratio=False):
    require(z.shape==(42,160),'Expected 6 x 5 supports, six members and six outside')
    z=F.normalize(z,dim=-1)
    prototypes=F.normalize(z[:30].reshape(6,5,160).mean(1),dim=-1)
    known,unknown=(z[30:]@prototypes.T).chunk(2)
    genuine=known.diagonal()
    rival=known.masked_fill(torch.eye(6,dtype=torch.bool,device=z.device),-torch.inf).amax(1)
    intruder=unknown.amax(1)
    # Each intruder's sibling is registered. All six prototypes compete.
    wrong=competition(genuine,rival,ratio)
    outside=competition(genuine,intruder,ratio)
    aux=.5*(wrong+outside)
    stats=torch.stack([genuine.mean(),rival.mean(),intruder.mean(),(genuine>rival).float().mean(),
                       (genuine>intruder).float().mean(),wrong,outside])
    return aux,stats.detach()


def score_features(z,tau,seed=HELD):
    from .metrics import ranking,unit
    require(z.shape==(6,N,11,160) and np.isfinite(z).all(),'Invalid unseen radio features')
    z=unit(z.astype(float))
    results=[]
    for a,b,s,k,u in schedule(seed,30):
        c=unit(z[a,k,:5].mean(1))
        known=z[b,k,5+s]@c.T
        unknown=z[b,u,5+s]@c.T
        best=known.max(1)
        neg=unknown.max(1)
        credit=(known.diagonal()==best)/(known==best[:,None]).sum(1)
        auc,oscr,c10=ranking(best,neg,credit)
        results.append([auc,oscr,c10,credit.mean(),(neg<tau).mean(),((best>=tau)*credit).mean(),
                        (known.diagonal()>neg).mean()])
    keys=['auc','oscr','ccr10','closed6','R','A','sibling_rank']
    return dict(zip(keys,np.mean(results,axis=0).tolist()),episodes=len(results),radios=N)


# Directional tasks use nuisance matching only in training. score_features always
# receives independently generated packets, including the two members of a family.
DELTA_ROWS=[m+ctrl for m in ('dclean','dcross','dfree','dmirror') for ctrl in ('','flip')]


class DifferenceEpisodes:
    def __init__(self,mode):
        require(mode in DELTA_ROWS,'Invalid direction experiment')
        self.plan=schedule(TRAIN,111)
        a=synthesize(TRAIN,'mirror' if mode.startswith('dmirror') else 'blend',
                     not mode.startswith('dclean'),paired=not mode.startswith('dfree'))
        self.samples=torch.utils.dlpack.from_dlpack(a).cuda()
        self.flip=mode.endswith('flip')
        rng=np.random.default_rng(TRAIN+855)
        self.swap=[rng.permutation(6)[:3] for _ in self.plan] if self.flip else None

    def batch(self,i):
        a,b,s,first,second=self.plan[i]
        left=np.r_[first,second]
        right=left.copy()
        if self.flip:
            ix=self.swap[i]
            right[ix]=second[ix]
            right[ix+6]=first[ix]
        ref=self.samples[int(a),left.tolist(),:5].reshape(60,2,256)
        query=self.samples[int(b),right.tolist(),5+int(s)]
        return torch.cat([ref,query])


def difference_loss(z):
    require(z.shape==(72,160),'Expected 12 x 5 supports and 12 independent-RX probes')
    z=F.normalize(z,dim=-1)
    ref=F.normalize(z[:60].reshape(12,5,160).mean(1),dim=-1)
    delta_a=ref[:6]-ref[6:]
    delta_b=z[60:66]-z[66:]
    signed=F.cosine_similarity(delta_a,delta_b,dim=1,eps=1.e-4)
    loss=1.-signed.mean()
    stats=torch.stack([delta_a.norm(dim=1).mean(),delta_b.norm(dim=1).mean(),
                       signed.mean(),(signed>0).float().mean(),loss])
    return loss,stats.detach()


ENERGY_WEIGHTS={'eratio':.005,'eflip':.005,'elow':.001,'ehigh':.02,
                'esignal':.005,'enoise':.005,'efree':.005,'ejoint':.005}
ENERGY_ROWS=list(ENERGY_WEIGHTS)
FRESH=[2026122937,2026122938,2026122939]


def energy_ratio(drift,separation,mode):
    require(mode in ENERGY_WEIGHTS,'Unknown energy objective')
    if mode=='esignal':
        drift=drift.detach()
    if mode=='enoise':
        separation=separation.detach()
    return torch.log1p(drift/(separation+1.e-5)).mean()


def energy_loss(z,mode):
    require(z.shape==(72,160),'Expected 12 x 5 supports and 12 probes')
    z=F.normalize(z,dim=-1)
    support=F.normalize(z[:60].reshape(12,5,160).mean(1),dim=-1)
    query=z[60:]
    a=support[:6]-support[6:]
    b=query[:6]-query[6:]
    drift=(support-query).square().sum(-1).reshape(2,6).mean(0)
    separation=.5*(a.square().sum(-1)+b.square().sum(-1))
    loss=energy_ratio(drift,separation,mode)
    cosine=F.cosine_similarity(a,b,dim=-1,eps=1.e-4).mean()
    if mode=='ejoint':
        loss=loss+(1.-cosine)
    return loss,torch.stack([drift.mean(),separation.mean(),cosine,loss]).detach()
