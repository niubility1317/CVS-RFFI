"""Measure coherent energy and cubic coupling in the unoccupied bins of a repeated WiSig field."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import association_verifier as observed,joint_history_verifier as history,orbit_radius_verifier as radial
from .association_verifier import INPUT,encode,combine
from .preamble import align
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-stf-edge-coupling-c8-v1"
SIZE=48
WIDTH,AUX=observed.WIDTH+SIZE,observed.AUX
FIELDS=("cubic","control","coherence","energy","noise","occupied","joint")
METHODS=("cubic","paired","guarded","control","coherence","energy","noise","occupied","joint","named",
         "veto","current","raw","raw_control","raw_coherence","raw_noise")
PRIMARY="cubic"
ACTIVE=np.r_[-6:0,1:7]
EDGE=np.r_[-9:-6,7:10]
NEAR=np.r_[-6:-3,4:7]


def products(active):
    # No wraparound: k and k+20 have different phase under fractional timing offsets.
    a,b,c=np.meshgrid(np.arange(12),np.arange(12),np.arange(12),indexing="ij")
    frequency=ACTIVE[a]-ACTIVE[b]+ACTIVE[c]
    cubic,control=[],[]
    for k in EDGE:
        i,j,l=(m[frequency==k] for m in (a,b,c))
        z=active[:,i]*active[:,j].conj()*active[:,l]
        cubic.append(z.sum(1))
        # Same frequency, same phase and delay transformation; different triple weights.
        control.append((z*np.cos((ACTIVE[i]-ACTIVE[l])*np.pi/3.)).sum(1))
    return np.stack(cubic,1),np.stack(control,1)


def edge_statistics(y):
    mean=y.mean(1)
    noise=(np.abs(y-mean[:,None])**2).sum(1)/(y.shape[1]-1.)
    # Mean of all off-diagonal products over the repeated short symbols.
    unbiased=np.abs(mean)**2-noise/y.shape[1]
    return mean,noise,unbiased


def response(iq):
    wave,_=align(iq)
    y=np.fft.fft(wave[:,20:180].reshape(-1,8,20),axis=2)/20.
    mean,noise,cross=edge_statistics(y)
    off=mean[:,EDGE]
    a,b=products(mean[:,ACTIVE])
    def phase(reference):
        denom=np.sqrt((abs(off)**2+noise[:,EDGE]/8.+1.e-12)*(abs(reference)**2+1.e-12))
        z=off*reference.conj()/denom
        return np.column_stack((z.real,z.imag))
    u=np.arcsinh(8.*cross[:,EDGE]/(noise[:,EDGE]+1.e-12))
    energy=np.log((abs(y[:,:,EDGE])**2).mean(1)+1.e-12)
    variability=np.log(noise[:,EDGE]+1.e-12)
    occupied=np.log((abs(y[:,:,NEAR])**2).mean(1)+1.e-12)
    return np.column_stack((phase(a),phase(b),u,energy,variability,occupied))


def measure(iq):
    x,e=observed.measure(iq)
    return np.column_stack((x,response(iq[:,-512:].reshape(-1,2,256)))),e


def readout(model,x):
    m,pred,var,post,_=model
    # Heavy-tailed analogue of the same-device versus new-device predictive contrast.
    v=.5*np.log(var/post)+2.5*(np.log1p((x[:,None]-m)**2/(4.*var))-
                                  np.log1p((x[:,None]-pred)**2/(4.*post)))
    pieces=[v[:,:,j:k].mean(2) for j,k in ((0,12),(12,24),(24,30),(30,36),(36,42),(42,48))]
    pieces.append(.5*(pieces[0]+pieces[2]))
    z=np.stack(pieces,axis=2)
    return logsumexp(z,axis=1)-np.log(len(pred)),pieces[0]


def calibrate(values,error):
    base,info=history.calibrate(values[:,:,:-SIZE],error)
    models,records=[],[]
    for n in STAGES:
        if n>len(values):
            break
        v=values[:n,:,-SIZE:]
        pos,neg=[],[]
        for j in range(5):
            reduced=np.delete(v,j,axis=1)
            for name in range(n):
                keep=np.arange(n)!=name
                q,_=readout(radial.fit(reduced[keep]),v[:,j])
                pos.append(q[keep])
                neg.append(q[name])
        p,q=np.concatenate(pos),np.stack(neg)
        a,b=p.mean(0),q.mean(0)
        var=.5*(p.var(0)+q.var(0))
        w=(a-b)/var.clip(1.e-8)
        require(np.isfinite(w).all(),"Invalid spectral calibration")
        model=radial.fit(v)
        models.append((n,model,.5*(a+b),w))
        records.append(dict(n=n,positive=a.tolist(),negative=b.tolist(),variance=var.tolist(),
                       above_noise=(v[:,:,24:30]>0.).mean((0,1)).tolist(),
                       median_snr=np.median(np.sinh(v[:,:,24:30]),axis=(0,1)).tolist(),
                       magnitude=np.hypot(v[:,:,:6],v[:,:,6:12]).mean((0,1)).tolist()))
    return (base,models),dict(edge=records,**info)


def scores(model,x,e):
    base,models=model
    prev=history.scores(base,x[:,:-SIZE],e)
    a=prev[:,:,history.METHODS.index("paired")]
    g=prev[:,:,history.METHODS.index("guarded")]
    extra=np.empty((*a.shape,8))
    start=0
    for n,state,mu,w in models:
        mix,named=readout(state,x[:,-SIZE:])
        z=(mix-mu)*w
        extra[:,start:n,:7]=z[:,None]
        extra[:,start:n,7]=named[:,start:n]
        start=n
    c,t,r,h,b,p,j,q=np.moveaxis(extra,2,0)
    return np.stack((a+c,a,g,a+t,a+r,a+h,a+b,a+p,a+j,a+q,a+np.minimum(c,0.),
                     a+z[:,:1],c,t,r,b),axis=2)


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
