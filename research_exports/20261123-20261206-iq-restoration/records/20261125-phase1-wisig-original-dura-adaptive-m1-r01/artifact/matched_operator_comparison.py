"""Source-only pilot. Freeze a structured operator from paired IQ before scoring."""

import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np


ROOT = Path('2510044040/CV-SincNet').resolve()
RUN = '20261125-phase1-wisig-original-dura-adaptive-m1-r01'
sys.path.insert(0, str(ROOT / 'releases' / (RUN + '-release')))
from experiments.pamf_unrolled_restore import wisig_ten_channel_estimator as est
from experiments.pamf_unrolled_restore.wisig_paired_estimator import voltages


def selected(clean, obs):
    """Use the original candidate search, retaining the probes' input coordinates."""
    n = len(clean)
    dictionary = clean[est.OFFSETS]
    d_times = est.T[:, None, None] - est.LAGS[:, None] + est.DERIVATIVE_OFFSETS
    derivative = clean[est.reflect(d_times)] @ est.DERIVATIVE
    empty = np.empty((n, 0), complex)
    neutral = est.whitener(est.T, 0.)
    designs = est.compact(dictionary, obs, est.T)
    base = [np.all(dictionary[:, :, None] == a[:, None, :], axis=0).argmax(axis=0) for a in designs]
    starting = [est.fit_candidate(a, empty, obs, neutral, 1.) for a in designs]
    index = min(range(len(base)), key=lambda i: starting[i].weighted_error * (1 + 2 * starting[i].penalty / n))
    initial = starting[index]
    seed = est.initial_phase(initial.prediction, obs, est.T)
    seed_first = np.array([seed[0], 0.])
    coarse = est.polish(initial.design, seed_first, empty, obs, neutral, 1, 1.)
    residual = obs - min((initial, coarse), key=lambda x: x.weighted_error).prediction
    nuisance = est.randomized_tones(residual, est.T)
    if nuisance.shape[1]:
        coef, _, _ = est.least_squares(nuisance, residual)
        residual -= nuisance @ coef
    whiten = est.whitener(est.T, est.ar_correlation(residual, est.T))
    candidates = []

    def consider(design, ids, kinds, search, phase=None, dim=None):
        fit = (est.fit_candidate(design, nuisance, obs, whiten, search) if phase is None else
               est.polish(design, phase, nuisance, obs, whiten, dim, search))
        candidates.append((fit, design, tuple(ids), tuple(kinds)))

    for design, ids in zip(designs, base):
        consider(design, ids, ('constant',) * len(ids), 1.)
    consider(initial.design, base[index], ('constant',) * len(base[index]), 1., seed_first, 1)
    expansion = np.column_stack((dictionary, dictionary.conj()))
    derivatives = np.column_stack((derivative, derivative.conj()))
    for bank, phase, counts in ((dictionary, None, (2, 4, 7)), (expansion, seed, (2, 4, 7, 10))):
        matrix = whiten(bank if phase is None else bank * np.exp(1j * (est.PHASE @ seed))[:, None])
        y = whiten(obs)
        if nuisance.shape[1]:
            q, _ = np.linalg.qr(whiten(nuisance))
            matrix = matrix - q @ (q.conj().T @ matrix)
            y = y - q @ (q.conj().T @ y)
        for ids in est.pursuit(matrix, y, counts):
            design = bank[:, ids]
            count = len(ids)
            weight = .7 * count
            static = ('constant',) * count
            if phase is None:
                consider(design, ids, static, weight)
                continue
            consider(design, ids, static, weight, seed_first, 1)
            consider(design, ids, static, weight, phase, 2)
            if count in (4, 7):
                consider(np.column_stack((design, design * est.U[:, None])), np.tile(ids, 2),
                         static + ('linear',) * count, weight, phase, 2)
                rate = derivatives[:, ids]
                consider(np.column_stack((design, rate, rate * est.U[:, None])), np.tile(ids, 3),
                         static + ('derivative',) * count + ('linear_derivative',) * count, weight, phase, 2)
    fit, design, ids, kinds = min(candidates, key=lambda row: row[0].weighted_error * (1 + 4 * row[0].penalty / (n - row[0].dof)))
    power = np.sum(abs(design)**2, axis=1)
    nonzero = power > 1e-24
    rotation = np.sum(fit.design * design.conj(), axis=1)[nonzero] / power[nonzero]
    rotation = np.exp(1j * np.interp(est.T, est.T[nonzero], np.unwrap(np.angle(rotation))))
    lags = np.arange(-57, 64)
    direct = np.zeros((n, len(lags)), complex)
    image = np.zeros_like(direct)
    for index, kind, coef in zip(ids, kinds, fit.coefficient):
        bank = image if index >= len(est.LAGS) else direct
        lag = est.LAGS[index % len(est.LAGS)]
        gain = rotation * coef
        if 'linear' in kind:
            gain = gain * est.U
        if 'derivative' in kind:
            offsets = lag - est.DERIVATIVE_OFFSETS - lags[0]
            bank[:, offsets] += gain[:, None] * est.DERIVATIVE
        else:
            bank[:, lag - lags[0]] += gain
    indices = est.reflect(est.T[:, None] - lags)
    actual = clean[indices]
    reconstructed = np.sum(direct * actual + image * actual.conj(), axis=1)
    np.testing.assert_allclose(reconstructed, fit.prediction, atol=2e-7 * max(abs(obs).max(), 1.), rtol=1e-6)
    return direct[:, 57:], image[:, 57:], fit.prediction


def estimate(i):
    clean, received = voltages(CLEAN[i]), voltages(OBSERVED[i])
    direct, image = selected(clean, received)
    values = np.concatenate((direct, image.conj()))
    active = np.flatnonzero(np.any(values != 0, axis=0))
    kernel = np.zeros(64, complex)
    if not len(active):
        return kernel, np.zeros(256, complex), np.zeros(256, complex)
    matrix = values[:, active]
    _, vectors = np.linalg.eigh(matrix.conj().T @ matrix)
    axis = vectors[:, -1]
    kernel[active] = axis.conj()
    gains = matrix @ axis
    return kernel, gains[:256], gains[256:].conj()


def load(path):
    return np.load(path, allow_pickle=False, mmap_mode='r')


def cached(folder, ids):
    k = load(folder / 'kernel.npy')[ids].astype(float)
    c = load(folder / 'coefficients.npy')[ids].astype(float)
    return k[:, 0] + 1j*k[:, 1], c[:, 0] + 1j*c[:, 1], c[:, 2] + 1j*c[:, 3]


def apply(parts, x):
    k, a, b = parts
    reflection = np.r_[np.arange(63, 0, -1), np.arange(256)]
    filtered = np.fft.ifft(np.fft.fft(x[..., reflection], n=512) * np.fft.fft(k, n=512))[..., 63:319]
    return a*filtered + b*filtered.conj()


def error(x, y):
    return np.mean(abs(x-y)**2, axis=-1) / np.maximum(np.mean(abs(y)**2, axis=-1), 1e-4)



import json
import experiments.pamf_unrolled_restore as package
mix_run='20261126-diagnostic-wisig-practical-mixture-s2026112512-r01'
package.__path__.append(str(ROOT/'releases'/f'{mix_run}-release'/'experiments/pamf_unrolled_restore'))
from scipy.special import logsumexp
from experiments.pamf_unrolled_restore import wisig_original_dura_targets as dura
from experiments.pamf_unrolled_restore import wisig_practical_mixture as mix

def rank_one(direct, image):
    values=np.concatenate((direct,image.conj()))
    active=np.flatnonzero(np.any(values!=0,axis=0))
    h=np.zeros(64,complex)
    if not len(active):
        return h,np.zeros(256,complex),np.zeros(256,complex)
    matrix=values[:,active]
    _,vectors=np.linalg.eigh(matrix.conj().T@matrix)
    axis=vectors[:,-1]
    h[active]=axis.conj()
    gains=matrix@axis
    return h,gains[:256],gains[256:].conj()

def dense(x,z):
    d=x[dura.FIR_INDEX]
    c=(d.conj()*z[:,None]).reshape(16,16,64).sum(axis=1)
    n=(d*z[:,None]).reshape(16,16,64).sum(axis=1)
    power=(abs(c)**2+abs(n)**2).sum(axis=0)/(abs(d)**2).sum(axis=0).clip(1e-12)
    h=np.zeros(64,complex); h[power.argmax()]=1.
    best=None
    for i in range(3):
        filtered=d@h
        a,b=dura.modulation(filtered,z)
        loss=np.linalg.norm(a*filtered+b*filtered.conj()-z)
        if best is None or loss<best[0]:
            best=loss,(h,a,b)
        if i==2: break
        direct=a[:,None]*d
        image=b[:,None]*d.conj()
        op=np.column_stack((direct+image,1j*(direct-image)))
        mat=np.vstack((op.real,op.imag))
        gram=mat.T@mat
        gram.flat[::len(gram)+1]+=max(1e-3*np.trace(gram)/len(gram),1e-12)
        values=np.linalg.solve(gram,mat.T@np.r_[z.real,z.imag])
        h=values[:64]+1j*values[64:]
    return best[1]

def mixture(x,y):
    f=mix.fast
    evidence=mix.observed_evidence(x,y,f.TIME,FACTORS,ANCHORS,NOISE)
    wave,sigma=mix.estimate(evidence,CFG['noise_prior'],CFG['relative'])
    logits=[row[3]+CFG['noise_prior']*row[4][:,None]
            -CFG['relative']*np.log(row[5]+.2*row[6][:,None]) for row in evidence]
    total=logsumexp(np.stack(logits))
    delays,_,_=f.coordinates(x,y)
    direct=np.zeros((len(x),len(f.LAGS)),complex)
    image=np.zeros_like(direct)
    for row,weights,factor,index,rank in zip(evidence,logits,FACTORS,ANCHORS,mix.RANKS):
        _,coef,gain,*_,level=row
        core=delays@factor[:,:rank]
        first=delays[:,index]
        phase=np.column_stack((.045*first*f.POSITION,.020*first*f.POSITION**2,
                               .024*core[:,:3].conj(),.001*first.conj()*f.POSITION))
        design=np.column_stack((core,phase))
        _,basis=np.linalg.eigh(design.conj().T@design)
        c=(level/f.rms(x))*(basis@(coef*np.einsum('ijk,jk->i',gain,np.exp(weights-total))))
        direct+=factor[:,:rank]@c[:rank]
        direct[:,index]+=c[rank]*.045*f.POSITION+c[rank+1]*.020*f.POSITION**2
        image+=.024*(factor[:,:3].conj()@c[rank+2:rank+5])
        image[:,index]+=c[rank+5]*.001*f.POSITION
    delayed=x[f.OFFSETS]
    reconstructed=np.sum(direct*delayed+image*delayed.conj(),axis=1)
    np.testing.assert_allclose(reconstructed,wave,rtol=1e-6,atol=1e-8)
    mask=(f.LAGS>=0)&(f.LAGS<64)
    assert mask.sum()==64
    return wave,sigma*CFG['variance_factor'],rank_one(direct[:,mask],image[:,mask])

def predict(job):
    scene,i=job
    x=voltages(CLEAN[i])
    y=voltages(OBSERVED[scene][i])
    d,c,z=selected(x,y)
    m,v,mop=mixture(x,y)
    old=dura.project(x,z)[:3]
    return np.asarray([z,m]), [old,dense(x,z),rank_one(d,c),dense(x,m),mop],v

if __name__=='__main__':
    root=ROOT/'runs'/mix_run
    CFG=json.loads((root/'configuration.json').read_text())
    with np.load(root/'configuration.npz',allow_pickle=False) as f:
        FACTORS,ANCHORS=f['factors'],f['anchors']
        NOISE=[f['noise_'+str(i)] for i in range(len(ANCHORS))]
    source=ROOT/'runs/20261019-phase1-restoration-learned-action-source-s2026092701-r07/cache'
    reference=source/'validation_actions'
    n=128
    rng=np.random.default_rng(2026112601)
    idx=np.sort(rng.choice(1800,n,replace=False))
    assert np.all(load(source/'validation/roles.npy')[idx]=='V')
    CLEAN=load(source/'validation/clean.npy')[idx]
    scenes=sorted(d.name for d in reference.iterdir() if d.is_dir() and d.name.startswith('practical_'))
    OBSERVED={d:load(reference/d/'received.npy')[idx] for d in scenes}
    jobs=[(s,j) for s in scenes for j in range(n)]
    with mp.get_context('fork').Pool(8) as pool:
        candidates=pool.map(predict,jobs,chunksize=8)
    # The full candidate bank is computed before opening the reference-channel arrays.
    probes=(rng.normal(size=(2,n,256))+1j*rng.normal(size=(2,n,256)))/np.sqrt(2.)
    x=voltages(CLEAN)
    checks={}
    for i,s in enumerate(scenes):
        waves,operators,v=zip(*candidates[i*n:(i+1)*n])
        native=cached(reference/s,idx)
        expect_probe=apply(native,probes)
        expect_signal=apply(native,x)
        shapes=[tuple(np.stack(a) for a in zip(*operator)) for operator in zip(*operators)]
        calc=np.column_stack([*(error(a,expect_signal) for a in np.stack(waves).transpose(1,0,2)),
                             *(error(apply(a,x),expect_signal) for a in shapes),
                             *(error(apply(a,probes),expect_probe).mean(axis=0) for a in shapes)])
        assert np.isfinite(calc).all()
        checks[s]=calc
    checks['aggregate']=np.concatenate(list(checks.values()))
    print(json.dumps(dict(n=n,order_wave=['adaptive_raw','mixture_raw','adaptive_12wave','adaptive_64wave','adaptive_structure','mixture_64wave','mixture_structure'],
           order_probe=['adaptive_12wave','adaptive_64wave','adaptive_structure','mixture_64wave','mixture_structure'],
           mean={s:r.mean(axis=0).tolist() for s,r in checks.items()},
           p90={s:np.quantile(r,.9,axis=0).tolist() for s,r in checks.items()}),allow_nan=False),flush=True)
