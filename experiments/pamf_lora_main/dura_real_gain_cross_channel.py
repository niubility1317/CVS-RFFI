"""Render the referenced ten channel families on either native packet grid."""

from hashlib import blake2b
import json

import numpy as np
from scipy.signal import lfilter

from experiments.pamf_lora_main.data import FC_HZ, VIEWS


PROFILES = {
    'practical': tuple(VIEWS[1:]),
    'weak_leo': ('leo_clear_weak','leo_low_elev_weak','leo_rain_weak'),
    'legacy_sat': ('clear_leo','rain_leo','storm_mp'),
    'sparse_doppler': ('sparse_nominal','sparse_wide'),
    'image_ar': ('colored_nominal','colored_reverse'),
    'multipath_burst': ('impulse_nominal','impulse_heavy'),
    'fractional_clock': ('nominal','stress'),
    'accelerating_doppler': ('nominal','stress'),
    'time_selective': ('nominal','stress'),
    'narrowband': ('nominal','stress'),
}
CASES = ('clean',*(f'{family}/{view}' for family,views in PROFILES.items() for view in views))
WIDTH = {'lora':8192, 'wisig':256}
REFERENCE_COMMIT = '54df5bb2db5668d86641b465cfbfef5d442e0c56'


def packet_seed(dataset, case, key, session, namespace):
    text = json.dumps((dataset,case,str(key),session,namespace),separators=(',',':')).encode('utf-8')
    return int.from_bytes(blake2b(text,digest_size=8).digest(),'little') & ((1<<63)-1)


def reflect(indices, width):
    period = 2*(width-1)
    folded = indices % period
    return np.minimum(folded,period-folded)


def fractional_paths(signal, coordinates):
    origin = np.floor(coordinates).astype(np.int64)
    support = origin[...,None]+np.arange(-5,7)
    distance = coordinates[...,None]-support
    weight = np.sinc(distance)*np.sinc(distance/6.)
    return np.sum(signal[reflect(support,len(signal))]*weight,axis=-1)/weight.sum(-1)


def complex_gaussian(rng, n):
    return (rng.normal(size=n)+1j*rng.normal(size=n))/np.sqrt(2.)


def multipath_and_noise(signal, family, view, rng):
    # The source diagnostic recipes use native sample delays and a phase excursion across a packet.
    n = len(signal)
    t = np.arange(n)
    step = t/(n-1)
    wide = view=='sparse_wide'
    base_delay = int(rng.integers(-8,10))
    count = int(rng.integers(2,7))
    extra = np.sort(rng.choice(np.arange(2,29 if wide else 18),count-1,replace=False))
    delay = base_delay+np.r_[0,extra]
    strength = np.r_[1.,.62*np.exp(-np.arange(1,count)/4)]
    taps = strength*np.exp(1j*rng.uniform(-np.pi,np.pi,count))
    motion = rng.uniform(-.33,.33,count) if wide else np.zeros(count)
    path = signal[reflect(t[None,:]-delay[:,None],n)]
    action = (taps[:,None]*path*np.exp(1j*motion[:,None]*step)).sum(0)
    if family=='image_ar':
        action += rng.uniform(.08,.32)*np.exp(1j*rng.uniform(-np.pi,np.pi))*path[0].conj()
    phase = rng.uniform(-4.,4.) if wide else rng.uniform(-2.3,2.3)
    action *= np.exp(1j*phase*step)
    variance = np.mean(np.abs(action)**2)*10**(-rng.uniform(7.,25.)/10.)
    noise = complex_gaussian(rng,n)
    if family=='image_ar':
        low,high = (-.72,-.32) if view=='colored_reverse' else (.35,.78)
        rho = rng.uniform(low,high)
        innovation = np.sqrt(1-rho*rho)
        noise,_ = lfilter([innovation],[1.,-rho],noise,zi=[(1.-innovation)*noise[0]])
    noise *= np.sqrt(variance)
    if family=='multipath_burst':
        probability,multiplier = (.09,13.) if view=='impulse_heavy' else (.035,9.)
        impulse = rng.random(n)<probability
        noise += np.sqrt(multiplier*variance)*complex_gaussian(rng,n)*impulse
    return action+noise


def time_and_interference(signal, family, view, rng):
    n = len(signal)
    t = np.arange(n)
    u = np.linspace(-1.,1.,n)
    stress = view=='stress'
    count = 3 if family=='fractional_clock' else int(rng.integers(2,5))
    delay = int(rng.integers(-9,10))+np.r_[0,np.sort(rng.choice(np.arange(2,26),count-1,replace=False))]
    gain = np.r_[1.,rng.uniform(.25,.7,count-1)]*np.exp(1j*rng.uniform(-np.pi,np.pi,count))
    phase = rng.uniform(-1.7,1.7)*u
    if family=='fractional_clock':
        delay = delay+rng.uniform(-.46,.46,count)
        stretch = rng.uniform(-1.,1.)*(.8 if stress else .32)
        paths = fractional_paths(signal,t[None,:]-delay[:,None]-stretch*u)
    else:
        paths = signal[reflect(t[None,:]-delay[:,None],n)]
    if family=='accelerating_doppler':
        phase += rng.choice([-1.,1.])*rng.uniform(.35,2.2 if stress else 1.1)*u**2
    if family=='time_selective':
        slopes = rng.uniform(-.7,.7,count)*(1.4 if stress else .7)
        motion = rng.uniform(-1.,1.,count)*(1.6 if stress else .75)
        paths = paths*(1+slopes[:,None]*u)*np.exp(1j*motion[:,None]*u)
    action = (gain@paths)*np.exp(1j*phase)
    variance = np.mean(np.abs(action)**2)*10**(-rng.uniform(9.,24.)/10.)
    noise = complex_gaussian(rng,n)*np.sqrt(variance)
    if family=='narrowband':
        for _ in range(2 if stress else 1):
            frequency = rng.uniform(-.49,.49)
            angle = rng.uniform(-np.pi,np.pi)
            power = variance*rng.uniform(.5,2.4 if stress else 1.4)
            noise += np.sqrt(power)*np.exp(1j*(2*np.pi*frequency*t+angle))
            variance += power
    return action+noise


def satellite(signal, dataset, view, seed):
    import torch
    from sat_channel import SatSimConfig, apply_sat_gnd_channel_batch
    from training_controls import SAT_CHANNEL_SCENARIO_CONFIGS

    values = dict(SAT_CHANNEL_SCENARIO_CONFIGS[view])
    if dataset=='lora':
        values.update(fs_hz=1e6,fc_hz=FC_HZ)
    iq = torch.tensor(np.stack((signal.real,signal.imag))[None].tolist(),dtype=torch.float32)
    received,_,_ = apply_sat_gnd_channel_batch(iq,SatSimConfig(**values),gen=torch.Generator().manual_seed(seed))
    data = np.asarray(received[0].tolist(),dtype=np.float32)
    return data[0]+1j*data[1]


def practical(signal, dataset, view, key, session, namespace):
    if dataset=='lora':
        from experiments.pamf_lora_main.w24_native_full_channel import native_full_view

        return native_full_view(signal,view,session,int(key),namespace,fast=True)
    from leo_practical.batch import apply_leo_practical_channel_batch
    from leo_practical.channel import Config

    cfg = Config(fs_hz=25e6,fc_hz=2450e6,scenario=view,processing_route='residual',mode='post_sync',
                 equalization_enabled=False,reference_snr_db=30.,boundary='reflect')
    iq = np.stack((signal.real,signal.imag))[None].astype(np.float64)
    observed,_,_ = apply_leo_practical_channel_batch(
        iq,cfg,seed=2026101901,sample_ids=[str(key)],session_ids=[session],receiver_seed=2026101902,
        realization_namespace=namespace,normalize_input_rms=True,return_meta=False)
    return observed[0,0]+1j*observed[0,1]


def render_native(signal, dataset, case, *, key, session, namespace):
    """Return only the received IQ for one registered physical packet and condition."""
    if (dataset not in WIDTH or signal.shape!=(WIDTH[dataset],) or signal.dtype!=np.complex64
            or not np.isfinite(signal).all() or not session or not namespace):
        raise ValueError('Expected one finite native packet, receiver/session and realization namespace')
    if case not in CASES:
        raise ValueError('Expected a registered cross-channel condition')
    if case=='clean':
        return signal
    family,view = case.split('/')
    seed = packet_seed(dataset,case,key,session,namespace)
    if family=='practical':
        observed = practical(signal,dataset,view,key,session,namespace)
    elif family in ('weak_leo','legacy_sat'):
        observed = satellite(signal,dataset,view,seed)
    elif family in ('sparse_doppler','image_ar','multipath_burst'):
        observed = multipath_and_noise(signal,family,view,np.random.default_rng(seed))
    else:
        observed = time_and_interference(signal,family,view,np.random.default_rng(seed))
    observed = observed.astype(np.complex64,copy=False)
    if observed.shape!=signal.shape or not np.isfinite(observed).all():
        raise ValueError('Cross-channel renderer changed native shape or produced nonfinite IQ')
    return observed
