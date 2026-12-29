"""Offline external-method training augmentation, restricted to matched support IDs."""
from pathlib import Path
import sys
import numpy as np
from experiments.pamf_phase2_practical.io import read, require, write
from experiments.pamf_phase2_practical.data import geometry


def overlay(x, spec, uid, seed, mix):
    from leo_practical.channel import Config, stable_seed, normalize_input, receiver_for_session
    from leo_practical.residual import ResidualChannel
    cfg = Config(fs_hz=mix['route']['fs_hz'],scenario=spec['id'],processing_route='residual',
                 mode='post_sync',equalization_enabled=False,
                 input_processing_state='WiSig_equalized1_center256_unit_rms')
    require(cfg.fractional_delay_half_length==24 and cfg.fs_hz==25000000,'Wrong simulation delay')
    rng = np.random.default_rng(stable_seed(seed,uid,spec['id'],'geometry'))
    orbit = geometry(cfg,spec['mixed_conditional_elevation_range_deg'],rng)
    rx = receiver_for_session(cfg,mix['receiver_seed'],'rx:1-20/day:2021_03_08')
    link = ResidualChannel(cfg,stable_seed(seed,uid,spec['id'],'channel'),rx,geometry=orbit)
    z,_ = normalize_input(x[0].astype(np.float64)+1j*x[1].astype(np.float64))
    y,meta = link.process(np.pad(z,(0,24)))
    require(meta['numerical_filter_latency_samples']==24 and len(y)==280,'Bad reception window')
    y = y[24:280]
    return np.stack([y.real,y.imag]).astype(np.float32)


def build(c, root):
    cfg = c['satellite']
    origin = root.parent/cfg['support_origin']/'capsule'
    cap = root.parent/c['aligned_run']/'open_capsule'
    m = read(origin/'manifest.json')
    mix = read(cfg['mixture'])
    scenes = mix['scenarios']
    require(m['capsule_id']=='osr-dev-rx1-20-clean-20261227-v1' and m['input_view']=='paired_clean'
            and m['phase2_data_status']=='VALIDATED_ONCE' and m['receiver']==c['receiver']
            and m['split_ids']==[f'osr-dev-20261227-clean-k5-c{n}' for n in c['stages']]
            and not m['query_fit_access'] and m['k']==5 and cfg['window']==[24,280]
            and len(scenes)==cfg['views']==6,'Incorrect augmentation source')
    out = root/'satellite'
    out.mkdir()
    total = last = 0
    for n,sid,src in zip(c['stages'],c['splits'],m['split_ids'],strict=True):
        with np.load(origin/(src+'.npz'),allow_pickle=False) as clean, np.load(cap/(sid+'.npz'),allow_pickle=False) as obs:
            ids = obs['ids']
            require(set(clean)=={'ids','iq','names','y','split_id','capsule_id'}
                    and str(clean['split_id'])==src and str(clean['capsule_id'])==m['capsule_id']
                    and str(obs['split_id'])==sid and str(obs['capsule_id'])==c['capsule']
                    and np.array_equal(obs['y'],np.repeat(np.arange(last,n),5))
                    and all(np.array_equal(clean[k],obs[k]) for k in ('ids','names','y'))
                    and clean['iq'].shape==(len(ids),2,256),'Incorrect external support pairing')
            aug = np.asarray([[overlay(x,s,str(uid),cfg['seed'],mix) for s in scenes]
                              for uid,x in zip(ids,clean['iq'],strict=True)])
        with (out/f'support-{n}.npz').open('xb') as f:
            np.savez(f,ids=ids,iq=aug)
        total += len(ids)
        last = n
    write(out/'built.json',dict(config=cfg,scenes=[s['id'] for s in scenes],physical=total,
          views=total*6,read_query=False,alignment='25 MHz [24,280)',route='residual post_sync'))
    print('SATELLITE_SUPPORT_ONLY',total,total*6,flush=True)


if __name__=='__main__':
    config = read(sys.argv[1])
    build(config,Path.cwd().parents[1]/'runs'/config['run_id'])
