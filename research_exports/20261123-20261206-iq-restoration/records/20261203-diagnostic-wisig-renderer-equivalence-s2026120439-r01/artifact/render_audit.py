"""Compare the archived renderers on the same registered source U only."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch

project = Path("n607-project:")
cache_root = project/'runs/20261201-phase1-wisig-unified-source-coverage-s2026120369-r02'
source_root = project/'runs/20261019-phase1-reception-restoration-selfsup-manysig-m6-r02/cache/train'
arch = project/'releases'
paths = {
    'old_render':arch/'cvs_residual_sixscene_20261002_r01/code/leo_practical',
    'new_render':arch/'pamf_stage2_inference_20261021_r01/code/leo_practical',
}
def load_package(alias,path):
    spec=importlib.util.spec_from_file_location(alias,path/'__init__.py',submodule_search_locations=[str(path)])
    mod=importlib.util.module_from_spec(spec)
    sys.modules[alias]=mod
    spec.loader.exec_module(mod)
    return mod

old,new=[load_package(k,v) for k,v in paths.items()]
freeze=json.loads((cache_root/'fit.json').read_text())
assert freeze['source_U']==6480
cache=torch.load(str(cache_root/'legal-source-pairs.pt'),map_location='cpu',weights_only=True,mmap=True)
all_rows=np.asarray(cache['physical_u_rows'],dtype=np.int64)
assert tuple(all_rows.shape)==(6480,) and len(np.unique(all_rows))==6480
rng=np.random.default_rng(2026120439)
take=np.stack([432*g+rng.choice(432,32,replace=False) for g in range(15)]).ravel()
rows=all_rows[take]
roles=np.load(source_root/'roles.npy',mmap_mode='r',allow_pickle=False)[rows]
assert np.unique(roles).tolist()==['U_s'], 'Expected hidden TX source role only'
physical=np.load(source_root/'physical_ids.npy',mmap_mode='r',allow_pickle=False)[rows].tolist()
rx=np.load(source_root/'rx.npy',mmap_mode='r',allow_pickle=False)[rows]
day=np.load(source_root/'day.npy',mmap_mode='r',allow_pickle=False)[rows]
records=np.asarray(np.load(source_root/'clean.npy',mmap_mode='r',allow_pickle=False)[rows],dtype=np.float64)
assert records.shape==(480,2,256)
source_sessions=[f'rx{a}:day{d}:eq1' for a,d in zip(rx,day,strict=True)]
virtual_sessions=['virtual_source_audit']*len(records)
src_clean=np.from_dlpack(cache['clean'].index_select(0,torch.tensor(take.tolist(),dtype=torch.long)))
raw=records[:,0]+1j*records[:,1]
norm=raw/np.sqrt((abs(raw)**2).mean(-1,keepdims=True))
def distribution(values):
    return [float(x) for x in np.quantile(values,(0,.05,.5,.95,1))]
def compare(a,b):
    den=(np.square(a).sum(1)).mean(-1).clip(min=1.e-10)
    err=(np.square(a-b).sum(1)).mean(-1)
    return dict(exact=int(np.all(a==b,axis=(1,2)).sum()),relative_rms=distribution(np.sqrt(err/den)))
def render(pkg,mode,scene,sessions):
    facts=dict(fs_hz=25e6,fc_hz=2450e6,scenario=scene,processing_route='residual',
               mode='post_sync',equalization_enabled=False,reference_snr_db=30.,boundary='reflect')
    if mode=='formal':
        facts.update(input_processing_state='WiSig_equalized1_center256_unit_rms')
    cfg=pkg.Config(**facts)
    y,_,_=pkg.apply_leo_practical_channel_batch(records,cfg,seed=2026120447,sample_ids=physical,
                           session_ids=sessions,realization_namespace='legal-source-renderer-audit-v1',
                           receiver_seed=2026120457,normalize_input_rms=True,return_meta=False)
    assert y.shape==(480,2,256) and y.dtype==np.float32 and np.isfinite(y).all()
    return y
results={}
for scene in ('practical_high','practical_mid','practical_low_suburban',
              'practical_high_urban','practical_mid_urban','practical_low_urban'):
    p=render(new,'source',scene,source_sessions)
    q=render(old,'formal',scene,source_sessions)
    v=render(new,'source',scene,virtual_sessions)
    results[scene]=dict(archive_path=compare(p,q),session_only=compare(p,v),
                        source_observed_rms=distribution(np.sqrt(np.square(p).sum(1).mean(-1))))
print(json.dumps(dict(status='ANALYZED',source=True,target_IQ_reads=0,TX_label_reads=0,
     n=480,sessions=15,by_scene=results,raw_source_rms=distribution(np.sqrt((abs(raw)**2).mean(-1))),
     cache_true_unit_mismatch=distribution(np.sqrt((abs(src_clean-norm)**2).mean(-1))))))


