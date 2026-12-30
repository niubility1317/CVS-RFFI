"""Versioned SCALR interface for independent WiSig open-set registration."""
import importlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
from experiments.pamf_phase2_practical.io import read, require

RUN = '20261230-phase2-scalr-protected-budget-wisig-s2026092701-r148'
COMMIT = 'c26e22502728060041f20a66e84b27fc838b755a'
R97 = '20261228-phase2-scalr-r88-pagr-dual-wisig-s2026092701-r97'
R02 = '20261226-phase2-osr-continual-wisig-s2026092701-r02'
STAGES = (6,8,11,16,26)
PARENT = '20261101-phase2-r42-mix16-mgpu-m4-r07'
POSITION = 'pamf2701-r42-raw-pgt2e-24-r148'
FIRST = '20261230-phase2-osr-budget-wisig-s2026092701-r244'
TWO_DAYS = '20261230-phase2-osr-budget-wisig-s2026092701-r246'


def panel(c):
    return TWO_DAYS if 'dates' in c else FIRST


def check(c):
    source=panel(c)
    if source==TWO_DAYS:
        require(c['dates']==['2021_03_08','2021_03_01'],'Support dates changed')
    tag='r246' if source==TWO_DAYS else 'r244'
    seeds=(2026123013,2026123014) if source==TWO_DAYS else (2026123011,2026123012)
    require((c['upstream_run'],c['upstream_commit'],c['classifier'],c['anchor']) ==
            (RUN,COMMIT,'R148','R120') and c['input_path']=='S0Q0' and c['paths']==['practical']
            and c['reference_run']==R02 and c['aligned_run']==R97 and c['parent']==PARENT
            and c['seed']==2026092701 and c['receiver']=='1-20' and tuple(c['stages'])==STAGES
            and c['shots']==20 and c['capsule']==source+':RX1-20'
            and c['splits']==[f'osr-24-{tag}-k20-c{n}' for n in STAGES]
            and c['scope']=='EXPOSED_HISTORICAL_DIAGNOSTIC_ONLY'
            and c['recovery']=='PAGR-Net/PGT2-E' and c['recovery_run']=='20261228-phase1-wisig-crop24-cde-m3-r01'
            and c['recovery_code']=='20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01'
            and c['recipe']==['PGD0',1.04,1.,2.25,.25] and c['build_support']==(c['run_id']==source)
            and (c['support_seed'],c['opaque_seed'])==seeds,
            'Out-of-contract enrollment, recovery or classifier')


def published(project, c, module):
    check(c)
    p = Path(project)/'releases'/(RUN+'-release')/'experiments/pamf_phase2_practical'
    pkg = 'osr_published_r148_c26e2250'
    if pkg not in sys.modules:
        spec=importlib.util.spec_from_file_location(pkg,p/'__init__.py',submodule_search_locations=[str(p)])
        package=importlib.util.module_from_spec(spec)
        sys.modules[pkg]=package
        spec.loader.exec_module(package)
    api=importlib.import_module(pkg+'.'+module)
    require(p.resolve() in Path(api.__file__).resolve().parents,'Wrong upstream release')
    return api


def original(runs):
    d = runs/R97/'open_capsule'
    m = read(d/'manifest.json')
    require(m['protocol_schema']=='p2_min_v1' and m['phase2_data_status']=='VALIDATED_ONCE'
            and m['capsule_id']==R97+':RX1-20' and m['receiver']=='1-20'
            and m['split_ids']==[f'osr-crop24-r97-k5-c{n}' for n in (6,11,16,26)] and m['k']==5
            and not m['query_fit_access'] and not m['clean_source_runtime_access']
            and m['single_leo_observation'] and m['alignment']['window']==[24,280],
            'Wrong R97 open input')
    return d,m


def support(runs,c):
    check(c)
    d=runs/panel(c)/'open_capsule'
    m=read(d/'manifest.json')
    require(m['protocol_schema']=='p2_min_v1' and m['phase2_data_status']=='VALIDATED_ONCE'
            and m['capsule_id']==c['capsule'] and m['receiver']==c['receiver']
            and m['split_ids']==c['splits'] and m['k']==c['shots']
            and not m['query_fit_access'] and not m['clean_source_runtime_access']
            and m['single_leo_observation'] and m['alignment']['window']==[24,280]
            and m.get('dates')==c.get('dates') and m['query_parent']==R97+':RX1-20','Wrong support capsule')
    start=0
    seen=set()
    for n,sid in zip(STAGES,c['splits'],strict=True):
        with np.load(d/(sid+'.npz'),allow_pickle=False) as f:
            require(set(f)=={'ids','iq','y','names','split_id','capsule_id'}
                    and f['split_id'].item()==sid and f['capsule_id'].item()==c['capsule'],
                    'Unexpected registration schema')
            names,ids,y,x=f['names'].tolist(),f['ids'],f['y'],f['iq']
        require(len(names)==n-start and np.array_equal(y,np.repeat(np.arange(start,n),c['shots']))
                and x.shape==(len(y),2,256) and x.dtype==np.float32 and np.isfinite(x).all()
                and len(set(ids)-seen)==len(ids)==len(y),'Invalid support delta')
        seen.update(ids)
        yield n,sid,names,ids,y,x
        start=n
