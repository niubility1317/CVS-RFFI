"""Source-only enrollment stress test. Neither the selector nor the scorer needs a target record."""
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch

from . import changing_roster, gallery_audit, outsiders, radio_variation, synthetic, virtual
from .channel_order import as_iq
from .metrics import unit, threshold
from .new_population import load_tail, output
from .reinforce import native_features
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .worker import SCENES, array

ROWS = ['source_open_s2026092701']
PARENTS = {
    "brepel": "20261229-phase1-pamf-e75-long-open-wisig-m8-r44/brepel_e75",
    "pOwn54": "20261231-phase1-pamf-same-scene-guard-wisig-m8-r61/pOwn54_e75",
    "toneFlip16": "20270102-phase1-pamf-joint-screen-wisig-m8-r152/toneFlip16_e75",
    "fieldFlip16": "20270102-phase1-pamf-joint-screen-wisig-m8-r152/fieldFlip16_e75",
    "toneColPair": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/toneColPair_e75",
    "toneColTail": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/toneColTail_e75",
    "fieldColPair": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/fieldColPair_e75",
    "fieldColTail": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/fieldColTail_e75",
    "toneColPairGuard": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/toneColPairGuard_e75",
    "toneColTailGuard": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/toneColTailGuard_e75",
    "fieldColPairGuard": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/fieldColPairGuard_e75",
    "fieldColTailGuard": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/fieldColTailGuard_e75",
    "tonePoolRank": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/tonePoolRank_e75",
    "tonePoolBoth": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/tonePoolBoth_e75",
    "fieldPoolRank": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/fieldPoolRank_e75",
    "fieldPoolBoth": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/fieldPoolBoth_e75",
    "toneSceneRank": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/toneSceneRank_e75",
    "toneSceneBoth": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/toneSceneBoth_e75",
    "fieldSceneRank": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/fieldSceneRank_e75",
    "fieldSceneBoth": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/fieldSceneBoth_e75"
}
PANELS = ['tone', 'memory', 'rotated']
DRAW = 2027010282
POPS = list(range(2027010300,2027010312))


def validate(c, parents=None):
    parents = PARENTS if parents is None else parents
    require(c['role']=='V' and c['model_seed']==SEED and c['source_run']==SOURCE_RUN
            and c['rows']==ROWS and c['models']==['E50',*parents] and c['parents']==parents
            and c['positions']==[110,180,200,290] and c['panels']==PANELS and c['draw']==DRAW
            and c['populations']==POPS and c['readout']=='native' and c['steps']==c['epochs']==0,
            'Expected the V-only native enrollment challenge')


def memory():
    """Different delay taps, high-order basis and hardware draw from the L training profiles."""
    k, keep, short, long = virtual.reference()
    def pa(n):
        return (virtual.nonlinear(short,n)[keep]/short[keep] -
                virtual.nonlinear(long,n)[keep]/long[keep])
    lag = np.exp(-2j*np.pi*k[keep]/80)
    axes = np.stack((pa(5)*lag, pa(3)*lag**3, pa(5)*lag**4))
    axes -= axes.mean(1,keepdims=True)
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    w = np.random.default_rng(DRAW+2).standard_normal((90,3,2))
    d = (w[:,:,0]+1j*w[:,:,1]) @ axes
    return k[keep], d/np.linalg.norm(d,axis=1,keepdims=True)


def positions(order):
    require(order.shape==(15,6,300) and np.unique(order).size==27000, 'Single source V required')
    rng = np.random.default_rng(DRAW)
    permutation = np.stack([rng.permutation(540) for _ in range(15)])
    means = order[:,:,110:180]
    measured = order[:,:,180:200]
    noise = np.take_along_axis(order[:,:,200:290].reshape(15,540),permutation,axis=1)
    return means, measured, noise, permutation


def views(clean, indices, rx, day, ids):
    indices = indices.ravel()
    keys = [ids[i] for i in indices]
    require(len(clean)==len(indices)==len(set(keys)), 'Reuse of a physical donor within one condition')
    result = [clean]
    for scene in SCENES[1:]:
        iq = simulate(clean, range(len(keys)), rx[indices], day[indices], keys, scene)
        t = torch.utils.dlpack.from_dlpack(iq).cuda()
        result.append(as_iq(virtual.normalize(torch.complex(t[:,0], t[:,1]))))
    return np.concatenate(result)


def source_panels(data, ids):
    x,order,rx,day = data
    require(len(ids)==len(x)==27000, 'Source validation only')
    mid,rid,nid,shuffle = positions(order)
    yield 'measured', views(np.ascontiguousarray(x[rid.ravel()]),rid,rx,day,ids)
    def packet(indices):
        t=torch.utils.dlpack.from_dlpack(np.ascontiguousarray(x[indices])).cuda()
        return t, virtual.normalize(torch.complex(t[...,0,:],t[...,1,:]))
    bank, ref = packet(mid)
    _, donor = packet(order[:,:,200:290])
    cell = ref.mean(2)
    center = cell.mean(1,keepdim=True)
    # Component centroids and residuals use different records. The residual permutation
    # is common to all families. Positions 0:5 enroll and position 5 queries.
    noise = (donor-cell[:,:,None]).flatten(1,2)
    noise = noise[torch.arange(15,device=cell.device)[:,None],
                  torch.tensor(shuffle.tolist(),device=cell.device)].reshape(15,90,6,256)
    family = torch.arange(90,device=cell.device)%6
    for style in PANELS:
        if style=='rotated':
            v=radio_variation.direction(array(cell).astype(np.complex128),DRAW+3,90,'phaseSpread')
            mean=center+torch.utils.dlpack.from_dlpack(np.ascontiguousarray(v,dtype=np.complex64)).cuda()
        else:
            hardware=outsiders.profiles(90,DRAW+1) if style=='tone' else memory()
            mean=center+.75*(cell[:,family]-center)+gallery_audit.displacement(bank,response=hardware)
        clean=as_iq(virtual.normalize(mean[:,:,None]+noise))
        yield style, views(clean,nid,rx,day,ids)


@torch.no_grad()
def predict(row, parents=None):
    parents = PARENTS if parents is None else parents
    started=perf_counter()
    out=output(row)
    out.mkdir()
    root=Path.cwd().parents[1]
    rt,c,files=ground_context(root)
    source=root/'runs'/SOURCE_RUN/'F'/f'main_split-repl-shuffled_time-3view-s{SEED}'/'source'
    rt['PAMF_sources']={str(SEED):str(source)}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    reader=frozen(rt,c,'cuda:0',SEED,training_runtime=True)
    x,order,_,_=source_rows(files,c,'L_s')
    raw,_=native_features(reader,x[order.ravel()])
    tau=threshold(array(raw).reshape(15,6,70,160))
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),tau,flush=True)
    paths=changing_roster.source_loader(root,source,c,tau,parents,True)
    write(out/'freeze.json',dict(row=row,seed=SEED,models=paths,panels=PANELS,draw=DRAW,
          populations=POPS,updates=0,V_updates=0,U_reads=0,target_reads=0))
    signals={}
    for style,iq in source_panels(source_rows(files,c,'V'),c['role_ids']['V']):
        signals[style]=iq
        print('V_PANEL',style,len(iq),flush=True)
    air=[]
    for seed in POPS:
        air.append(synthetic.synthesize(seed,'blend',True).reshape(-1,2,256))
    signals['analytic']=np.concatenate(air)
    for m,info in paths.items():
        if m!='E50':
            load_tail(reader,Path(info['source']),source)
        for style,iq in signals.items():
            raw,_=native_features(reader,iq)
            with (out/f'{m}_{style}.npy').open('xb') as stream:
                np.save(stream,array(raw),allow_pickle=False)
        print('FROZEN_PREDICTION',m,len(signals),round(perf_counter()-started,1),flush=True)
    write(out/'predicted.json',dict(row=row,models=list(paths),panels=PANELS,draw=DRAW,
          populations=POPS,seconds=perf_counter()-started,peak_mib=torch.cuda.max_memory_reserved()/2**20))


def score(row, parents=None):
    parents = PARENTS if parents is None else parents
    from tools.pamf_registration_toggle import panel
    from tools.pamf_family_toggle import measure
    out=output(row)
    f,p=[read(out/name) for name in ('freeze.json','predicted.json')]
    require(f['row']==p['row']==row and list(f['models'])==p['models']==['E50',*parents]
            and f['panels']==p['panels']==PANELS and f['populations']==p['populations']==POPS
            and f['draw']==p['draw']==DRAW and f['target_reads']==f['V_updates']==f['U_reads']==f['updates']==0,
            'Incomplete source predictions')
    rows,signals=[],[]
    for m,info in f['models'].items():
        tau=info['thresholds']['native']
        def data(style,shape):
            z=np.load(out/f'{m}_{style}.npy',allow_pickle=False)
            require(z.shape==(int(np.prod(shape)),160) and np.isfinite(z).all(),'Incomplete feature output')
            return z.reshape(*shape,160)
        real=data('measured',(7,15,6,20))
        for style in PANELS:
            radios=data(style,(7,15,15,6,6))
            for i,scene in enumerate(SCENES):
                for ref in ([0,i] if i else [0]):
                    x=real[i].copy()
                    y=radios[i].copy()
                    x[:,:,:5]=real[ref,:,:,:5]
                    y[:,:,:,:5]=radios[ref,:,:,:,:5]
                    met=gallery_audit.gallery(x,y,tau)['mixed']
                    u,v=unit(x.astype(float)),unit(y.astype(float))
                    switches={role:stats for role,kind,stats in panel(u,v,u,v,tau)
                              if kind=='mixed' and role in ('real','proxy')}
                    rows.append(dict(model=m,style=style,scene=scene,reference='clean' if ref!=i else 'same',
                                mixed=met,**switches))
        for seed,z in zip(POPS,data('analytic',(len(POPS),6,36,11)),strict=True):
            signals.append(dict(model=m,population=seed,**measure(z,seed,tau)))
        print('AUDITED',m,flush=True)
    write(out/'complete.json',dict(row=row,results=rows,simulation=signals))
    print('SCORED',row,len(rows),len(signals),flush=True)


if __name__=='__main__':
    require(sys.argv[1] in ROWS,'Unregistered source challenge')
    (score if sys.argv[2:]==['score'] else predict)(sys.argv[1])
