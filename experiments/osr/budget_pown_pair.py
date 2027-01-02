"""One frozen ground recognizer per row. Rebuild R148/R120 and R287 from approvals only."""
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_phase2_practical.io import read, require, write
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from . import budget_onboard as onboard, budget_service as service, budget_differential as diff
from .budget_interface import FIRST, POSITION, check, panel, support

SOURCE = '20261027-phase1-pamf-repl-shuffled-views-m16-r02'
TAIL = '20261231-phase1-pamf-same-scene-guard-wisig-m8-r61/pOwn54_e75'
EXPORT = '20261231-phase1-pamf-frozen-batches-wisig-m3-r69'
PREFIX = '20261231-phase2-osr-pown54-wisig-s2026092701-r'
ROWS = {305: ('E50', None, 0), 306: ('pOwn54', TAIL, 0), 307: ('pOwn54', TAIL, .01)}
PRIMARY = 'held_utility'
ARMS = (PRIMARY, 'direct_hit', 'signature', 'field', 'anchor_lr')


NEW_EXPORT = '20270101-phase1-pamf-paired-export-wisig-s2026092701-r78'
NEW_PREFIX = '20270101-phase2-pamf-radio-open-wisig-s2026092701-r'
CURRENT = {"tonePair":"20261231-phase1-pamf-empirical-identity-wisig-m8-r71/tonePair_e75","halfRandG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/halfRandG_e75"}
NEW_ROWS = {
    NEW_PREFIX+'81': ('tonePair', CURRENT['tonePair'], 0),
    NEW_PREFIX+'82': ('tonePair', CURRENT['tonePair'], .01),
    NEW_PREFIX+'83': ('halfRandG', CURRENT['halfRandG'], 0),
    NEW_PREFIX+'84': ('halfRandG', CURRENT['halfRandG'], .01),
}


SECOND_EXPORT = '20270101-phase1-pamf-native-export-wisig-s2026092701-r80'
SECOND = {"fullRandG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/fullRandG_e75","joint54":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/joint54_e75"}
SECOND_ROWS = {
    NEW_PREFIX+'85': ('fullRandG', SECOND['fullRandG'], 0),
    NEW_PREFIX+'86': ('fullRandG', SECOND['fullRandG'], .01),
    NEW_PREFIX+'87': ('joint54', SECOND['joint54'], 0),
    NEW_PREFIX+'88': ('joint54', SECOND['joint54'], .01),
}


CHANNEL_EXPORT = '20270101-phase1-pamf-channel-export-wisig-s2026092701-r92'
CHANNEL_ROWS = {
    NEW_PREFIX+'93': ('sOnly', '20270101-phase1-pamf-registered-channels-wisig-m8-r90/sOnly_e75', 0),
    NEW_PREFIX+'94': ('sOnly', '20270101-phase1-pamf-registered-channels-wisig-m8-r90/sOnly_e75', .01),
}


GEOMETRY_EXPORT = '20270101-phase1-pamf-geometry-export-wisig-s2026092701-r97'
GEOMETRY_ROWS = {
    NEW_PREFIX+'98': ('axis162', '20270101-phase1-pamf-parent-geometry-wisig-m8-r95/axis162_e75', 0),
    NEW_PREFIX+'99': ('axis162', '20270101-phase1-pamf-parent-geometry-wisig-m8-r95/axis162_e75', .01),
}


CONTROL_EXPORT = '20270101-phase1-pamf-control-readers-wisig-m2-r100'
CONTROL_ROWS = {
    NEW_PREFIX+'101': ('repl', '20261229-phase1-pamf-e75-long-open-wisig-m8-r44/repl_e75', 0),
    NEW_PREFIX+'102': ('brepel', '20261229-phase1-pamf-e75-long-open-wisig-m8-r44/brepel_e75', 0),
    NEW_PREFIX+'103': ('mix0', '20261230-phase1-pamf-wisig-negative-volume-m8-r50/mix0_e75', 0),
    NEW_PREFIX+'104': ('ex432', '20261230-phase1-pamf-wisig-negative-volume-m8-r50/ex432_e75', 0),
}



COMBINED_EXPORT = '20270101-phase1-pamf-brepel-pown-export-wisig-s2026092701-r109'
COMBINED_SOURCE = '20270101-phase1-pamf-brepel-pown-wisig-m8-r108'
COMBINED_NAMES = ('toneB100', 'stableB100', 'blendB100', 'toneB50',
                  'stableB50', 'blendB50', 'stableB0', 'blendB0')
COMBINED_ROWS = {
    NEW_PREFIX+str(110+2*j+k): (m, f'{COMBINED_SOURCE}/{m}_e75', fraction)
    for j, m in enumerate(COMBINED_NAMES) for k, fraction in enumerate((0, .01))
}


JAN2_PREFIX = '20270102-phase2-pamf-radio-open-wisig-s2026092701-r'
ROLE_EXPORT = '20270102-phase1-pamf-balanced-export-wisig-s2026092701-r129'
ROLE_SOURCE = '20270102-phase1-pamf-balanced-roster-wisig-m8-r128'
ROLE_NAMES = ('spreadBase','spreadSwap','spreadKeep','spreadBoth',
              'fieldBase','fieldSwap','fieldKeep','fieldBoth')
ROLE_ROWS = {JAN2_PREFIX+str(130+i):(name, f'{ROLE_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(ROLE_NAMES)}
BREPEL = CONTROL_ROWS[NEW_PREFIX+'102'][1]
CROSS = {
    JAN2_PREFIX+'138': ('pOwn54', TAIL, EXPORT, 'brepel', BREPEL, CONTROL_EXPORT),
    JAN2_PREFIX+'139': ('brepel', BREPEL, CONTROL_EXPORT, 'pOwn54', TAIL, EXPORT),
}
CROSS_ROWS = {r:(f'{v[0]}_then_{v[3]}',v[1],0) for r,v in CROSS.items()}


PROFILE_EXPORT = '20270102-phase1-pamf-profile-export-wisig-s2026092701-r143'
PROFILE_SOURCE = '20270102-phase1-pamf-boundary-profile-wisig-m8-r142'
PROFILE_NAMES = ('toneFirst16','toneMatch16','fieldFirst16','fieldMatch16',
                 'toneFirst4','toneMatch4','fieldFirst4','fieldMatch4')
PROFILE_ROWS = {JAN2_PREFIX+str(144+i):(name, f'{PROFILE_SOURCE}/{name}_e75', 0)
                for i,name in enumerate(PROFILE_NAMES)}


JOINT_EXPORT = '20270102-phase1-pamf-joint-export-wisig-s2026092701-r153'
JOINT_SOURCE = '20270102-phase1-pamf-joint-screen-wisig-m8-r152'
JOINT_NAMES = ('toneFlip4', 'toneBand4', 'fieldFlip4', 'fieldBand4', 'toneFlip16', 'toneBand16', 'fieldFlip16', 'fieldBand16')
JOINT_ROWS = {JAN2_PREFIX+str(154+i):(name, f'{JOINT_SOURCE}/{name}_e75', 0)
              for i,name in enumerate(JOINT_NAMES)}


RANK_EXPORT = '20270102-phase1-pamf-rank-export-wisig-s2026092701-r163'
RANK_SOURCE = '20270102-phase1-pamf-conditional-rank-wisig-m8-r162'
RANK_NAMES = ('toneColPair', 'toneColTail', 'fieldColPair', 'fieldColTail', 'toneColPairGuard', 'toneColTailGuard', 'fieldColPairGuard', 'fieldColTailGuard')
RANK_ROWS = {JAN2_PREFIX+str(164+i):(name, f'{RANK_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(RANK_NAMES)}


SWITCH_EXPORT = '20270102-phase1-pamf-switch-export-wisig-s2026092701-r173'
SWITCH_SOURCE = '20270102-phase1-pamf-matched-switch-wisig-m8-r172'
SWITCH_NAMES = ('tonePoolRank', 'tonePoolBoth', 'fieldPoolRank', 'fieldPoolBoth', 'toneSceneRank', 'toneSceneBoth', 'fieldSceneRank', 'fieldSceneBoth')
SWITCH_ROWS = {JAN2_PREFIX+str(174+i):(name, f'{SWITCH_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(SWITCH_NAMES)}


MANY_EXPORT = '20270102-phase1-pamf-many-export-wisig-s2026092701-r185'
MANY_SOURCE = '20270102-phase1-pamf-many-radio-wisig-m8-r184'
MANY_NAMES = ('toneManyRaw', 'toneManyDelta', 'fieldManyRaw', 'fieldManyDelta', 'toneMixManyRaw', 'toneMixManyDelta', 'fieldMixManyRaw', 'fieldMixManyDelta')
MANY_ROWS = {JAN2_PREFIX+str(186+i):(name, f'{MANY_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(MANY_NAMES)}


REPEAT_EXPORT = '20270102-phase1-pamf-repeat-export-wisig-s2026092701-r197'
REPEAT_SOURCE = '20270102-phase1-pamf-repeat-views-wisig-m8-r196'
REPEAT_NAMES = ('toneChanFixed', 'tonePackFixed', 'fieldChanFixed', 'fieldPackFixed', 'toneChanCycle', 'tonePackCycle', 'fieldChanCycle', 'fieldPackCycle')
REPEAT_ROWS = {JAN2_PREFIX+str(198+i):(name, f'{REPEAT_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(REPEAT_NAMES)}


HARMONIC_EXPORT = '20270102-phase1-pamf-harmonic-export-wisig-s2026092701-r209'
HARMONIC_SOURCE = '20270102-phase1-pamf-harmonic-wisig-m8-r208'
HARMONIC_NAMES = ('toneHPool', 'toneHRole', 'fieldHPool', 'fieldHRole', 'toneHViewPool', 'toneHViewRole', 'fieldHViewPool', 'fieldHViewRole')
HARMONIC_ROWS = {JAN2_PREFIX+str(210+i):(name, f'{HARMONIC_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(HARMONIC_NAMES)}


TWENTY_EXPORT = '20270102-phase1-pamf-twenty-export-wisig-s2026092701-r221'
TWENTY_SOURCE = '20270102-phase1-pamf-twenty-ground-wisig-m8-r220'
TWENTY_NAMES = ('toneCross20Lite', 'toneCross20Full', 'fieldCross20Lite', 'fieldCross20Full', 'toneDay20Lite', 'toneDay20Full', 'fieldDay20Lite', 'fieldDay20Full')
TWENTY_ROWS = {JAN2_PREFIX+str(222+i):(name, f'{TWENTY_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(TWENTY_NAMES)}


TRAJECTORY_EXPORT = '20270102-phase1-pamf-stage-export-wisig-s2026092701-r233'
TRAJECTORY_SOURCE = '20270102-phase1-pamf-stage-harmonic-wisig-m8-r232'
TRAJECTORY_NAMES = ('tonePath20Lite', 'tonePath20Full', 'fieldPath20Lite', 'fieldPath20Full', 'toneStay20Lite', 'toneStay20Full', 'fieldStay20Lite', 'fieldStay20Full')
TRAJECTORY_ROWS = {JAN2_PREFIX+str(234+i):(name, f'{TRAJECTORY_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(TRAJECTORY_NAMES)}


NOISE_EXPORT = '20270102-phase1-pamf-noise-export-wisig-s2026092701-r245'
NOISE_SOURCE = '20270102-phase1-pamf-virtual-noise-wisig-m8-r244'
NOISE_NAMES = ('toneUSingleLite', 'toneUSingleFull', 'fieldUSingleLite', 'fieldUSingleFull', 'toneUPairLite', 'toneUPairFull', 'fieldUPairLite', 'fieldUPairFull')
NOISE_ROWS = {JAN2_PREFIX+str(246+i):(name, f'{NOISE_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(NOISE_NAMES)}


FINE_EXPORT = '20270102-phase1-pamf-orthogonal-export-wisig-s2026092701-r257'
FINE_SOURCE = '20270102-phase1-pamf-orthogonal-wisig-m8-r256'
FINE_NAMES = ('toneCenter10', 'toneCenter40', 'fieldCenter10', 'fieldCenter40', 'toneOrtho10', 'toneOrtho40', 'fieldOrtho10', 'fieldOrtho40')
FINE_ROWS = {JAN2_PREFIX+str(258+i):(name, f'{FINE_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(FINE_NAMES)}


KEEP_EXPORT = '20270102-phase1-pamf-keep-export-wisig-s2026092701-r269'
KEEP_SOURCE = '20270102-phase1-pamf-keep-correct-wisig-m8-r268'
KEEP_NAMES = ('toneZeroKeep', 'toneZeroSwap', 'fieldZeroKeep', 'fieldZeroSwap', 'toneOrbitKeep', 'toneOrbitSwap', 'fieldOrbitKeep', 'fieldOrbitSwap')
KEEP_ROWS = {JAN2_PREFIX+str(270+i):(name, f'{KEEP_SOURCE}/{name}_e75', 0)
             for i,name in enumerate(KEEP_NAMES)}


def expected_export(c):
    if c['run_id'] in KEEP_ROWS:
        return KEEP_EXPORT
    if c['run_id'] in FINE_ROWS:
        return FINE_EXPORT
    if c['run_id'] in NOISE_ROWS:
        return NOISE_EXPORT
    if c['run_id'] in TRAJECTORY_ROWS:
        return TRAJECTORY_EXPORT
    if c['run_id'] in TWENTY_ROWS:
        return TWENTY_EXPORT
    if c['run_id'] in HARMONIC_ROWS:
        return HARMONIC_EXPORT
    if c['run_id'] in REPEAT_ROWS:
        return REPEAT_EXPORT
    if c['run_id'] in MANY_ROWS:
        return MANY_EXPORT
    if c['run_id'] in SWITCH_ROWS:
        return SWITCH_EXPORT
    if c['run_id'] in RANK_ROWS:
        return RANK_EXPORT
    if c['run_id'] in JOINT_ROWS:
        return JOINT_EXPORT
    if c['run_id'] in PROFILE_ROWS:
        return PROFILE_EXPORT
    if c['run_id'] in CROSS:
        return CROSS[c['run_id']][2]
    if c['run_id'] in ROLE_ROWS:
        return ROLE_EXPORT
    if c['run_id'] in COMBINED_ROWS:
        return COMBINED_EXPORT
    if c['run_id'] in CONTROL_ROWS:
        return CONTROL_EXPORT
    if c['run_id'] in GEOMETRY_ROWS:
        return GEOMETRY_EXPORT
    if c['run_id'] in CHANNEL_ROWS:
        return CHANNEL_EXPORT
    if c['run_id'] in SECOND_ROWS:
        return SECOND_EXPORT
    return NEW_EXPORT if c['run_id'] in NEW_ROWS else EXPORT


def validate(c):
    check(c)
    extra=CROSS.get(c['run_id'])
    require(c.get('second_reader')==(list(extra[3:]) if extra else None),
            'Wrong independent verification reader')
    require(c['verifier']=='budget_pown_pair' and panel(c)==c['replay']==FIRST
            and c['policy']=='R287' and c['source_run']==SOURCE and c['export_run']==expected_export(c)
            and c['batch']==64 and c['directions']==16 and c['microbatch']==4
            and c['sensitivity_seed']==2026123019
            and (c['ground'],c['ground_row'],c['open_fraction'])==
            ({PREFIX+str(k):v for k,v in ROWS.items()} | NEW_ROWS | SECOND_ROWS | CHANNEL_ROWS | GEOMETRY_ROWS | CONTROL_ROWS | COMBINED_ROWS | ROLE_ROWS | CROSS_ROWS | PROFILE_ROWS | JOINT_ROWS | RANK_ROWS | SWITCH_ROWS | MANY_ROWS | REPEAT_ROWS | HARMONIC_ROWS | TWENTY_ROWS | TRAJECTORY_ROWS | NOISE_ROWS | FINE_ROWS | KEEP_ROWS).get(c['run_id'])
            and not {'detector_run','policy_run','held_run','signature_run','osr_shots'}.intersection(c),
            'Wrong paired source, readout, registration or prior detector')


def lineage(z, done, source, contract, seed, expected='pOwn54_e75'):
    cfg=done['config']
    require(z['row']==cfg['open_extension']==expected and z['seed']==cfg['model_seed']==seed
            and z['base']==SOURCE and z['epoch']==75 and z['updates']==16650
            and z['parent_source']==str(source) and z['target_reads']==0 and not z['U_truth_read']
            and done['ancestors']==[str(source)] and done['status']=='SOURCE_FROZEN'
            and done['updates']==5550 and not done['target_access'] and not done['U_truth_read']
            and done['head_fit_updates']==0 and read(done['source_contract'])==contract,
            'E75 ancestry, roles or supervision mismatch')


def load_extension(reader, folder, source, contract, seed):
    lineage(read(folder/'freeze.json'),read(folder/'source/complete.json'),source,contract,seed,folder.name)
    # Same strict reader extraction as the R69 export, including the original trained head.
    ckpt=torch.load(folder/'source/final_ssdg.pth',map_location='cpu',weights_only=False)
    require(ckpt['run_id']==folder.parent.name and ckpt['candidate_id']==folder.name
            and ckpt['epoch']==25 and ckpt['args']['baseline_ckpt']==str(source/'final_ssdg.pth'),
            'Wrong continuation checkpoint')
    prefix='id_backbone.encoder.'
    reader.load_state_dict({k[len(prefix):]:v for k,v in ckpt['model'].items()
                            if k.startswith(prefix)},strict=True)
    reader.eval().requires_grad_(False)


def opened(z,r,q):
    """R69's orthogonal 1% response component. Native classification remains separate."""
    x=F.normalize(z.float(),dim=1)
    t=F.normalize(x-(x@q)@q.T,dim=1,eps=1.e-7)
    v=r.float()-(r.float()@q)@q.T
    v=F.normalize(v-(v*t).sum(1,keepdim=True)*t,dim=1,eps=1.e-7)
    return math.sqrt(.99)*x+math.sqrt(.01)*v


class OpenReader(torch.nn.Module):
    """Expose the same branch hooks and input derivatives as the native encoder."""
    def __init__(self,reader):
        super().__init__()
        self.model=reader
        w=reader.core.id_backbone.cls_head.weight.detach().float()
        require(w.shape==(6,160),'Expected the original six-class head')
        self.register_buffer('q',torch.linalg.qr(w.T,mode='reduced').Q)
        self.eval().requires_grad_(False)

    @property
    def core(self):
        return self.model.core

    @property
    def sequence_pool(self):
        return self.model.sequence_pool

    def features(self,x):
        response=[]
        with self.model.response_projection.register_forward_hook(lambda m,i,o:response.append(o)):
            z=self.model.features(x)
        require(len(response)==1 and z.shape==response[0].shape==(len(x),160),'Missing reference output')
        out=opened(z,response[0],self.q)
        # The native tensor is attached to this call's result only, never to reader state.
        out.native_id=z
        return out

    def classify_features(self,value):
        return self.model.classify_features(value.native_id)


def check_export(reader, osr, folder, label, parent, seed, classes):
    """Test the real network on synthetic input before opening any support or query."""
    manifest=read(folder/'freeze.json')
    require(manifest['seed']==seed and manifest['updates']==manifest['target_reads']==0
            and manifest['models'][label]['source']==str(parent) and manifest['classes']==list(classes),
            'Unmatched frozen export')
    bundle=torch.jit.load(str(folder/(label+'.cuda.pt')),map_location='cuda:0').eval()
    x=torch.linspace(-1.,1.,2*2*256,device='cuda:0').reshape(2,2,256)
    x=torch.sin(x**2*97)+torch.cos(x*163)
    x.requires_grad_(True)
    with torch.jit.optimized_execution(False):
        native,reference,logits=bundle(x)
        z=reader.features(x)
        actual=osr.features(x)
        expected=reference if osr is not reader else native
        scores=osr.classify_features(actual)
        errors=[float((a.detach()-b.detach()).abs().max()) for a,b in
                ((z,native),(actual,expected),(scores,logits))]
        proj=torch.linspace(-1.,1.,160,device=x.device)
        ga,gb=[torch.autograd.grad((F.normalize(a,dim=1)*proj).sum(),x)[0]
               for a in (actual,expected)]
        ratio=float((ga-gb).norm()/gb.norm().clamp_min(1.e-12))
    require(np.isfinite(errors+[ratio]).all() and max(errors)<=2.e-4 and ratio<=.001
            and bool(gb.norm()>0) and torch.equal(scores.argmax(1),logits.argmax(1)),
            f'Model output or derivative differs from independent frozen export: {errors}, {ratio}')
    print('FROZEN_READER_VERIFIED',label,errors,ratio,flush=True)
    return dict(output_errors=errors,input_gradient_relative_error=ratio)


class Trial(onboard.Onboard):
    def __init__(self,config):
        c,_,root=runtime(config)
        validate(c)
        super().__init__(config,root/'registry')
        self.approvals=support(root.parent,c)

    def configure(self,c,rt):
        # _freeze checks E50 and the frozen R42 transformation, without reading ground packets.
        self.dev,self.rule=onboard.replay.device(c,rt,self.api)
        reader=self.dev[0]
        seed=c['seed']
        source=Path(rt['PAMF_sources'][str(seed)])
        runs=self.root.parent
        require(source==runs/SOURCE/'F'/f'main_split-repl-shuffled_time-3view-s{seed}'/'source',
                'Incorrect E50 parent')
        model=source
        if c['ground_row']:
            model=runs/c['ground_row']
            load_extension(reader,model,source,read(rt['source_contract']),seed)
        cross=CROSS.get(c['run_id'])
        split=bool(c['open_fraction']) or cross is not None
        osr=OpenReader(reader) if c['open_fraction'] else reader
        label=cross[0] if cross else c['ground']
        self.smoke=check_export(reader,osr,runs/expected_export(c)/f'reader_s{seed}',label,model,seed,self.initial)
        if cross:
            # Keep the native SCALR recognizer, PAGR and immutable mapping. Only verification changes.
            tag,tail,export=cross[3:]
            osr,_,_=self.api.dual._freeze(c,rt)
            require(osr is not reader, 'Reused nomination reader for an independent verifier')
            load_extension(osr,runs/tail,source,read(rt['source_contract']),seed)
            self.smoke['second']=check_export(osr,osr,runs/export/f'reader_s{seed}',tag,runs/tail,seed,self.initial)
            self.smoke['verification_reader']=[tag,tail,export]
        self.readout=onboard.native.Readout(self.api,(osr,*self.dev[1:]),c['batch'],
                                            nomination_reader=reader if split else None)
        self.response=diff.Reader(osr,c)
        self.extra=[]

    def verification_views(self,active,received):
        if not self.config['open_fraction'] and self.config['run_id'] not in CROSS:
            return active.combined.support
        pair=self.api.dual.mapped(*self.readout.dev,received,5)
        self.extra.append(self.api.protected.views(*pair))
        views=onboard.stack(self.extra)
        require(np.array_equal(views[0],active.combined.support[0])
                and all(len(v)==len(active.ids) for v in views),'OSR supports shifted relative to SCALR')
        return views

    def register_next(self):
        n,sid,names,ids,y,x=next(self.approvals)
        require(sid==self.config['splits'][len(self.stats)] and
                np.array_equal(y,np.repeat(np.arange(len(self.snapshot.names),n),20)),
                'Unexpected enrollment order')
        return self.register(names,ids,x)


def predict(config):
    trial=Trial(config)
    c=trial.config
    out,systems,keys,predictions,frontend,signature,elapsed=service.predict_frozen(trial)
    for system,row,(p,a,scores) in zip(systems,trial.stats,predictions,strict=True):
        n=row['n']
        state=system.gate.packed
        require(scores.shape==(len(keys),len(ARMS)) and np.isfinite(scores).all(),
                'Missing or nonfinite R287 output')
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,ids=keys,arms=ARMS,names=state.names,sid=row['sid'],pred=p,anchor=a,
                     support_ids=state.ids,scores=scores)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,
          ground=c['ground'],ground_row=c['ground_row'],open_fraction=c['open_fraction'],
          source_run=SOURCE,export_run=expected_export(c),smoke=trial.smoke,policy=c['policy'],
          packets=len(keys),stages=trial.stats,upstream=FIRST,frontend_s=frontend,
          signature_s=signature,full_s=elapsed,peak_mib=torch.cuda.max_memory_reserved()/2**20,
          ms_order=['dual_frontend','R148','input_response','verification','all_osr','end_to_end']))
    print('ALL_PREDICTIONS_FROZEN',c['ground'],c['open_fraction'],flush=True)


def run(path,config):
    c,_,root=runtime(config)
    validate(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr','Unexpected prediction task')
    predict(config)


if __name__=='__main__':
    run(*sys.argv[1:])
