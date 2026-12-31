"""N607: one OSR owner. OSR reservations are shared with SCALR and REC."""
import fcntl
import threading
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.pamf_phase2_practical.io import read, write, atomic, require
from .capacity import outstanding

PROJECT = Path.cwd().parents[1]
SHARED = PROJECT/'runtime/phase2_gpu'
QUEUE = SHARED/'OSR.json'
CONFIG = sys.argv[1] if len(sys.argv)>1 else 'configs/osr_r01.json'
CFG = read(CONFIG)
RUN = CFG['run_id']
ROOT = PROJECT/'runs'/RUN
GROUND_TASKS = {'named_ground':('pamf_metric','pamf_open'),
                'named_spread':('pamf_spread','pamf_paired')}.get(CFG.get('predictive_model'),())
ALIGNED = CFG.get('verifier')=='aligned_fields'
TRANSFER = CFG.get('verifier') in ('aligned_transfer','aligned_sequence','aligned_uncertainty','aligned_attraction','aligned_projective','aligned_bands','aligned_conditional','aligned_envelope','aligned_directional','aligned_cohort','aligned_bivariate','aligned_selection','aligned_readout','aligned_alternate','aligned_aggregate','aligned_difficulty','aligned_reliability','aligned_precision','aligned_tangent','aligned_axis_update','aligned_components','aligned_random_effects','aligned_angular','aligned_offsets','aligned_rank','aligned_membership','aligned_hard_pairs','aligned_monotone','aligned_influence','aligned_ramp','aligned_forward','aligned_factorized','aligned_pagr','aligned_anchors','aligned_assignment','aligned_nomination','aligned_alternative','aligned_complement','aligned_three_state','aligned_predictive_tail','aligned_renewal','aligned_coupled','aligned_projected','aligned_scale_prior','aligned_view_conditional','aligned_shot_spread','aligned_enrollment_selection','aligned_choice','aligned_excluded','aligned_disjoint','aligned_scatter','aligned_repeatability','aligned_error_selection','aligned_transient','aligned_prepared','aligned_oscillator','aligned_carrier','aligned_tilt','aligned_coherence','aligned_envelope_memory','aligned_integral','aligned_conditional_pool','aligned_bispectrum','aligned_phase_integral','aligned_orbit_covariance','aligned_matched_trials','aligned_temporal_spd','aligned_pilot_ratio','aligned_finite_field','aligned_field_gp','aligned_matrix_gp','aligned_innovation','aligned_relation','aligned_prequential','aligned_association','aligned_within_clock','aligned_protected_cohort','aligned_birth_witness','aligned_conditional_birth','aligned_rank_gate','aligned_initial_head','aligned_old_space','aligned_support_span','aligned_cross_view','aligned_deletion_likelihood','aligned_arrival_errors','aligned_matched_selection','aligned_joint_history','aligned_entry_cohort','aligned_paired_revision','aligned_spherical_identity','aligned_tangent_identity','aligned_shared_readout','aligned_conditional_alignment','aligned_orbit_radius','aligned_set_logistic','aligned_projected_roster','aligned_impostor_precision','aligned_roster_signature','aligned_edge_coupling','aligned_nested_tilt','aligned_joint_endpoint','aligned_angular_member','aligned_prequential_mix','aligned_two_scatter','aligned_packet_precision','aligned_prior_arrival','aligned_balanced_gallery','aligned_component_agreement','aligned_component_tail','aligned_component_peak','aligned_group_risk','aligned_group_transport','aligned_delayed_group')
COMPENSATED = 'aligned_run' in CFG
REGISTERED_EVALUATIONS={'budget_blocks','budget_robust','budget_oob','budget_temporal','budget_stability',
                        'budget_stratified','budget_replicates','budget_supplement','budget_propensity',
                        'budget_quotient','budget_endpoint','budget_information','budget_set_model','budget_fast',
                        'budget_differential','budget_service','budget_committee','budget_metric','budget_onboard',
                        'budget_transfer_set','budget_influence_set','budget_quality_pairs','budget_pown_pair'}
if GROUND_TASKS or COMPENSATED:
    QUEUE = SHARED/f'OSR-{RUN}.json'
PEAK = CFG.get('peak_mib',dict(raw=6144,dura=6144))
JOBS = {}
MUTEX = threading.Lock()
MARGIN = 3072


def devices():
    def smi(query):
        result = subprocess.check_output(['nvidia-smi','--query-'+query,'--format=csv,noheader,nounits'],text=True)
        return [line.split(', ') for line in result.splitlines()]
    cards = {int(i):(uid,int(free)) for i,uid,free in smi('gpu=index,uuid,memory.free')}
    apps = {(uid,int(pid)):int(mem) for uid,pid,mem in smi('compute-apps=gpu_uuid,pid,used_memory')}
    return cards,apps


def status(path,phase,**fields):
    with MUTEX:
        if phase=='IDLE':
            JOBS.pop(path,None)
        else:
            JOBS[path]=dict(task=path,status=phase,peak_mib=PEAK[path],**fields)
        atomic(QUEUE,dict(owner='OSR',run_id=RUN,updated=time.time(),pid=os.getpid(),
            ready=[r for r in JOBS.values() if r['status']=='READY'],
            reservations=[r for r in JOBS.values() if r['status']!='READY'],
            status='ACTIVE' if JOBS else 'IDLE'))


def claim(path,preferred):
    status(path,'READY')
    while True:
        cards,_ = devices()
        order = [preferred,1-preferred]
        if CFG.get('verifier')=='budget_pown_pair':
            order = [CFG['preferred_gpu'],0,1]
        if not COMPENSATED or CFG.get('elastic_gpu'):
            order += sorted(range(2,8),key=lambda i:-cards[i][1])
        if CFG.get('verifier')=='budget_pown_pair':
            order = list(dict.fromkeys(order))
        for gpu in order:
            if cards[gpu][1] < PEAK[path]+MARGIN:
                continue
            with (SHARED/f'gpu-{gpu}.lock').open('a') as guard:
                fcntl.flock(guard,fcntl.LOCK_EX)
                cards,apps = devices()
                uid,free = cards[gpu]
                if (GROUND_TASKS or COMPENSATED) and any(j.get('gpu')==gpu for j in list(JOBS.values())):
                    continue
                pending = 0
                for f in SHARED.glob('*.json'):
                    record = read(f)
                    for job in record.get('jobs',record.get('reservations',[])):
                        if job.get('gpu')==gpu and job.get('status','RUNNING') in ('STARTING','RESERVED','RUNNING'):
                            pending += outstanding(job,uid,apps)
                if free-pending >= PEAK[path]+MARGIN:
                    status(path,'RESERVED',gpu=gpu,free_mib=free,pending_mib=pending,uuid=uid)
                    print('RESERVED',path,gpu,free,pending,flush=True)
                    return gpu,uid
        time.sleep(15)


def worker(path,preferred):
    gpu,uid = claim(path,preferred)
    p = None
    try:
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=uid,CUDA_DEVICE_ORDER='PCI_BUS_ID')
        module = 'gallery_predict' if 'reference_run' in CFG else 'predict'
        if CFG.get('verifier') in ('contrast','preamble','drift','response','rival'):
            module = 'train_contrast'
        if CFG.get('verifier') in ('fusion','quality','shared_negative','spectral','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','precision','twins','calendar'):
            module = 'train_fusion'
        if CFG.get('verifier')=='exposure':
            module = 'train_exposure'
        if CFG.get('verifier') in ('standalone','admission','order','removal','endpoint','revocation','handover','calibration','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive'):
            module = 'separate_predict'
        if CFG.get('verifier')=='compact_bank':
            module = 'compact_predict'
        if CFG.get('verifier')=='r20':
            module = 'joint_predict'
        if CFG.get('verifier') in ('transfer','representation'):
            module = 'source_pairs'
        if CFG.get('paired_clean'):
            module = 'separate_predict' if path=='osr' else 'clean_r88'
        if ALIGNED:
            module = 'aligned_predict' if path=='osr' else 'clean_r88'
        if TRANSFER:
            module = CFG['verifier']
        if CFG.get('verifier')=='budget_membership':
            module = 'budget_membership'
        if CFG.get('replay'):
            module = 'budget_replay'
        if CFG.get('verifier') in REGISTERED_EVALUATIONS:
            module = CFG['verifier']
        cmd=[sys.executable,'-u','-m','experiments.osr.'+module,path,CONFIG]
        if path in GROUND_TASKS:
            cmd=[sys.executable,'-u','-m','experiments.pamf_ground.train',path]
        p = subprocess.Popen(cmd,env=env)
        status(path,'RUNNING',gpu=gpu,pid=p.pid,uuid=uid)
        print('START',p.pid,path,gpu,flush=True)
        seen = False
        while p.poll() is None:
            if not seen:
                cards,apps = devices()
                if (uid,p.pid) in apps:
                    proc = Path('/proc')/str(p.pid)
                    print('LIVE',json.dumps(dict(pid=p.pid,ppid=os.getpid(),cwd=str((proc/'cwd').resolve()),
                        args=(proc/'cmdline').read_bytes().decode().split(chr(0)),gpu=gpu,uuid=uid,
                        mib=apps[uid,p.pid],log_bytes=(ROOT/'run.log').stat().st_size)),flush=True)
                    seen = True
            time.sleep(1)
        require(p.returncode==0 and (ROOT/path/'complete.json').exists(),'Prediction failed '+path)
    finally:
        if p is not None and p.poll() is None:
            p.wait()
        status(path,'IDLE')


def main():
    require(Path.cwd().name==RUN+'-release' and ROOT.is_dir(),'Wrong release or run root')
    SHARED.mkdir(parents=True,exist_ok=True)
    if QUEUE.exists():
        require(read(QUEUE)['status']=='IDLE','Reconcile existing OSR queue first')
    write(ROOT/'started.json',dict(pid=os.getpid(),cwd=str(Path.cwd()),run_id=RUN))
    print('BEGIN',RUN,os.getpid(),flush=True)
    if CFG.get('verifier') in ('budget_risk','budget_simplex','budget_innovation','budget_nomination',
                                'budget_hit','budget_shrink','budget_retention','budget_precision') and CFG.get('cpu_only'):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
        cmd=[sys.executable,'-u','-m','experiments.osr.'+CFG['verifier']]
        p=subprocess.Popen([*cmd,'osr',CONFIG],env=env)
        proc=Path('/proc')/str(p.pid)
        print('LIVE',json.dumps(dict(pid=p.pid,ppid=os.getpid(),cwd=str((proc/'cwd').resolve()),
              args=(proc/'cmdline').read_bytes().decode().split(chr(0)),gpu=None,
              mib=0,log_bytes=(ROOT/'run.log').stat().st_size)),flush=True)
        require(p.wait()==0 and (ROOT/'osr/complete.json').exists(),'Risk calibration or inference failed')
        subprocess.run([*cmd,'score',CONFIG],env=env,check=True)
        return
    if 'reference_run' not in CFG:
        subprocess.run([sys.executable,'-u','-m','experiments.osr.build'],check=True)
    if CFG.get('verifier')=='budget_membership' and CFG['build_support']:
        subprocess.run([sys.executable,'-u','-m','experiments.osr.budget_build',CONFIG],check=True)
    if CFG.get('verifier')=='budget_supplement' and CFG['build_supplement']:
        subprocess.run([sys.executable,'-u','-m','experiments.osr.budget_supplement_build',CONFIG],check=True)
    if CFG.get('verifier')=='compact_bank':
        subprocess.run([sys.executable,'-u','-m','experiments.osr.compact_summary',CONFIG],check=True)
    paired = CFG.get('paired_clean')
    if paired:
        subprocess.run([sys.executable,'-u','-m','experiments.osr.clean_pair','build',CONFIG],check=True)
    if GROUND_TASKS:
        with ThreadPoolExecutor(max_workers=2) as pool:
            source=[pool.submit(worker,task,i) for i,task in enumerate(GROUND_TASKS)]
            for job in source:
                job.result()
        print('BOTH_GROUND_MODELS_FROZEN',flush=True)
    standalone = CFG.get('verifier')=='standalone'
    with ThreadPoolExecutor(max_workers=1 if paired else 3 if standalone else 2 if 'reference_run' in CFG else 1) as pool:
        # One paired verifier serves both immutable R42 candidate files.
        ready = ['dura'] if CFG.get('verifier') in ('fusion','quality','shared_negative','transition','cohort') else CFG['paths']
        if CFG.get('verifier') in ('spectral','admission','order','removal','endpoint','revocation','handover','window','tangent','relative','profile','ranking','crossfield','support_transfer','competition','conditional','signature','slope','replicates','mirror','cycle_pair','axis_transfer','compact_bank','registration_wccn','versioned_admission','day_subspace','identity_guard','family_agreement','orbit_kernel','template_exposure','local_exposure','reciprocal_review','conditional_recovery','branch_correlation','witness_persistence','gallery_projection','identity_mixture','crossed_strength','transfer_strength','cohort_agreement','cohort_preference','cohort_offset','support_influence','pair_interaction','device_predictive','precision','twins','calendar','calibration'):
            ready = ['osr']
        if standalone:
            ready = ['osr','raw','dura']
        if ALIGNED:
            from .aligned_predict import check_config
            check_config(CFG)
            ready = ['osr','practical']
        if TRANSFER:
            ready = ['osr']
        if CFG.get('verifier')=='budget_membership' or CFG.get('replay'):
            ready = ['osr']
        if paired:
            ready = ['osr','clean','practical']
        jobs=[pool.submit(worker,path,i%2) for i,path in enumerate(ready)]
        for job in jobs:
            job.result()
    if CFG.get('named_verification'):
        from .device_predictive import resolve
        resolve(CFG).bind_run(ROOT,CFG)
    scorer = ['experiments.osr.clean_pair','score'] if paired else ['experiments.osr.score']
    if ALIGNED or TRANSFER:
        scorer = ['experiments.osr.aligned_score']
    if CFG.get('verifier')=='budget_membership':
        scorer = ['experiments.osr.budget_score']
    if CFG.get('replay'):
        scorer = ['experiments.osr.budget_replay','score']
    if CFG.get('verifier') in REGISTERED_EVALUATIONS:
        scorer = ['experiments.osr.'+CFG['verifier'],'score']
    subprocess.run([sys.executable,'-u','-m',*scorer,CONFIG],check=True)


if __name__=='__main__':
    main()
