"""Dispatch only the registered source rows under shared N607 capacity locks."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .source import read, require, write


def outstanding(job,uid,apps,proc=Path('/proc')):
    pid = job.get('pid')
    resident = apps.get((uid,pid),0)
    if job.get('status','RUNNING')=='RUNNING' and pid and (uid,pid) not in apps:
        # A stopped dispatcher may not have reaped its finished workers.
        # A queued, stopped or unobservable process retains the entire reservation.
        try:
            fields = (proc/str(pid)/'stat').read_bytes().rpartition(b') ')[2].split()
        except (FileNotFoundError,PermissionError):
            fields = []
        if fields[:1]==[b'Z']:
            return 0
    return max(0,job['peak_mib']-resident)


def devices():
    def smi(query):
        result = subprocess.check_output(['nvidia-smi','--query-'+query,'--format=csv,noheader,nounits'],text=True)
        return [line.split(', ') for line in result.splitlines()]
    cards = {int(i):(uid,int(free)) for i,uid,free in smi('gpu=index,uuid,memory.free')}
    apps = {(uid,int(pid)):int(mem) for uid,pid,mem in smi('compute-apps=gpu_uuid,pid,used_memory')}
    return cards,apps



def stop_at_deadline(processes):
    # Only unreaped direct children of this dispatcher and this immutable release.
    pending=[]
    unresolved=[]
    for row,child in processes.items():
        if child.poll() is not None:
            continue
        proc=Path('/proc')/str(child.pid)
        try:
            argv=(proc/'cmdline').read_bytes().decode().split(chr(0))[:-1]
            cwd=(proc/'cwd').resolve(strict=True)
        except OSError as exc:
            if child.poll() is None:
                unresolved.append((row,child.pid,str(exc)))
            continue
        if cwd!=Path.cwd() or argv!=child.args or row not in argv:
            if child.poll() is None:
                unresolved.append((row,child.pid,'unexpected command or working directory'))
            continue
        pending.append((row,child))
    for row,child in pending:
        print('DEADLINE_STOP',row,child.pid,flush=True)
        child.terminate()
    for _,child in pending:
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    require(not unresolved,f'Unverified children at deadline: {unresolved}')


def main():
    cfg = read(sys.argv[1])
    project = Path.cwd().parents[1]
    rid = cfg['run_id']
    run = project/'runs'/rid
    expected = [m+'_'+f for f in ('full','hold01','hold23','hold45')
                for m in ('metric','rank','tail','virtual')]
    if Path(sys.argv[1]).name=='pamf_transfer_03.json':
        expected = [m+'_'+f for f in ('full','hold01','hold23','hold45')
                    for m in ('tangent','tangentv','contract','contractv')]
    if Path(sys.argv[1]).name=='pamf_transfer_02.json':
        expected = [m+'_'+f for f in ('full','hold01','hold23','hold45')
                    for m in ('time','timev','native','nativev')]
    comparison = Path(sys.argv[1]).name=='pamf_transfer_05.json'
    pairedphase = Path(sys.argv[1]).name=='pamf_transfer_15.json'
    subspaces = pairedphase or Path(sys.argv[1]).name=='pamf_transfer_11.json'
    centered = subspaces or Path(sys.argv[1]).name=='pamf_transfer_06.json'
    dual = Path(sys.argv[1]).name=='pamf_transfer_10.json'
    compete = Path(sys.argv[1]).name=='pamf_transfer_13.json'
    phasefix = Path(sys.argv[1]).name=='pamf_transfer_14.json'
    pairs = Path(sys.argv[1]).name=='pamf_transfer_16.json'
    grouped = Path(sys.argv[1]).name=='pamf_transfer_17.json'
    multirx = Path(sys.argv[1]).name=='pamf_transfer_18.json'
    anchored = Path(sys.argv[1]).name=='pamf_transfer_20.json'
    calibrate = anchored or Path(sys.argv[1]).name=='pamf_transfer_19.json'
    drift = Path(sys.argv[1]).name=='pamf_transfer_24.json'
    odds = drift or Path(sys.argv[1]).name=='pamf_transfer_23.json'
    directional = Path(sys.argv[1]).name=='pamf_transfer_27.json'
    dispersion = directional or Path(sys.argv[1]).name=='pamf_transfer_26.json'
    layers = dispersion or Path(sys.argv[1]).name=='pamf_transfer_25.json'
    head_test = layers or odds or Path(sys.argv[1]).name=='pamf_transfer_22.json'
    forked = head_test or Path(sys.argv[1]).name=='pamf_transfer_21.json'
    kin = forked or calibrate or multirx or grouped or pairs or phasefix or compete or Path(sys.argv[1]).name=='pamf_transfer_12.json'
    det = kin or dual or Path(sys.argv[1]).name=='pamf_transfer_09.json'
    gap = det or Path(sys.argv[1]).name=='pamf_transfer_08.json'
    virtual = gap or Path(sys.argv[1]).name=='pamf_transfer_07.json'
    strict = virtual or centered or comparison or Path(sys.argv[1]).name=='pamf_transfer_04.json'
    if strict:
        expected = [m+'_'+f for f in ('hold01','hold23','hold45') for m in ('ce','pair')]
        require(cfg['epochs']==(0 if centered else 20) and cfg['held_rx']==8,'Incorrect scratch fold')
    if subspaces:
        expected = [m+'_'+f for f in ('hold01','hold23','hold45') for m in ('ce','detce','bridge')]
    if pairedphase:
        expected = [m+'_'+f for f in ('hold01','hold23','hold45') for m in ('dualphase','dualslope','dualboth')]
    if comparison:
        expected = [m+'_'+f for f in ('hold01','hold23','hold45') for m in ('phase','noise','both')]
    if virtual:
        expected = [m+'_'+f for f in ('hold01','hold23','hold45') for m in ('mix','random','physics')]
        require(cfg['virtual_seed']==2026122907 and cfg['identities']==24 and cfg['aux_weight']==.25,
                'Wrong virtual identity design')
    if gap:
        expected = [m+'_'+f for f in ('hold01','hold23','hold45')
                    for m in ('realband','vband','crossce','crossband')]
        require((cfg['positive'],cfg['negative'],cfg['band_weight'])==(.8,.65,.125),'Wrong gap training')
    if det:
        expected = [m+'_'+f for f in ('hold01','hold23','hold45')
                    for m in ('detband','detpair','detcross','detce')]
        if kin:
            expected = [m+'_'+f for f in ('hold01','hold23','hold45') for m in ('anonrand','kinphys','kinrand')]
            require(cfg['parent_fraction']==.75,'Wrong relative family offset')
        if compete:
            expected = [m+'_'+f for f in ('hold01','hold23','hold45')
                        for m in ('outrank','stopped','sigonly','jointgap')]
            require((cfg['competition_weight'],cfg['proxy'])==(.125,'kinrand'),'Wrong proxy penalty')
        if phasefix:
            expected = [m+'_'+f for f in ('hold01','hold23','hold45')
                        for m in ('phasefix','slopefix','bothfix')]
            require((cfg['phase_origin'],cfg['proxy'])==(119.5,'kinrand'),'Wrong phase reference')
        if forked:
            from . import prefix
            modes=prefix.DIRECTIONS if directional else prefix.SCALAR if dispersion else prefix.PAIRS if layers else prefix.DRIFT if drift else prefix.ODDS if odds else prefix.LOGITS if head_test else prefix.SEPARATED
            expected=[m+'_'+f for m in modes for f in ('hold01','hold23','hold45')]
            if directional:
                require((cfg['directions'],cfg['ridge'])==(11,'mean_power'),'Wrong directional readout')
            if drift:
                require(cfg['extrapolation']==1.,'Wrong source extrapolation factor')
            if odds:
                require((cfg['logit_weight'],cfg['confidence'],cfg['known_retention'])==(.025,.95,.95),
                        'Wrong odds design')
            elif dispersion:
                require((cfg['dispersion_weight'],cfg['side_ratio'],cfg['confidence'],cfg['known_retention'])==
                        (.125,.25,.95,.95),'Wrong dispersion design')
            elif layers:
                require((cfg['relation_weight'],cfg['side_ratio'],cfg['confidence'],cfg['known_retention'])==
                        (.25,.25,.95,.95),'Wrong relation design')
            elif head_test:
                require((cfg['logit_weight'],cfg['rank_gap'],cfg['confidence'])==(.025,1.,.95),
                        'Wrong joint classifier design')
            require(cfg['proxy']=='kinrand' and cfg['ref_budget']==5 and
                    (cfg['quantile'],cfg['cutoff_weight'],cfg['split_epoch'],cfg['guard'],
                     cfg['shared_warmup'])==(.05,.125,10,.01,360),'Wrong shared warmup')
        if calibrate:
            parents={'kinrand':'20261229-phase1-pamf-kin-wisig-m9-r12',
                     'proxyrx':'20261229-phase1-pamf-multirx-wisig-m12-r18'}
            modes=('floorreal','floorproxy','floorall','floorlate')
            if anchored:
                del parents['proxyrx']
                modes=('fixedall','fixedreal','fixedproxy','fixedlight')
                require((cfg['light_factor'],cfg['guard'])==(.25,.01),'Wrong calibration guard')
            expected=[m+'_'+f for ms in (tuple(parents),modes)
                      for f in ('hold01','hold23','hold45') for m in ms]
            require(cfg['parents']==parents and cfg['proxy']=='kinrand' and cfg['ref_budget']==5 and
                    (cfg['quantile'],cfg['cutoff_weight'],cfg['split_epoch'])==(.05,.125,10),
                    'Wrong source calibration plan')
        if multirx:
            expected = [m+'_'+f for f in ('hold01','hold23','hold45')
                        for m in ('realrx','proxyrx','jointrx','laterx')]
            require(cfg['ref_budget']==5 and cfg['split_epoch']==10 and cfg['proxy']=='kinrand' and
                    cfg['reuse_source_scores']=='20261229-phase1-pamf-kin-wisig-m9-r12','Wrong mixed RX design')
        if grouped:
            expected = [m+'_'+f for f in ('hold01','hold23','hold45')
                        for m in ('spread','siblings','spreadhalf','sibhalf')]
            require(cfg['response_multipliers']==[1.,.5] and cfg['proxy']=='kinrand' and
                    cfg['reuse_source_scores']=='20261229-phase1-pamf-kin-wisig-m9-r12','Wrong proxy grouping')
        if pairs:
            expected = [m+'_'+f for f in ('hold01','hold23','hold45')
                        for m in ('views','matched','invariant','relational')]
            require((cfg['correction'],cfg['extra_weight'],cfg['proxy'])==('training_only',.125,'kinrand'),
                    'Wrong paired correction')
        if dual:
            expected = [m+'_'+f for f in ('hold01','hold23','hold45') for m in ('blend','late','early','bridge')]
        require(cfg['geometry_forward']==('paired_train_eval' if dual else 'eval_with_grad'),'Wrong geometry route')
    train_module = 'experiments.pamf_open_ground.'+('strict' if strict else 'worker')
    if centered:
        train_module = 'experiments.pamf_open_ground.subspaces' if subspaces else 'experiments.pamf_open_ground.centered'
    if pairedphase:
        train_module = 'experiments.pamf_open_ground.pairedphase'
    from . import reinforce
    timed={f'pamf_transfer_{n}.json':rows for n,rows in {**reinforce.TIMED_ROWS,**reinforce.ORDERED_ROWS}.items()}
    continuation=Path(sys.argv[1]).name in ('pamf_transfer_35.json','pamf_transfer_36.json','pamf_transfer_37.json','pamf_transfer_38.json','pamf_transfer_39.json','pamf_transfer_40.json','pamf_transfer_41.json','pamf_transfer_43.json','pamf_transfer_44.json','pamf_transfer_47.json','pamf_transfer_50.json') or Path(sys.argv[1]).name in timed
    if continuation:
        reinforce.validate(cfg)
        expected={'pamf_transfer_35.json':reinforce.ROWS,'pamf_transfer_36.json':reinforce.DELTA_ROWS,
                  'pamf_transfer_37.json':reinforce.ENERGY_ROWS,'pamf_transfer_38.json':reinforce.boundary.ROWS,
                  'pamf_transfer_39.json':reinforce.protection.ROWS,'pamf_transfer_40.json':reinforce.clean_geometry.ROWS,
                  'pamf_transfer_41.json':reinforce.field_teacher.ROWS,'pamf_transfer_43.json':reinforce.reference_open.ORIGINAL_ROWS,
                  'pamf_transfer_44.json':reinforce.LONG_ROWS,'pamf_transfer_47.json':reinforce.REPEAT_ROWS,
                  'pamf_transfer_50.json':reinforce.EXPOSURE_ROWS,
                  **timed}[Path(sys.argv[1]).name]
        train_module='experiments.pamf_open_ground.reinforce'
    audit=Path(sys.argv[1]).name=='pamf_transfer_42.json'
    if audit:
        from . import branch_audit
        branch_audit.validate(cfg)
        expected=branch_audit.ROWS
        train_module='experiments.pamf_open_ground.branch_audit'
    population=Path(sys.argv[1]).name in ('pamf_transfer_48.json','pamf_transfer_49.json','pamf_transfer_51.json','pamf_transfer_52.json','pamf_transfer_58.json','pamf_transfer_62.json','pamf_transfer_66.json','pamf_transfer_67.json','pamf_transfer_68.json','pamf_transfer_69.json','pamf_transfer_70.json','pamf_transfer_72.json','pamf_transfer_73.json','pamf_transfer_74.json','pamf_transfer_76.json','pamf_transfer_78.json','pamf_transfer_79.json','pamf_transfer_80.json','pamf_transfer_89.json','pamf_transfer_91.json','pamf_transfer_92.json','pamf_transfer_96.json','pamf_transfer_97.json','pamf_transfer_100.json','pamf_transfer_105.json','pamf_transfer_126.json','pamf_transfer_109.json','pamf_transfer_127.json','pamf_transfer_129.json','pamf_transfer_143.json','pamf_transfer_153.json','pamf_transfer_163.json','pamf_transfer_173.json','pamf_transfer_182.json','pamf_transfer_185.json','pamf_transfer_194.json','pamf_transfer_197.json','pamf_transfer_206.json','pamf_transfer_209.json','pamf_transfer_218.json','pamf_transfer_221.json','pamf_transfer_230.json','pamf_transfer_231.json','pamf_transfer_233.json','pamf_transfer_242.json','pamf_transfer_243.json','pamf_transfer_245.json','pamf_transfer_254.json','pamf_transfer_255.json','pamf_transfer_257.json','pamf_transfer_266.json','pamf_transfer_267.json','pamf_transfer_269.json','pamf_transfer_278.json','pamf_transfer_279.json')
    if population:
        if Path(sys.argv[1]).name=='pamf_transfer_279.json':
            from . import keep_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_278.json':
            from . import keep_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_269.json':
            from . import keep_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_267.json':
            from . import fine_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_266.json':
            from . import fine_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_257.json':
            from . import fine_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_255.json':
            from . import noise_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_254.json':
            from . import noise_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_245.json':
            from . import noise_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_243.json':
            from . import later_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_242.json':
            from . import stage_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_233.json':
            from . import stage_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_231.json':
            from . import early_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_230.json':
            from . import twenty_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_221.json':
            from . import twenty_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_218.json':
            from . import harmonic_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_209.json':
            from . import harmonic_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_206.json':
            from . import repeat_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_197.json':
            from . import repeat_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_194.json':
            from . import many_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_185.json':
            from . import many_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_182.json':
            from . import ground_challenge as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_173.json':
            from . import switch_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_163.json':
            from . import rank_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_153.json':
            from . import joint_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_143.json':
            from . import profile_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_129.json':
            from . import balanced_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_127.json':
            from . import field_profiles as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_109.json':
            from . import combined_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_126.json':
            from . import waveform_transfer as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_105.json':
            from . import same_receiver as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_100.json':
            from . import matched_controls as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_97.json':
            from . import geometry_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_96.json':
            from . import geometry_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_92.json':
            from . import channel_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_91.json':
            from . import channel_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_89.json':
            from . import radio_stability as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_80.json':
            from . import native_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_79.json':
            from . import native_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_78.json':
            from . import paired_export as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_76.json':
            from . import changing_roster as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_74.json':
            from . import radio_neighbors as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_73.json':
            from . import radio_variation as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_72.json':
            from . import radio_realism as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_70.json':
            from . import frozen_front as diagnostic
        elif Path(sys.argv[1]).name in ('pamf_transfer_67.json','pamf_transfer_68.json','pamf_transfer_69.json'):
            from . import frozen_packet as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_66.json':
            from . import fresh_protected as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_62.json':
            from . import fresh_gallery as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_58.json':
            from . import channel_order as diagnostic
        elif Path(sys.argv[1]).name in ('pamf_transfer_51.json','pamf_transfer_52.json'):
            from . import gallery_audit as diagnostic
        elif Path(sys.argv[1]).name=='pamf_transfer_49.json':
            from . import reference_audit as diagnostic
        else:
            from . import new_population as diagnostic
        diagnostic.validate(cfg)
        expected=list(diagnostic.ROWS)
        train_module=diagnostic.__name__
    recovery_run=Path(sys.argv[1]).name=='pamf_transfer_33.json'
    if recovery_run:
        from . import pgt2
        pgt2.validate(cfg)
        expected=pgt2.ROWS
        train_module='experiments.pamf_open_ground.pgt2'
    original_run=Path(sys.argv[1]).name=='pamf_transfer_28.json'
    if original_run:
        from .original import ROWS, REUSE, SOURCE_RUN
        require(cfg['source_run']==SOURCE_RUN and cfg['reuse']==REUSE and cfg['epochs']==0,
                'Only original six-class E50 checkpoints may be evaluated')
        expected=ROWS
        train_module='experiments.pamf_open_ground.original'
    score_module = 'experiments.pamf_open_ground.'+('strict_score' if strict else 'score')
    require(Path.cwd().name==rid+'-release' and cfg['rows']==expected and cfg['steps']==(222*reinforce.duration(expected[0]) if continuation else 0 if subspaces or original_run or recovery_run or audit or population else 720 if strict and not centered else 840)
            and cfg['model_seed']==(None if expected in (reinforce.REPEAT_ROWS,reinforce.NEGATIVE_ROWS,reinforce.MEMBER_ROWS,reinforce.GUARD_ROWS) else 2026092701),'Incorrect matrix')
    shared = project/'runtime/phase2_gpu'
    queue = shared/('PAMF-'+rid+'.json')
    require(not queue.exists(),'Existing reservation, reconcile first')
    write(run/'started.json',dict(pid=os.getpid(),cwd=str(Path.cwd()),run_id=rid))
    waiting = list(expected)
    workers, scores, claims, failed, scored = {}, {}, {}, [], []
    peak = cfg['peak_mib']
    def publish():
        tmp = queue.with_suffix('.tmp')
        write(tmp,dict(owner='PAMF',run_id=rid,pid=os.getpid(),updated=time.time(),
                       ready=[dict(task=r,peak_mib=peak) for r in waiting],
                       reservations=list(claims.values()),status='ACTIVE' if waiting or claims else 'IDLE'))
        os.replace(tmp,queue)
    def start(row, gpu, uid, free, pending):
        claims[row]=dict(task=row,peak_mib=peak,gpu=gpu,uuid=uid,status='RESERVED')
        publish()
        print('RESERVED',row,gpu,free,pending,flush=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uid,CUDA_DEVICE_ORDER='PCI_BUS_ID')
        try:
            module = ('experiments.pamf_open_ground.calibration'
                      if calibrate and row.split('_')[0] in parents else train_module)
            p = subprocess.Popen([sys.executable,'-u','-m',module,row],env=env)
        except OSError:
            claims.pop(row)
            publish()
            raise
        workers[row]=p
        claims[row].update(pid=p.pid,status='RUNNING')
        publish()
        print('START',row,p.pid,gpu,flush=True)
    publish()
    if comparison or grouped or multirx:
        for fold in ('hold01','hold23','hold45'):
            for m in (('kinrand',) if grouped or multirx else ('ce','pair')):
                subprocess.run([sys.executable,'-u','-m',score_module,m+'_'+fold,cfg['reuse_source_scores']],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    live=set()
    deadline=cfg.get('stop_epoch_utc')
    while workers or scores or waiting:
        if deadline is not None and time.time()>=deadline:
            stop_at_deadline({**workers,**scores})
            interrupted=[r for r in expected if r not in scored and r not in failed]
            waiting.clear()
            claims.clear()
            publish()
            write(run/'status.json',dict(failed=failed,scored=scored,complete=False,interrupted=interrupted,
                                          reason='user_deadline'))
            return
        cards,apps = devices()
        for row,p in list(workers.items()):
            job = claims[row]
            if p.poll() is None:
                key=(job['uuid'],p.pid)
                if key in apps and row not in live:
                    proc=Path('/proc')/str(p.pid)
                    try:
                        info=dict(pid=p.pid,ppid=os.getpid(),cwd=str((proc/'cwd').resolve()),
                            args=(proc/'cmdline').read_bytes().decode().split(chr(0)),gpu=job['gpu'],
                            uuid=key[0],mib=apps[key],log_bytes=(run/'run.log').stat().st_size)
                    except FileNotFoundError:
                        continue
                    print('LIVE',row,json.dumps(info),flush=True)
                    live.add(row)
                continue
            del workers[row],claims[row]
            if p.returncode or not (run/row/'predicted.json').exists():
                failed.append(row)
            else:
                args=[train_module,row,'score'] if continuation or audit or population else [score_module,row]
                scores[row]=subprocess.Popen([sys.executable,'-u','-m',*args],
                                              env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
            publish()
        for row,p in list(scores.items()):
            if p.poll() is not None:
                del scores[row]
                if p.returncode or not (run/row/'complete.json').exists():
                    failed.append(row)
                else:
                    scored.append(row)
        if failed and waiting:
            print('STOP_NEW_DISPATCH',failed,flush=True)
            waiting.clear()
            publish()
        if waiting:
            for gpu in sorted(cards,key=lambda g:-cards[g][1]):
                if not waiting or (deadline is not None and time.time()>=deadline):
                    break
                if sum(j['gpu']==gpu for j in claims.values()) >= (2 if virtual or subspaces else 1):
                    continue
                with (shared/f'gpu-{gpu}.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    current,apps = devices()
                    uid,free = current[gpu]
                    pending=0
                    for f in shared.glob('*.json'):
                        item=read(f)
                        for job in item.get('jobs',item.get('reservations',[])):
                            if job.get('gpu')==gpu and job.get('status','RUNNING') in ('STARTING','RESERVED','RUNNING'):
                                pending += outstanding(job,uid,apps)
                    if free-pending >= peak+cfg['reserve_mib']:
                        index=next((i for i,r in enumerate(waiting) if not forked or prefix.ready(run,r)),None)
                        if index is None:
                            break
                        start(waiting.pop(index),gpu,uid,free,pending)
        if workers or scores or waiting:
            time.sleep(3 if workers else 8)
    write(run/'status.json',dict(failed=failed,scored=scored,complete=set(scored)==set(expected)))
    require(set(scored)==set(expected),'Incomplete matrix, see logs')
    print('MATRIX_COMPLETE',len(scored),flush=True)


if __name__=='__main__':
    main()
