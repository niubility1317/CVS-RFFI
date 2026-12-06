from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import time

BASE = Path('project:')
ROOT = Path(__file__).parent
SCORE = ROOT.name
TRAIN = '20261201-phase1-shared-jointfailure-retrain-s2026120113-r01'
FORMAL = '20261201-phase1-shared-jointfailure-retrain-formal-s2026120113-r01'
CTX = json.loads((BASE/'local_artifacts'/'20261129-phase1-shared-scratch-relaxed-s2026112967-r01'/'context.json').read_text(encoding='utf-8'))
PROJECT = PurePosixPath(CTX['project'])
PRED = PROJECT/'runs'/FORMAL
SOURCE = PROJECT/'runs'/TRAIN
R_OUT = PROJECT/'runs'/SCORE
RELEASE = PROJECT/'releases'/(FORMAL+'-release')
REPO = Path('n607-project:/wisig-r69-screen-audit/CVS-RFFI-repo')
EXP = BASE/'local_artifacts'/FORMAL/'exposure.json'
FROZEN = ROOT/'frozen'
LORA = Path('F:/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
SSH_CONF = BASE/'tools'/'n607_ssh_config'
SSH = ['ssh','-F',str(SSH_CONF),'-T','-o','BatchMode=yes','-o','ConnectTimeout=8','N607']
SCP = ['scp','-F',str(SSH_CONF),'-o','BatchMode=yes','-o','ConnectTimeout=8']
MOD = 'experiments.pamf_lora_main.shared_jointfailure_retrain_formal'
DS = ('lora','wisig')

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)

def remote(argv, **opts):
    safe_cmd = shlex.join([str(arg) for arg in argv])
    return subprocess.run([*SSH,safe_cmd], check=True, **opts)

def from_n607(paths, output):
    subprocess.run([*SCP,'-pr',*(f'N607:{p}' for p in paths),str(output)], check=True, timeout=400)

def wait_frozen():
    failures = 0
    while True:
        try:
            result = remote(['cat',PRED/'state.json'], timeout=25, capture_output=True, encoding='utf-8')
            state = json.loads(result.stdout)
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            failures += 1
            print('SCORE_READBACK_RETRY', failures, str(exc), flush=True)
            if failures == 8:
                raise
            time.sleep(30)
            continue
        failures = 0
        if state['run_id'] != FORMAL or state['source_run'] != TRAIN or state['target_truth_read'] is not False:
            raise ValueError('Unexpected formal prediction state')
        if state['status'] == 'FAILED':
            raise RuntimeError(f'Formal matrix did not freeze: {state.get("error", "unknown formal failure")}')
        if state['status'] == 'ALL_FORMAL_PREDICTIONS_FROZEN':
            tags = {f'shard-{i}' for i in range(4)}
            if set(state['shards']) != tags or tuple(state['datasets']) != DS or len(state['views']) != 7:
                raise ValueError('Frozen state has inconsistent shard coverage')
            print('BOTH_MATRICES_FROZEN', flush=True)
            return
        time.sleep(30)

def local_lora():
    FROZEN.mkdir()
    paths = ['state.json', 'lora', 'wisig', *(s+'-b1.json' for s in DS),
             *(f'shard-{i}-complete.json' for i in range(4))]
    from_n607([PRED/p for p in paths], FROZEN)
    for dataset in DS:
        out = ROOT/'source'/dataset
        out.mkdir(parents=True)
        from_n607([SOURCE/dataset/p for p in ('fit.json','u_positions.npy')], out)
    from_n607([SOURCE/'state.json'], ROOT/'source')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONUTF8='1')
    with (ROOT/'lora-score.log').open('x', encoding='utf-8') as log:
        subprocess.run([sys.executable,'-u','-m',MOD,'lora',
                        '--root',str(FROZEN),'--dataset',str(LORA),
                        '--exposure-file',str(EXP),'--output',str(ROOT/'lora')],
                       cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
    print('LORA_SCORED',flush=True)

def remote_wisig():
    remote(['mkdir',R_OUT],timeout=30)
    subprocess.run([*SCP,str(EXP),f'N607:{R_OUT}/exposure.json'],check=True,timeout=120)
    args = ['env','CUDA_VISIBLE_DEVICES=',CTX['python'],'-u','-m',MOD,'wisig',
            '--root',PRED,'--project',PROJECT,'--exposure-file',R_OUT/'exposure.json','--output',R_OUT/'wisig']
    inner = 'cd '+shlex.quote(str(RELEASE))+' && exec '+shlex.join([str(x) for x in args])
    with (ROOT/'wisig-score.log').open('x', encoding='utf-8') as log:
        remote(['sh','-c',inner], stdout=log, stderr=subprocess.STDOUT, timeout=3600)
    from_n607([R_OUT/'wisig'],ROOT)
    print('WISIG_SCORED',flush=True)

def analyze():
    from experiments.pamf_lora_main.shared_jointfailure_report import render
    scores = {ds:read(ROOT/ds/'scores.json') for ds in DS}
    if any(score.get('status')!='ANALYZED' or score.get('truth_last') is not True for score in scores.values()):
        raise ValueError('Unverified independent scores')
    lines = [
        'Both datasets use the same hard-packet joint architecture: packet phase tracking, per-frequency real gain, '
        'R17 priors and channel action, and a two-step physical solve. LoRa preserves native 8,192-point input amplitude; '
        'WiSig uses its native normalized 256-point path. Updated weights are separate.',
        '', 'The fusion heads and optimizers were initialized anew. Same-contract R02/R07/R17 and real-gain components '
        'start from each dataset own allowed source checkpoints. LoRa uses authorized generic source impairments and '
        'WiSig uses its original authorized source practical simulator. The previous joint-failure candidate was not loaded.',
        '', '4,096 source-U positions, seed 2026120113, fixed step 1,000, batch 2 (LoRa) / 16 (WiSig). '
        'AdamW fusion LR 3e-4 and branch LR 1e-5. Frozen default-head teachers: W24 E104 / Tri-SIG-TIME SSL F0. '
        'The loss uses waveform and clean preservation, teacher consistency, high-confidence clean pseudo-label CE, '
        'joint difficulty, channel-action consistency and anchor margin. True source-U TX, source V and target usage are zero.',
        '', '| Dataset | Train seconds | Training peak VRAM bytes | Teacher forwards | Accepted pseudo-label occurrences | '
        'Trainable fusion / priors / action / real gain |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    latency, fits = {}, {}
    for ds in DS:
        f = fits[ds] = read(ROOT/'source'/ds/'fit.json')
        latency[ds] = read(FROZEN/(ds+'-b1.json'))
        params = [f[x] for x in ('gain_parameters','trainable_r17_prior_parameters',
                                'trainable_action_parameters','trainable_real_gain_parameters')]
        pseudo = f['source_pseudo_labels']
        lines.append(f"| {ds} | {f['seconds']:.1f} | {f['peak_cuda_bytes']} | {f['F_reads']} | "
                     f"{pseudo['accepted']}/{pseudo['exposures']} | "
                     f"{' / '.join(str(x) for x in params)} |")
    lines.extend(['', 'Train time includes preparation and smoke. Trainable component parameter counts are reported '
                  'per module; frozen recognizer and coarse branch are separate. B1 synchronized source-only '
                  'latency includes the frozen default head.', ''])
    lines.extend(f"- {ds} B1: [{ds}-b1.json](../frozen/{ds}-b1.json)" for ds in DS)
    lines.extend(['',f"New weights on N607: {SOURCE}/<dataset>/gain.pt, prior_all.pt, prior_last.pt, action.pt and real_expert.pt.",
                  'The formal benchmarks have historical exposure; archived same-packet controls were kept fixed. '
                  'The second reported subset also excludes the registered development positions.'])
    render(scores, ROOT/'analysis', candidate=TRAIN, method_lines=lines)
    write(ROOT/'complete.json',{'status':'ANALYZED','truth_last':True,'train_run':TRAIN,'formal_run':FORMAL,
                               'score_run':SCORE,'scores':{ds:str(ROOT/ds/'scores.json') for ds in DS},
                               'report':str(ROOT/'analysis'/'report.md'),'verified_at':datetime.now(timezone.utc).isoformat()})
    print('FORMAL_SCORED',flush=True)

def main():
    sys.path.insert(0, str(REPO))
    print('WAITING_FOR_BOTH_FROZEN_MATRICES',flush=True)
    wait_frozen()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(func) for func in (local_lora,remote_wisig)]
        for job in jobs:
            job.result()
    analyze()

if __name__ == '__main__':
    main()
