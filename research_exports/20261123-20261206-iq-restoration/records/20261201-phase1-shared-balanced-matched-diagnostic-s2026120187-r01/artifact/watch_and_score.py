from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import shlex
import subprocess
import sys
import time

root=Path(__file__).parent
base=root.parent.parent
run=root.name
current='20261201-phase1-shared-balanced-prior-gain-s2026120187-r01'
context=json.loads((root.parent/'20261129-phase1-shared-scratch-relaxed-s2026112967-r01'/'context.json').read_text())
project=context['project']
remote=project+'/runs/'+run
comparison=project+'/runs/'+current
release=project+'/releases/'+run+'-release'
module='experiments.pamf_lora_main.shared_balanced_matched_diagnostic'
target='F:/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers'
flags=['-F',str(base/'tools'/'n607_ssh_config'),'-o','BatchMode=yes','-o','ConnectTimeout=8']
ssh=['ssh',*flags,'-T','N607']
scp=['scp','-q',*flags]

launch=json.loads((root/'release'/'submit.json').read_text())
if launch['archive_transfer']!='VERIFIED' or launch['remote_compile']!='PASS':
    raise ValueError('Expected observed release')
while True:
    try:
        result=subprocess.run([*ssh,'cat '+shlex.quote(remote+'/state.json')],capture_output=True,timeout=22)
        state=json.loads(result.stdout) if result.returncode==0 else {}
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        time.sleep(12)
        continue
    if state.get('status')=='FAILED':
        raise RuntimeError(state)
    if state.get('status')=='ALL_SCREEN_PREDICTIONS_FROZEN':
        if state['run_id']!=run or state['target_truth_read'] is not False:
            raise ValueError('Wrong prediction freeze')
        break
    time.sleep(12)
print('BOTH_DIAGNOSTIC_PREDICTIONS_FROZEN',flush=True)
frozen=root/'frozen'
frozen.mkdir()
subprocess.run([*scp,f'N607:{remote}/state.json',str(frozen)],check=True,timeout=30)
for dataset in ('lora','wisig'):
    dest=frozen/dataset
    dest.mkdir()
    subprocess.run([*scp,f'N607:{remote}/{dataset}/predictions.npz',
                    f'N607:{remote}/{dataset}/frozen.json',str(dest)],check=True,timeout=30)
out=root/'score'
out.mkdir()

def score_lora():
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    subprocess.run([sys.executable,'-u','-m',module,'score','lora','--root',str(frozen),
        '--balanced-root',str(root.parent/current/'frozen'),'--reference',target,
        '--output',str(out/'lora')],env=env,check=True,timeout=240)

def score_wisig():
    dest=remote+'-independent-score/wisig'
    call=['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=1',context['python'],
          '-u','-m',module,'score','wisig','--root',remote,'--balanced-root',comparison,
          '--reference',project,'--output',dest]
    subprocess.run([*ssh,'cd '+shlex.quote(release)+' && '+shlex.join(call)],check=True,timeout=240)
    (out/'wisig').mkdir()
    subprocess.run([*scp,f'N607:{dest}/scores.json',str(out/'wisig')],check=True,timeout=40)

with ThreadPoolExecutor(max_workers=2) as pool:
    jobs=[pool.submit(job) for job in (score_lora,score_wisig)]
    for job in jobs:
        job.result()
for ds in ('lora','wisig'):
    s=json.loads((out/ds/'scores.json').read_text())
    if s['run_id']!=run or s['truth_last'] is not True or s['count']!=600 or not s['prior_exposure']:
        raise ValueError('Invalid independent retrospective readout')
    print(json.dumps(dict(dataset=ds,comparison={v:d['pairs']['inline_control'] for v,d in s['views'].items()})),flush=True)
