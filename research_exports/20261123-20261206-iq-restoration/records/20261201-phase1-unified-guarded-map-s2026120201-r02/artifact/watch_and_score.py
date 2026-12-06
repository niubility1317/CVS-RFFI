from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, os, shlex, subprocess, sys, time

run='20261201-phase1-unified-guarded-map-s2026120201-r02'
top=Path('project:')
local=top/'local_artifacts'/run
context=json.loads((local.parent/'20261129-phase1-shared-scratch-relaxed-s2026112967-r01'/'context.json').read_text(encoding='utf-8'))
project=context['project']
remote=f'{project}/runs/{run}'
release=f'{project}/releases/{run}-release'
score_root=f'{project}/runs/{run}-independent-score/wisig'
module='experiments.pamf_lora_main.shared_gain_subspace_score'
target='G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers'
flags=['-F',str(top/'tools'/'n607_ssh_config'),'-o','BatchMode=yes','-o','ConnectTimeout=8']
ssh=['ssh',*flags,'-T','N607']
scp=['scp','-q',*flags]

launch_state=local/'release'/'submit.json'
assert json.loads(launch_state.read_text())['archive_transfer']=='VERIFIED'
while True:
    try:
        reply=subprocess.run([*ssh, 'cat '+shlex.quote(remote+'/state.json')],capture_output=True,timeout=22)
        if reply.returncode:
            time.sleep(15)
            continue
        state=json.loads(reply.stdout)
    except (subprocess.TimeoutExpired,json.JSONDecodeError):
        time.sleep(15)
        continue
    if state.get('status')=='FAILED':
        detail=subprocess.run([*ssh,'tail -n 16 '+shlex.quote(remote)+'/fit-*.log '+shlex.quote(remote)+'/predict-*.log'],
                              capture_output=True,timeout=22)
        print(detail.stdout.decode(errors='replace'))
        raise RuntimeError(state)
    if state.get('status')=='ALL_SCREEN_PREDICTIONS_FROZEN':
        assert state['run_id']==run and state['target_truth_read'] is False and state['datasets']==['lora','wisig']
        break
    time.sleep(15)
print('ALL_SCREEN_PREDICTIONS_FROZEN',flush=True)
frozen=local/'frozen'
frozen.mkdir(exist_ok=False)
subprocess.run([*scp,f'N607:{remote}/state.json',str(frozen)],check=True,timeout=30)
for ds in ('lora','wisig'):
    dest=frozen/ds
    dest.mkdir()
    subprocess.run([*scp,f'N607:{remote}/{ds}/predictions.npz',f'N607:{remote}/{ds}/frozen.json',str(dest)],check=True,timeout=30)
source=local/'source'
source.mkdir(exist_ok=False)
for ds in ('lora','wisig'):
    dest=source/ds
    dest.mkdir()
    names=('fit.json','gain.pt','source_positions.npy','b1.json','guard-fit.json','guard.pt','guard_source_positions.npy')
    subprocess.run([*scp,*(f'N607:{remote}/source/{ds}/{name}' for name in names),str(dest)],check=True,timeout=30)
out=local/'score'
out.mkdir(exist_ok=False)
def score_lora():
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    subprocess.run([sys.executable,'-u','-m',module,'lora','--root',str(frozen),
                    '--reference',target,'--output',str(out/'lora'),'--unified-guarded-map'],env=env,check=True)
def score_wisig():
    command=shlex.join(['env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=1',context['python'],
                        '-u','-m',module,'wisig','--root',remote,'--reference',project,'--output',score_root,'--unified-guarded-map'])
    subprocess.run([*ssh,'cd '+shlex.quote(release)+' && '+command],check=True,timeout=200)
    (out/'wisig').mkdir()
    subprocess.run([*scp,f'N607:{score_root}/scores.json',str(out/'wisig')],check=True,timeout=30)
with ThreadPoolExecutor(max_workers=2) as pool:
    jobs=(pool.submit(score_lora),pool.submit(score_wisig))
    for job in jobs:
        job.result()
for ds in ('lora','wisig'):
    result=json.loads((out/ds/'scores.json').read_text(encoding='utf-8'))
    if result['run_id']!=run or result['status']!='ANALYZED' or result['count']!=600 or result['truth_last'] is not True:
        raise ValueError('Independent score did not close')
    print(json.dumps(dict(dataset=ds,correct={v:x['correct'] for v,x in result['views'].items()},promotion=result['promotion'])),flush=True)
