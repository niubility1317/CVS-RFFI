import json
import subprocess
from pathlib import Path
import sys

p=Path.cwd()
base='20261126-phase1-lora-w24-joint-pamf-s2026112991-r01'
pl='20261126-phase1-lora-w24-joint-pamf-clean-pl-s2026112991-r01'
run,action,*args=sys.argv[1:]
assert run in (base,pl) and action in ('score','latency')
local=p/'local_artifacts'/run
scratch=p/'local_artifacts'/base
pfx='OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '
if action=='latency':
    gpu=int(args[0])
    assert 0<=gpu<=7
    pfx+=f'CUDA_VISIBLE_DEVICES={gpu} '
script=(scratch/('time_joint_source.py' if action=='latency' else 'audit_joint_source.py')).read_bytes()
target='n607-project:'
python='<host-home>/.conda/envs/CVS-RFFI/bin/python'
raw=subprocess.check_output(['ssh','-F',str(p/'tools/n607_ssh_config'),'-o','BatchMode=yes','N607',
    f'cd {target} && {pfx}{python} - {run}'],input=script)
result=json.loads(raw.decode().strip().splitlines()[-1])
if action=='latency':
    assert result['target_reads']==0 and result['physical_gpu']==str(gpu)
    name='b1-source.json'
else:
    assert result['n_physical']==300
    name='source-summary.json'
with (local/name).open('x',encoding='utf-8') as out:
    json.dump(result,out,ensure_ascii=False,indent=2)
if action=='latency':
    print(json.dumps(result))
else:
    print(json.dumps({k:result[k] for k in ('state','scores','intervals','proof')}))
