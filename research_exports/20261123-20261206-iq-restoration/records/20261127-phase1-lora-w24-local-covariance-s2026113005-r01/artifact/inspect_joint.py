import json
import subprocess
from pathlib import Path
import sys

p=Path.cwd()
base='20261126-phase1-lora-w24-joint-pamf-s2026112991-r01'
pl='20261127-phase1-lora-w24-local-covariance-s2026113005-r01'
run,action,*args=sys.argv[1:]
assert run in (base,pl) and action in ('score','latency','readout')
local=p/'local_artifacts'/run
scratch=local
pfx='OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 '
if action in ('latency','readout'):
    gpu=int(args[0])
    assert 0<=gpu<=7
    pfx+=f'CUDA_VISIBLE_DEVICES={gpu} '
script=(scratch/{'latency':'time_joint_source.py','score':'audit_joint_source.py','readout':'readout_diagnostic.py'}[action]).read_bytes()
target='n607-project:'
python='<host-home>/.conda/envs/CVS-RFFI/bin/python'
raw=subprocess.check_output(['ssh','-F',str(p/'tools/n607_ssh_config'),'-o','BatchMode=yes','N607',
    f'cd {target} && {pfx}{python} - {run}'],input=script)
result=json.loads(raw.decode().strip().splitlines()[-1])
if action in ('latency','readout'):
    assert result['target_reads']==0 and result['physical_gpu']==str(gpu)
    name='b1-source.json' if action=='latency' else 'readout-source.json'
else:
    assert result['n_physical']==300
    name='source-summary.json'
with (local/name).open('x',encoding='utf-8') as out:
    json.dump(result,out,ensure_ascii=False,indent=2)
if action in ('latency','readout'):
    print(json.dumps(result))
else:
    print(json.dumps({k:result[k] for k in ('state','scores','intervals','proof')}))
