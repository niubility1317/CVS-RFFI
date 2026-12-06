import json
from pathlib import Path
import subprocess
import sys

cwd=Path('project:')
run, action, *args=sys.argv[1:]
names={'20261127-phase1-lora-raw8192-r02-r07-r17-s2026113009-r01',
       '20261127-phase1-lora-raw8192-e104-strong-s2026113011-r01'}
assert run in names and action in ('audit','latency','projection','projection-score')
folder=cwd/'local_artifacts'/run
project='n607-project:'
python='<host-home>/.conda/envs/CVS-RFFI/bin/python'
environment='OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1'
argument=''
if action in ('latency','projection'):
    gpu=int(args[0])
    assert 0<=gpu<=7
    environment+=f' CUDA_VISIBLE_DEVICES={gpu}'
    if action=='projection':
        argument=' predict'
source={'audit':'audit_native_source.py','latency':'time_native_source.py',
        'projection':'native_w24_projection.py','projection-score':'score_projection.py'}
payload=(folder/source[action]).read_bytes()
if action=='projection-score':
    from base64 import b64encode
    blind=(folder/'projection-predictions.json').read_bytes()
    payload=b'FROZEN_INPUT='+repr(b64encode(blind)).encode()+b'\n'+payload
out=subprocess.check_output(['ssh','-F',str(cwd/'tools/n607_ssh_config'),'-o','BatchMode=yes','N607',
                            f'cd {project} && {environment} {python} - {run}{argument}'],
                            input=payload)
out=json.loads(out.decode().strip().splitlines()[-1])
output={'audit':'source-summary.json','latency':'b1-source.json',
        'projection':'projection-predictions.json','projection-score':'projection-scores.json'}[action]
with (folder/output).open('x',encoding='utf-8') as file:
    json.dump(out,file,indent=2)
if action=='audit':
    print(json.dumps({k:out[k] for k in ('state','proof','intervals')}))
elif action=='projection':
    print(json.dumps({'total':out['n_packets'],'views':list(out['predictions']),'input':out['view_input_stats']}))
else:
    print(json.dumps(out))
