import json
from pathlib import Path
import subprocess
import sys

cwd=Path('project:')
run, action, *args=sys.argv[1:]
names={'20261127-phase1-lora-raw8192-r02-r07-r17-s2026113009-r01',
       '20261127-phase1-lora-raw8192-local-reliability-s2026113015-r01'}
assert run in names and action in ('audit','latency','readout','cue','cue-score')
folder=cwd/'local_artifacts'/run
project='n607-project:'
python='<host-home>/.conda/envs/CVS-RFFI/bin/python'
environment='OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1'
argument=''
if action in ('latency','readout','cue'):
    gpu=int(args[0])
    assert 0<=gpu<=7
    environment+=f' CUDA_VISIBLE_DEVICES={gpu}'
    if action=='projection':
        argument=' predict'
source={'audit':'audit_native_source.py','latency':'time_native_source.py','readout':'measure_native_readout.py','cue':'local_cue_diagnostic.py','cue-score':'score_cue.py'}
payload=(folder/source[action]).read_bytes()
if action=='cue-score':
    from base64 import b64encode
    blind=(folder/'cue-predictions.json').read_bytes()
    payload=b'FROZEN_INPUT='+repr(b64encode(blind)).encode()+b'\n'+payload
out=subprocess.check_output(['ssh','-F',str(cwd/'tools/n607_ssh_config'),'-o','BatchMode=yes','N607',
                            f'cd {project} && {environment} {python} - {run}{argument}'],
                            input=payload)
out=json.loads(out.decode().strip().splitlines()[-1])
output={'audit':'source-summary.json','latency':'b1-source.json','readout':'readout-source.json','cue':'cue-predictions.json','cue-score':'cue-scores.json'}[action]
with (folder/output).open('x',encoding='utf-8') as file:
    json.dump(out,file,indent=2)
if action=='audit':
    print(json.dumps({k:out[k] for k in ('state','proof','intervals')}))
elif action=='cue':
    print(json.dumps({'total':out['n_packets'],'views':list(out['predictions']),'input':out['view_input_stats']}))
else:
    print(json.dumps(out))
