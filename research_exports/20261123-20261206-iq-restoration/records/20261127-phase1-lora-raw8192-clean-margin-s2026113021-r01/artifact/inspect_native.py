import json
from pathlib import Path
import subprocess
import sys

cwd=Path('project:')
run, action, *args=sys.argv[1:]
names={'20261127-phase1-lora-raw8192-r02-r07-r17-s2026113009-r01',
       '20261127-phase1-lora-raw8192-clean-margin-s2026113021-r01'}
assert run in names and action in ('audit','latency','readout','geometry')
folder=cwd/'local_artifacts'/run
project='n607-project:'
python='<host-home>/.conda/envs/CVS-RFFI/bin/python'
environment='OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1'
if action in ('latency','readout','geometry'):
    gpu=int(args[0])
    assert 0<=gpu<=7
    environment+=f' CUDA_VISIBLE_DEVICES={gpu}'
source={'audit':'audit_native_source.py','latency':'time_native_source.py','readout':'measure_native_readout.py','geometry':'heldout_geometry.py'}
payload=(folder/source[action]).read_bytes()
out=subprocess.check_output(['ssh','-F',str(cwd/'tools/n607_ssh_config'),'-o','BatchMode=yes','N607',
                            f'cd {project} && {environment} {python} - {run}'],
                            input=payload)
out=json.loads(out.decode().strip().splitlines()[-1])
output={'audit':'source-summary.json','latency':'b1-source.json','readout':'readout-source.json','geometry':'heldout-geometry-source.json'}[action]
with (folder/output).open('x',encoding='utf-8') as file:
    json.dump(out,file,indent=2)
if action=='audit':
    print(json.dumps({k:out[k] for k in ('state','proof','intervals')}))
elif action=='geometry':
    print(json.dumps(dict(n_packets=out['n_packets'],low_urban=out['views']['practical_low_urban'])))
else:
    print(json.dumps(out))
