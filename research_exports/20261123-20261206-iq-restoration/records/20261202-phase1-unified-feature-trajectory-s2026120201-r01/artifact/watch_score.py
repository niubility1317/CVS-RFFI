import json
from pathlib import Path
import os
import subprocess
import sys
import time

root=Path(__file__).resolve().parent
spec=json.loads((root/'registration-spec.json').read_text(encoding='utf-8'))
run=spec['run_id']
remote=spec['execution']['remote_run_root']
flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
ssh=['ssh','-F','project:/tools/n607_ssh_config','-o','BatchMode=yes','-o','ConnectTimeout=8','N607','cat',remote+'/state.json']
fails=0
while True:
    p=subprocess.run(ssh,capture_output=True,encoding='utf-8',timeout=30,creationflags=flags)
    try:
        if p.returncode:
            raise OSError(p.stderr.strip())
        state=json.loads(p.stdout)
        assert state.get('run_id')==run and state.get('target_truth_read') is False
        fails=0
    except (OSError,ValueError,AssertionError) as error:
        fails+=1
        print(f'Prediction-state read failed ({fails}): {error}',flush=True)
        if fails>=5:
            raise
        time.sleep(45)
        continue
    if state['status']=='FAILED':
        raise RuntimeError(state.get('error','Formal target prediction failed'))
    if state['status']=='ALL_SCREEN_PREDICTIONS_FROZEN':
        break
    time.sleep(45)
print('Both blind matrices frozen',flush=True)
subprocess.run([sys.executable,str(root/'monitor.py')],check=True,timeout=45,creationflags=flags,stdout=subprocess.DEVNULL)
subprocess.run([sys.executable,'-u',str(root/'score_now.py')],check=True,timeout=500,creationflags=flags)
