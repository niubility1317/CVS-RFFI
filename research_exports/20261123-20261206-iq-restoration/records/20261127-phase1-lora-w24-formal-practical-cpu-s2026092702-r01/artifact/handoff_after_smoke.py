import json
from pathlib import Path
import shlex
import subprocess
from time import monotonic, sleep

base=Path('project:/local_artifacts')
old='20261127-phase1-lora-w24-native-practical-supervision-s2026112991-r02'
new='20261127-phase1-lora-w24-formal-practical-cpu-s2026092702-r01'
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
old_submit,new_submit=(read(base/k/'release/submit.json') for k in (old,new))
conn=['ssh','-F','project:/tools/n607_ssh_config','-T','-o','BatchMode=yes','-o','ConnectTimeout=8','N607']
worker=r"""
import json, os, signal, time
from pathlib import Path
import sys

fit, new, archive, pid = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
read=lambda p:json.loads(p.read_text())
exited=lambda p:not (Path('/proc')/str(p)).exists() or (Path('/proc')/str(p)/'stat').read_text().split(') ')[1][0]=='Z'
proc=Path('/proc')/str(pid)
try:
    smoke=read(new/'smoke.json')
    if smoke['status']!='PASS' or smoke['target_reads']!=0:
        raise ValueError('CPU smoke did not establish handoff')
    for arm in ('practical_matched_dose','practical_exact_additive'):
        owner=fit/arm
        model=owner/f'w24_{arm}-model.pt'
        proof=read(owner/f'w24_{arm}-complete.json')
        if proof['steps']!=24000 or proof['legal_source_practical_traces'] is not True or model.stat().st_size<=0:
            raise ValueError('Both terminal source weights must exist')
except FileNotFoundError:
    sys.exit(22)
if exited(pid):
    print('VERIFIED_OLD_CONTINUATION_ALREADY_EXITED')
    sys.exit()
cmdline=proc/'cmdline'
expected=str(archive/'runtime.json').encode()
if (proc/'cwd').resolve()!=archive or expected not in cmdline.read_bytes().split(b'\0'):
    raise RuntimeError('Unrecognized original LoRa controller, no process changed')
os.kill(pid,signal.SIGSTOP)
try:
    state=read(fit/'state.json')
    if state['status'] not in ('SOURCE_FROZEN','RUNNING','SOURCE_SCORED'):
        if state['status'] in ('SOURCE_TRAINING','WAIT_GPU_TRAINING'):
            sys.exit(22)
        raise RuntimeError(f'Unexpected old controller phase {state}')
    for child in (proc/'task'/str(pid)/'children').read_text().split():
        leaf=Path('/proc')/child
        try:
            argv=(leaf/'cmdline').read_bytes().split(b'\0')
            name=(leaf/'comm').read_text().strip()
        except FileNotFoundError:
            continue
        if name=='nvidia-smi':
            continue
        is_source=(b'predict-source' in argv or b'score-source' in argv)
        if not is_source or expected not in argv:
            raise RuntimeError(f'Unexpected live child {child}; no process terminated')
    os.kill(pid,signal.SIGTERM)
finally:
    if not exited(pid):
        os.kill(pid,signal.SIGCONT)
for i in range(20):
    if exited(pid):
        break
    time.sleep(.1)
else:
    raise RuntimeError('Original LoRa controller still active')
print('VERIFIED_OLD_GPU_CONTINUATION_STOPPED_AFTER_NEW_CPU_SMOKE')
"""
argv=[old_submit['run_root'],new_submit['run_root'],old_submit['cwd'],str(old_submit['pid'])]
command='python3 - '+shlex.join(argv)
deadline=monotonic()+4*60*60
while monotonic()<deadline:
    p=subprocess.run([*conn,command],input=worker.encode('utf-8'),capture_output=True,timeout=20)
    if p.returncode==22 or p.returncode==255:
        sleep(15)
        continue
    print(p.stdout.decode(errors='replace'),end='',flush=True)
    if p.returncode!=0:
        raise RuntimeError(p.stderr.decode(errors='replace'))
    break
else:
    raise TimeoutError('No CPU smoke closure during handoff window')

