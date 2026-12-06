import json
from pathlib import Path
import subprocess
from time import monotonic, sleep

local = Path('project:/local_artifacts/20261127-phase1-wisig-practical-known-noise-full-s2026112795-r03')
out = local/'formal-independent'
config = Path('project:/tools/n607_ssh_config')
flags = ['-F', str(config), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12']
connection = ['ssh', *flags, '-T', 'N607']
submit = json.loads((local/'release/submit.json').read_text(encoding='utf-8-sig'))
remote = submit['run_root']
deadline = monotonic() + 15*60*60
last = None
while monotonic() < deadline:
    try:
        response = subprocess.run([*connection, 'cat', remote+'/state.json'], timeout=30,
                                  capture_output=True, check=True)
        state = json.loads(response.stdout)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
        sleep(60)
        continue
    if state != last:
        print(state, flush=True)
        last = state
    if state['status'] == 'FAILED':
        raise RuntimeError(state)
    if state['status'] == 'ANALYZED':
        break
    sleep(60)
else:
    raise TimeoutError('Waiting for independent WiSig Full scorer')
files = ['state.json','scores.json','smoke.json','source-bank/complete.json',
         'direction_only.pt','exact_denoise.pt','direction_only-complete.json','exact_denoise-complete.json',
         'logs/fit-direction_only.log','logs/fit-exact_denoise.log','logs/score-independent.log']
for split in ('cross_rx','cross_both'):
    files.extend(f'predictions/{split}/{item}' for item in ('decisions.npz','complete.json'))
bank_run = '20261127-phase1-wisig-practical-known-noise-full-s2026112795-r01'
for name in files:
    dest = out/name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        continue
    tmp = dest.with_suffix(dest.suffix+'.partial')
    runs = remote.rsplit('/',1)[0]
    source_root = runs+'/'+bank_run if name == 'source-bank/complete.json' else remote
    if '-complete.json' in name or name.endswith('.pt') or name.startswith('logs/fit-'):
        source_root = runs+'/20261127-phase1-wisig-practical-known-noise-full-s2026112795-r02'
    subprocess.run(['scp','-q',*flags,f'N607:{source_root}/{name}',str(tmp)],check=True,timeout=60)
    tmp.replace(dest)
score = json.loads((out/'scores.json').read_text(encoding='utf-8'))
if score['status'] != 'TARGET_SCORED' or score['truth_last'] is not True or score['route'] != 'full':
    raise ValueError('Independent Full score did not close')
for name, metrics in score['results']['combined']['metrics'].items():
    for numerator, denominator in [('clean_correct','clean_count'),('practical_correct','practical_count'),('low_urban_correct','low_urban_count')]:
        if metrics[denominator] not in (504000,3024000):
            raise ValueError('Unexpected combined count')
        print(name, numerator, metrics[numerator], metrics[denominator], flush=True)
print(out, flush=True)

