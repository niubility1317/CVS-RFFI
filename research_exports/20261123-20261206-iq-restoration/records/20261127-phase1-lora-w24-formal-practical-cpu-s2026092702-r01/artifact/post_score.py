import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

run = '20261127-phase1-lora-w24-formal-practical-cpu-s2026092702-r01'
fit_run = '20261127-phase1-lora-w24-native-practical-supervision-s2026112991-r02'
repo = Path.cwd()
artifacts = Path('project:/local_artifacts')
reports = repo/'automation_reports'/'CV-SincNet'/fit_run
own = artifacts/run
formal = own/'formal-independent'
baseline = artifacts/'20261127-phase1-lora-w24-formal-native-center-s2026092702-r01'/'formal-independent'
dataset = Path('G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
marker = formal/'scores'/'scores.json'
end = monotonic()+48*60*60
while monotonic()<end:
    if marker.exists():
        try:
            proof = json.loads(marker.read_text(encoding='utf-8'))
        except ValueError:
            sleep(5)
            continue
        if proof['status'] != 'ANALYZED' or not proof['truth_last']:
            raise RuntimeError('Expected the closed independent formal score')
        break
    sleep(60)
else:
    raise TimeoutError('Waiting for LoRa independent Full score')
subprocess.run([sys.executable,'-X','utf8',str(reports/'compare_full.py'),
                '--repo',str(repo),'--formal',str(formal),'--baseline',str(baseline),'--dataset',str(dataset),
                '--output',str(own/'matched-audit.json')],check=True)
parity = {}
for shard in sorted((formal/'predictions').iterdir()):
    data = json.loads((shard/'cpu-direct-parity.json').read_text(encoding='utf-8'))
    if parity.keys() & data.keys():
        raise ValueError('CPU parity counts repeated across prediction shards')
    parity.update(data)
if len(parity) != 105:
    raise ValueError('Expected all 15 x 7 CPU direct parity counts')
with (own/'cpu-direct-parity.json').open('x', encoding='utf-8') as out:
    json.dump(dict(original_gpu_vs_cpu_disagreements=sum(parity.values()), n=210000, per_scene_receiver=parity),out,indent=2)
print(own/'matched-audit.json', own/'cpu-direct-parity.json',flush=True)

