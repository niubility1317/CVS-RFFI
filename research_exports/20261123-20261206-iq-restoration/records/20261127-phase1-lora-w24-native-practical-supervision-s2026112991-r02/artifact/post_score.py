from pathlib import Path
import json
import subprocess
import sys
from time import monotonic, sleep

run = '20261127-phase1-lora-w24-native-practical-supervision-s2026112991-r02'
repo = Path.cwd()
reports = repo/'automation_reports'/'CV-SincNet'/run
artifacts = Path('project:/local_artifacts')
own = artifacts/run
formal = own/'formal-independent'
baseline = artifacts/'20261127-phase1-lora-w24-formal-native-center-s2026092702-r01'/'formal-independent'
dataset = Path('G:/SAVE/数据集/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
marker = formal/'scores'/'scores.json'
end = monotonic()+12*60*60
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
print(own/'matched-audit.json',flush=True)
subprocess.run([sys.executable,'-X','utf8',str(own/'collect_source.py')],check=True)
with (own/'source-audit.json').open('x', encoding='utf-8') as out:
    subprocess.run([sys.executable,'-X','utf8',str(reports/'audit_source.py'), '--root',str(own/'frozen-source'),
                    '--source',str(own/'source-metadata')],stdout=out,check=True)
print(own/'source-audit.json',flush=True)

