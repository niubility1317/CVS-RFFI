import subprocess
import sys

registry = 'project:/tools/experiment_registry.py'
entries = [
    ('20261205-phase1-lora-drift-raw-balanced-pl-s2026092702-r06', 'RUNNING', 'project:/local_artifacts/20261205-phase1-lora-drift-raw-balanced-pl-s2026092702-r06/release/submit.json', 'Verified N607 controller 3331915, train 3332619 GPU3, source smoke PASS, scorer 34908.'),
    ('20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02', 'ANALYZED', 'project:/local_artifacts/20261205-phase1-lora-sdg8192-b32-pl-s2026092702-r02/readout/scores-sdg-2026092702.json', 'Frozen 30000 predictions independently scored; source L/V and accepted PL documented in report.'),
    ('20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03', 'ANALYZED', 'project:/local_artifacts/20261205-phase1-lora-sdg8192-balanced-pl-s2026092702-r03/readout/scores-sdg-2026092702.json', 'Frozen 30000 predictions independently scored; source L/V and accepted PL documented in report.'),
]
for run, status, evidence, note in entries:
    subprocess.run([sys.executable, registry, 'record', run, '--status', status,
                    '--evidence', evidence, '--note', note], cwd='project:',
                   check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    print('RECORDED', run, status, flush=True)
