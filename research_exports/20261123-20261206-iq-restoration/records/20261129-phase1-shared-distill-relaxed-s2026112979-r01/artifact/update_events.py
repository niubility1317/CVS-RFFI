import importlib.util
from pathlib import Path

root = Path('project:')
spec = importlib.util.spec_from_file_location('experiment_registry', root/'tools/experiment_registry.py')
registry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registry)
items = [
    ('20261129-phase1-shared-distill-relaxed-s2026112979-r01', 'RUNNING', 'N607:runs/20261129-phase1-shared-distill-relaxed-s2026112979-r01/lora-worker.log', 'LoRa real source teacher smoke passed; WiSig original row failed before training and has an independent technical replacement.', 'lora'),
    ('20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02', 'RUNNING', 'N607:runs/20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02/wisig-worker.log', 'Replacement real fixed DURA source teacher smoke passed; fixed budget and seed unchanged.', None),
    ('20261129-phase1-shared-distill-relaxed-formal-s2026112979-r01', 'RUNNING', 'N607:runs/20261129-phase1-shared-distill-relaxed-formal-s2026112979-r01/state.json', 'Formal dispatcher running and waiting for both fixed source weights.', None),
    ('20261129-phase1-shared-distill-relaxed-formal-score-s2026112979-r01', 'RUNNING', 'N607:runs/20261129-phase1-shared-distill-relaxed-formal-score-s2026112979-r01/state.json', 'Remote WiSig and local LoRa CPU watchers wait for both complete prediction matrices.', None),
    ('20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01', 'ANALYZED', str(root/'local_artifacts/20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01/analysis/report.md'), 'Both datasets independently scored; both underperform matched controls.', None),
    ('20261129-phase1-shared-scratch-formal-score-s2026112963-r01', 'ANALYZED', str(root/'local_artifacts/20261129-phase1-shared-scratch-formal-score-s2026112963-r01/analysis/report.md'), 'Both datasets independently scored; both underperform matched controls.', None),
    ('20261129-phase1-shared-jointfailure-formal-score-s2026112957-r01', 'ANALYZED', str(root/'local_artifacts/20261129-phase1-shared-jointfailure-formal-score-s2026112957-r01/analysis/report.md'), 'Both datasets independently scored; LoRa permission for E104 with registered practical source views remains unresolved and is marked diagnostic.', None),
]
for run, status, evidence, note, row in items:
    registry.event(root, run, status, [evidence], note, row)
print('RECORDED', len(items))
