"""Avoid placing this research task's concurrent workers on the same GPU."""
from pathlib import Path

from experiments.cric_dura_comparison.io import read

OWN_RUNS = (
    '20261128-phase1-lora-phase-rank-s2026114649-r01',
    '20261129-phase1-lora-phasegain-formal-s2026114673-r01',
    '20261129-phase1-wisig-phasegain-formal-s2026114665-r01',
    '20261129-phase1-lora-best-retrain-s2026114689-r01',
    '20261129-phase1-wisig-best-retrain-s2026114697-r01',
    '20261129-phase1-lora-best-formal-s2026114705-r01',
    '20261129-phase1-wisig-best-formal-s2026114713-r01',
)


def occupied(project, current):
    result = set()
    for run in OWN_RUNS:
        if run == current:
            continue
        path = Path(project) / 'runs' / run / 'state.json'
        if not path.exists():
            continue
        state = read(path)
        if state.get('status') in ('FIT', 'PREDICT', 'RUNNING'):
            if state.get('gpu') is not None:
                result.add(int(state['gpu']))
            result.update(int(value) for value in state.get('gpus', []))
    return result
