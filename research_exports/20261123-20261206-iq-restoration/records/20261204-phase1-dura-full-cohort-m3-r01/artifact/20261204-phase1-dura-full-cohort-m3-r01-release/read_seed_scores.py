import json
from pathlib import Path
from statistics import mean

root = Path(__file__).parent
for seed in (1, 2):
    data = json.loads((root / f'seed{seed:02}-scores.json').read_text(encoding='utf-8'))
    assert data['truth_last'] and data['target_feedback_forbidden']
    for route in ('raw', 'coarse', 'one_stage', 'trained_single', 'DURA-LU'):
        rows = [r for r in data['results'] if r['test'] == 'cross_rx'
                and r['readout'] == route and r['dimension'] == 'overall']
        assert len(rows) == 7 and all(r['count'] == 126000 for r in rows)
        clean = next(r['accuracy'] * 100 for r in rows if r['view'] == 'clean')
        low = next(r['accuracy'] * 100 for r in rows if r['view'] == 'practical_low_urban')
        practical = mean(r['accuracy'] * 100 for r in rows if r['view'] != 'clean')
        print(f'{seed:02} {route} {clean:.4f} {practical:.4f} {low:.4f}')
