import csv
from pathlib import Path

path = Path(__file__).with_name('groups.csv')
with path.open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
for dataset, control in (('lora', 'real_gain'), ('wisig', 'dura_v1')):
    for view in ('six_scene', 'practical_low_urban', 'clean'):
        for dimension in ('by_transmitter', 'by_receiver'):
            selected = [r for r in rows if r['dataset'] == dataset and r['subset'] == 'all_registered'
                        and r['control'] == control and r['view'] == view and r['dimension'] == dimension]
            worst = min(selected, key=lambda r: float(r['difference_pp']))
            print(dataset, view, dimension, worst['group'], worst['physical_packets'],
                  worst['repaired'], worst['harmed'], worst['difference_pp'])
