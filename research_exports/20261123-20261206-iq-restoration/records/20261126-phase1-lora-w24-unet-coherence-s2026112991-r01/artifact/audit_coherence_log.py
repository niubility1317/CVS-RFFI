"""Read predefined fit-log points and measure observed output-gradient conflicts."""
import json
from pathlib import Path
import statistics

root = Path.cwd()/'runs'/'20261126-phase1-lora-w24-unet-coherence-s2026112991-r01'
arms = ('unet_coherence_control', 'unet_coherence_projected')
out = {}
for arm in arms:
    events, held = {}, {}
    with (root/f'{arm}-fit.log').open(encoding='utf-8') as log:
        for line in log:
            marker, _, rest = line.partition(' ')
            if marker not in ('CHANNEL_BLIND_FIT','CHANNEL_BLIND_HELD'):
                continue
            step, *numbers = rest.split()
            values = list(map(float,numbers))
            if len(values) != 11:
                raise ValueError('Unexpected objective reporting dimensions')
            (events if marker=='CHANNEL_BLIND_FIT' else held)[int(step)]=values
    conflicts=[v[10] for v in events.values()]
    out[arm]=dict(report_steps=len(events), joint_conflict_fraction=statistics.mean(conflicts),
                  peak_conflict_fraction=max(conflicts), nonzero_conflict_steps=sum(x>0 for x in conflicts),
                  held={str(k):{'neighbor_frequency':v[8],'adjacent_chirp':v[9],'weak_transfer':v[5]} for k,v in held.items()})
print(json.dumps(out,indent=2))
