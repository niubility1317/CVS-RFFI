import json
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
source, target = ("20261126-phase1-lora-w24-packet-unet-s2026112991-r01",
                  "20261126-phase1-lora-w24-packet-unet-fidelity-s2026112991-r01")
rows = [ROOT/'runs'/r/'full_native' for r in (source, target)]
marks = [json.loads((r/'source-predictions.json').read_bytes()) for r in rows]
scores = [json.loads((r/'source-scores.json').read_bytes()) for r in rows]
ids, views = (marks[0][key] for key in ('physical_ids', 'views'))
assert len(ids) == len(set(ids)) == 300
for mark, score in zip(marks, scores, strict=True):
    assert mark['physical_ids'] == ids and mark['views'] == views
    assert mark['status'] == 'PREDICTIONS_FROZEN' and not mark['target_reads'] and not mark['source_truth_reads']
    assert score['source_truth_last'] and not score['target_reads']
archives = [np.load(r/'predictions.npz', allow_pickle=False) for r in rows]
predictions = [{view: a[view] for view in views} for a in archives]
for name in ('direct', 'all_half', 'outer_parent_half'):
    i, j = (mark['modes'].index(name) for mark in marks)
    assert all(np.array_equal(predictions[0][v][i], predictions[1][v][j]) for v in views)
data = ROOT/'releases'/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'source'
with np.load(data/'V_metadata.npz', allow_pickle=False) as metadata:
    positions = {identity: i for i, identity in enumerate(metadata['ids'].tolist())}
    idx = [positions[identity] for identity in ids]
    truth, receiver = metadata['y'][idx], metadata['rx_i'][idx]
rng = np.random.default_rng(2026112559)
strata = [np.flatnonzero(receiver == group) for group in np.unique(receiver)]
bootstrap = np.concatenate([rng.choice(s, (2000, len(s)), replace=True) for s in strata], axis=1)
out = {}
for left, right in [('unet_standard_long_half','unet_packet_half'),
                    ('unet_complex_long_half','unet_packet_half'),
                    ('unet_standard_long_half','outer_parent_half')]:
    i, j = marks[1]['modes'].index(left), marks[0]['modes'].index(right)
    a = np.stack([predictions[1][v][i] == truth for v in views])
    b = np.stack([predictions[0][v][j] == truth for v in views])
    delta = a.astype(np.int8) - b
    slices = {**dict(zip(views,delta,strict=True)), 'six':delta[1:]}
    row = {}
    for key, diff in slices.items():
        per_packet = diff.reshape(-1, len(truth)).sum(0)
        ci = np.quantile(per_packet[bootstrap].sum(1), (.025, .975)).tolist()
        row[key] = dict(repaired=int((diff > 0).sum()), harmed=int((diff < 0).sum()), net=int(diff.sum()),
                        ci95=ci, by_receiver=[int(per_packet[s].sum()) for s in strata])
    out[f'{left}_versus_{right}'] = row
print(json.dumps(out, indent=2))
