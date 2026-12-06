"""Compare a frozen local PAMF model with its native boundary contribution removed."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
from experiments.pamf_lora_main import tri_clean95 as tri

artifact, output = map(Path, sys.argv[1:])
runtime = json.loads((artifact/'local_runtime.json').read_text(encoding='utf-8'))
if not runtime['scratch'] or not runtime['local_only'] or not runtime['nativeboundary_study']:
    raise ValueError('Unexpected model provenance')
activate(runtime)
numerical_policy()
torch.set_num_threads(4)
source = Path(runtime['source_root'])
contract = tri.source_contract(source)
checkpoint_dir = artifact/'local-r01/F/phase_nativeboundary'
frozen = json.loads((checkpoint_dir/'complete.json').read_text(encoding='utf-8'))
if (frozen['status'], frozen['seed'], frozen['frozen']['n']) != ('SOURCE_FROZEN', tri.SEED, 12000):
    raise ValueError('Unexpected freeze')
if any(frozen[k] for k in ('target_reads', 'U_truth_reads', 'satellite_batches')):
    raise ValueError('Unexpected training permission')
val, rx = tri.labels(source, contract, 'V')
iq = np.load(artifact/'local-r01/clean_cache/384-all8-nativeedges/V.npy',
             mmap_mode='r', allow_pickle=False)
if iq.shape != (12000, 8, 2, 408):
    raise ValueError('Unexpected source identity or input shape')

device = torch.device('cuda:0')
model = tri.clean_model(runtime, artifact, contract, tri.NATIVE_BOUNDARY_ROWS['phase_nativeboundary'], device)
model.load_state_dict(torch.load(checkpoint_dir/'best.pt', map_location=device, weights_only=True), strict=True)
model.eval()
comp = []
without = []
max_delta = 0.
with torch.no_grad():
    for j in range(0, len(iq), 64):
        a = torch.as_tensor(np.array(iq[j:j+64], copy=True), device=device)
        full_logits = model(a)[0]
        handle = model.native_boundary.register_forward_hook(lambda _, args, out: torch.zeros_like(out))
        try:
            ablated_logits = model(a)[0]
        finally:
            handle.remove()
        max_delta = max(max_delta, (full_logits - ablated_logits).abs().max().item())
        comp.append(full_logits.argmax(1).cpu().numpy())
        without.append(ablated_logits.argmax(1).cpu().numpy())

full = np.concatenate(comp)
ablated = np.concatenate(without)
a = full == val
b = ablated == val
def cohort(mask):
    return dict(n=int(mask.sum()), full=int((a&mask).sum()), ablated=int((b&mask).sum()),
                corrected=int((a&~b&mask).sum()), lost=int((~a&b&mask).sum()),
                changed=int(((full != ablated)&mask).sum()))
record = dict(status='VERIFIED' if int(a.sum())==frozen['frozen']['correct'] else 'CORRECT_COUNT_DIFFERS',
              provenance=dict(checkpoint=str(checkpoint_dir/'best.pt'), seed=tri.SEED, epoch=frozen['frozen']['epoch'],
                              recorded_full=frozen['frozen']['correct'], source_protocol=contract['protocol']),
              device=torch.cuda.get_device_name(0), target_reads=0, U_truth_reads=0,
              max_abs_logit_contribution=max_delta, overall=cohort(np.ones(len(val), dtype=bool)),
              by_rx={label:cohort(rx==i) for i,label in enumerate(tri.SOURCE)},
              by_tx={str(31+i):cohort(val==i) for i in range(10)})
np.savez(output/'source_decisions.npz', w12=full, w12_boundary_ablated=ablated)
(output/'source_ablation.json').write_text(json.dumps(record, indent=2)+chr(10), encoding='utf-8')
print(json.dumps(record['overall']), flush=True)
