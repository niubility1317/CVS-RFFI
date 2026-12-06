
from pathlib import Path
from time import monotonic
from datetime import datetime,timezone
import json
import numpy as np
import torch
import sys
root=Path('project:/local_artifacts/20261202-phase1-unified-r17-relative-map-4800-formal-s2026122941-r02/clean-hard-gate-replay/portable-frozen-blind')
release=root/'archived-release'
sys.path.insert(0,str(release))
from experiments.pamf_restoration.models import pair
from experiments.pamf_unrolled_restore import wisig_dura_estimated,wisig_dura_stress_fit
package=release/'experiments'/'pamf_unrolled_restore'

for path in (wisig_dura_estimated.__file__,wisig_dura_stress_fit.__file__):
    if not Path(path).resolve().is_relative_to(package.resolve()):
        raise ValueError('The original fixed Blind implementation must bind from the historical archive')
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
model,_=wisig_dura_estimated.frozen_fit(root,'blind')
source=torch.load(Path('project:/local_artifacts/20261202-phase1-unified-r17-observed-residual-s2026122901-r01/portable-source/wisig/legal-source-pairs.pt'),map_location='cpu',weights_only=True)
example={}
for view in ('clean','left','right'):
    iq=pair(source[view][:24].contiguous()).to(device='cuda:0',dtype=torch.float32)
    if iq.shape!=(24,2,256):
        raise ValueError('Expected the original native source IQ interface')
    example[view]=iq
def restore(raw):
    recovered,active=wisig_dura_stress_fit.restore(model,None,raw,None,force=True)
    if (recovered.dtype!=torch.float32 or recovered.shape!=raw.shape or not bool(active.all()) or
            not bool(recovered.isfinite().all())):
        raise ValueError('Archived Blind must emit active finite 2-by-256 real I/Q')
    return recovered
checks={}
with torch.inference_mode():
    for view,x in example.items():
        y=restore(x)
        repeated=restore(x)
        torch.testing.assert_close(y,repeated,rtol=0,atol=0)
        individual=restore(x[5:7])
        torch.testing.assert_close(y[5:7],individual,rtol=0,atol=5.e-6)
        ratio=((y-x).square().mean((1,2))/x.square().mean((1,2)).clamp_min(1.e-10)).sqrt()
        checks[view]=dict(rows=len(x),native_shape=list(y.shape),dtype=str(y.dtype),
                          median_relative_iq_change=float(ratio.median()),all_24_finite=True,
                          repeated_batch_exact=True,standalone_matches_batch=True)
    data=example['clean'][:1]
    for _ in range(4):restore(data)
    timing=[]
    for _ in range(15):
        torch.cuda.synchronize()
        t=monotonic()
        restore(data)
        torch.cuda.synchronize()
        timing.append(1e3*(monotonic()-t))
out=dict(status='VERIFIED_REAL_SOURCE_BLIND_SMOKE',scope='guarded branch waveform only',
    t_utc=datetime.now(timezone.utc).isoformat(),device=torch.cuda.get_device_name(),source_inputs=checks,
    b1_median_ms=float(np.median(timing)),b1_p95_ms=float(np.quantile(timing,.95)),target_reads=0,
    classifier_used=False,parameters=sum(x.numel() for x in model.parameters()))
with (root/'actual-source-native-smoke.json').open('x',encoding='utf8') as stream:
    json.dump(out,stream,indent=2)
print(json.dumps(out))
