from pathlib import Path

prior=Path('project:/local_artifacts/20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01/diagnose_gates.py').read_text(encoding='utf-8')
old='20261128-phase1-lora-wisig-gain-dura-stages-s2026113067-r01'
body=prior.replace(old,'20261128-phase1-lora-wisig-gain-dura-paired-detail-s2026113071-r01').replace('modes = screen.STAGE_MODES','modes = screen.PAIRED_MODES')
body=body[:body.index('gate_summary =')]
body+="""
rng=torch.Generator().manual_seed(2026113172)
metrics={name:{'waveform':[], 'paired_detail':[]} for name in modes[3:]}
with torch.no_grad():
    for raw in iq('clean').split(4):
        scale = capture_scale(raw)
        observations=[]
        for _ in range(2):
            clean, distorted=fitted.source_training_pair(raw,rng)
            if dataset=='lora':
                prior=gain(distorted*scale)/scale
            else:
                clean, distorted=clean*scale, distorted*scale
                prior=gain(distorted)[-1]
            received=pair(distorted)
            observations.append((received,prior,dura.estimate_context(received),clean))
        for name, gate in zip(modes[3:],stage,strict=True):
            outputs=[gate(y,g,context,dura.prior) for y,g,context,_ in observations]
            waveform=.5*sum(fitted.phase_sensitive_loss(z,v[-1]) for z,v in zip(outputs,observations,strict=True))
            detail=fitted.paired_detail_loss(outputs[0][-1],outputs[1][-1],raw)
            metrics[name]['waveform'].append(float(waveform))
            metrics[name]['paired_detail'].append(float(detail))
result={name:{metric:float(np.mean(values)) for metric,values in metrics[name].items()} for name in metrics}
print(json.dumps(dict(dataset=dataset, source_V_n=24, seed=2026113172, target_reads=0, F_reads=0,
                      TX_reads=0, scope='Same twenty-four frozen source panel clean IQ, two new generic disturbances',
                      metrics=result), indent=2))
"""
Path('project:/local_artifacts/20261128-phase1-lora-wisig-gain-dura-paired-detail-s2026113071-r01/diagnose_paired_detail.py').write_text(body,encoding='utf-8')
