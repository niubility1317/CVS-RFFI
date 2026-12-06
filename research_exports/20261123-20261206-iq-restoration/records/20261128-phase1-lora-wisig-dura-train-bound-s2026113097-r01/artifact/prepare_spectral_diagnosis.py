from pathlib import Path

root=Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-train-bound-s2026113097-r01')
template=(root/'diagnose_anchor.py').read_text(encoding='utf-8')
body=template[:template.index('stats={}')]
body+="""
storage={name:{'weak_relative_rms':[],'strong_relative_rms':[],'weak_edit_energy_share':[]} for name in modes[3:]}
with torch.no_grad():
    for raw in iq('practical_low_urban').split(4):
        scale=capture_scale(raw) if dataset=='lora' else 1.
        received,real_gain=stage_input(raw,scale)
        incoming=pair(received)
        context=dura.estimate_context(incoming)
        anchor=real_gain if dataset=='lora' else complex_iq(dura.stage_outputs(incoming,context)[0][-1])
        weight=variance_weight(received,context[2],curve)
        effective=received+weight[:,None]*(anchor-received)
        spectrum=torch.fft.fft(effective.unflatten(-1,(8,-1)),norm='ortho').flatten(1)
        power=spectrum.abs().square()
        weak=power <= power.median(-1,keepdim=True).values
        for name,gate in zip(modes[3:],stage,strict=True):
            proposed=gate(incoming,real_gain,context,dura.prior,reference=anchor)[-1]
            output=project_reference_increment(received,anchor,proposed,context[2],curve)
            delta=torch.fft.fft((output-effective).unflatten(-1,(8,-1)),norm='ortho').flatten(1)
            edit=delta.abs().square()
            for label,mask in (('weak_relative_rms',weak),('strong_relative_rms',~weak)):
                e=(edit*mask).sum(-1)
                p=(power*mask).sum(-1).clamp_min(1e-12)
                storage[name][label].extend((e/p).sqrt().tolist())
            storage[name]['weak_edit_energy_share'].extend(((edit*weak).sum(-1)/edit.sum(-1).clamp_min(1e-12)).tolist())
out={name:{key:float(np.median(values)) for key,values in row.items()} for name,row in storage.items()}
print(json.dumps(dict(dataset=dataset,source_V_n=24,source_truth_reads=0,F_reads=0,target_reads=0,
                      scope='Frozen source low-urban first 24 physical IDs; per-packet lower-half FFT-bin power split',
                      medians=out),indent=2))
"""
(root/'diagnose_spectral_edits.py').write_text(body,encoding='utf-8')
