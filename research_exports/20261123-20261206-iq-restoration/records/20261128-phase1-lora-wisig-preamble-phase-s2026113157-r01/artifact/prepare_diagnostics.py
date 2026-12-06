from pathlib import Path

local = Path(__file__).resolve().parent
template = local.parent/'20261128-phase1-lora-wisig-preamble-noise-s2026113147-r01'/'diagnose_noise.py'
code = template.read_text(encoding='utf-8').replace('20261128-phase1-lora-wisig-preamble-noise-s2026113147-r01','20261128-phase1-lora-wisig-preamble-phase-s2026113157-r01').replace('screen.PREAMBLE_NOISE_MODES','screen.PHASE_AUDIT_MODES')
code = code[:code.index('from experiments.pamf_lora_main.preamble_noise import')]
code += '''from experiments.pamf_lora_main.preamble_phase import diagnostic_reference, paired_curvature, receive_curvature, restore_received
from experiments.pamf_lora_main.received_quality import clean_geometry_weight

def change(a,b):
    return (a-b).abs().square().mean(-1).sqrt()/capture_scale(b).flatten()

gate_rt = dict(rt,run_root=rt['phase_audit_from'],observed_anchor=True,preamble_noise=True)
_, calibration = frozen(gate_rt,dataset,'cpu')[0]
measurements = {}
with torch.no_grad():
    clean = packets('clean')
    for view in screen.SCREEN_VIEWS:
        wave = clean if view == 'clean' else packets(view)
        slope, confidence = receive_curvature(wave)
        paired = paired_curvature(wave,clean)
        weight = clean_geometry_weight(wave,calibration)
        direct = restore_received(wave,calibration)
        reference = diagnostic_reference(wave,clean,calibration)
        observed = change(direct,wave)
        isolated = change(reference,wave)
        agreement = ((slope.sign()==paired.sign()) & (weight>0)).sum()
        measurements[view] = dict(gate_active=int((weight>0).sum()), curvature_sign_agree=int(agreement),
                                  confidence=describe([confidence]), receive_curve=describe([slope.abs()]),
                                  reference_curve=describe([paired.abs()]),
                                  observable_edit=describe([observed]), reference_edit=describe([isolated]))
print(json.dumps(dict(dataset=dataset,n=160,targets=0,TX_reads=0,F_reads=0,phase_diagnostics=measurements),indent=2))
'''
(local/'diagnose_phase.py').write_text(code,encoding='utf-8')
runner = (local.parent/'20261128-phase1-lora-wisig-preamble-noise-s2026113147-r01'/'run_cpu.py').read_text(encoding='utf-8').replace("data['noise_diagnostics']","data['phase_diagnostics']")
(local/'run_cpu.py').write_text(runner,encoding='utf-8')
