from pathlib import Path

local = Path(__file__).resolve().parent
template = local.parent/'20261128-phase1-lora-wisig-preamble-noise-s2026113147-r01'/'diagnose_noise.py'
text = template.read_text(encoding='utf-8').replace('20261128-phase1-lora-wisig-preamble-noise-s2026113147-r01','20261128-phase1-lora-wisig-closure-detail-s2026113167-r01').replace('screen.PREAMBLE_NOISE_MODES','screen.CLOSURE_MODES')
text = text[:text.index('from experiments.pamf_lora_main.preamble_noise import')]
tail = '''from experiments.pamf_lora_main.phase_closure import phase_closure_loss
from experiments.pamf_lora_main.received_quality import clean_geometry_weight

def aligned_nmse(signal, clean):
    signal = signal/capture_scale(signal)
    cross = (clean*signal.conj()).mean(-1,keepdim=True)
    rotation = torch.polar(torch.ones_like(cross.real),cross.angle())
    return (signal*rotation-clean).abs().square().mean(-1)

per_packet_closure = torch.vmap(lambda y,x: phase_closure_loss(y[None],x[None]))
models = frozen(rt,dataset,'cpu')
report = {}
with torch.no_grad():
    clean = packets('clean')
    for view in screen.SCREEN_VIEWS:
        wave = clean if view == 'clean' else packets(view)
        report[view] = dict(raw_closure=describe([per_packet_closure(wave,clean)]))
        for name,(model,cut) in zip(screen.CLOSURE_MODES[3:],models,strict=True):
            gate = clean_geometry_weight(wave,cut)
            closure, edit, error = [], [], []
            for raw, reference in zip(wave.split(8),clean.split(8),strict=True):
                output = model(raw,clean_cut=cut)
                scale = capture_scale(raw).flatten()
                closure.append(per_packet_closure(output,reference))
                edit.append((output-raw).abs().square().mean(-1).sqrt()/scale)
                error.append(aligned_nmse(output,reference/capture_scale(reference)))
            report[view][name] = dict(activated=int((gate>0).sum()), fully_activated=int((gate==1).sum()),
                                      closure=describe(closure), edit_rms=describe(edit),
                                      aligned_nmse=describe(error))
print(json.dumps(dict(dataset=dataset,n=160,F_reads=0,TX_reads=0,targets=0,closure_diagnostics=report),indent=2))
'''
(local/'diagnose_closure.py').write_text(text+tail,encoding='utf-8')
runner = (local.parent/'20261128-phase1-lora-wisig-preamble-noise-s2026113147-r01'/'run_cpu.py').read_text(encoding='utf-8').replace("data['noise_diagnostics']", "data['closure_diagnostics']")
(local/'run_cpu.py').write_text(runner,encoding='utf-8')
