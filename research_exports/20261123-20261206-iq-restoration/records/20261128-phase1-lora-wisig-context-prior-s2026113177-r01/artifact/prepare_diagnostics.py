from pathlib import Path

local = Path(__file__).resolve().parent
template = local.parent/'20261128-phase1-lora-wisig-closure-detail-s2026113167-r01'/'diagnose_closure.py'
text = template.read_text(encoding='utf-8').replace('20261128-phase1-lora-wisig-closure-detail-s2026113167-r01','20261128-phase1-lora-wisig-context-prior-s2026113177-r01').replace('screen.CLOSURE_MODES','screen.CONTEXT_MODES')
text = text[:text.index('from experiments.pamf_lora_main.phase_closure import')]
tail = '''from copy import deepcopy
from experiments.pamf_lora_main.received_quality import clean_geometry_weight

def aligned_nmse(signal, clean):
    signal = signal/capture_scale(signal)
    cross = (clean*signal.conj()).mean(-1,keepdim=True)
    rotation = torch.polar(torch.ones_like(cross.real),cross.angle())
    return (signal*rotation-clean).abs().square().mean(-1)

def relative_edit(output, raw):
    return (output-raw).abs().square().mean(-1).sqrt()/capture_scale(raw).flatten()

models = frozen(rt,dataset,'cpu')
counterfactual = deepcopy(models[0][0])
for stage, local_stage in zip(counterfactual.priors, models[1][0].priors, strict=True):
    stage.attention_mask = local_stage.attention_mask.clone()
results = {}
with torch.no_grad():
    clean = packets('clean')
    for view in screen.SCREEN_VIEWS:
        wave = clean if view == 'clean' else packets(view)
        normalized = clean/capture_scale(clean)
        report = {}
        changed, masked_errors = [], []
        for name,(model,cut) in zip(screen.CONTEXT_MODES[3:],models,strict=True):
            gate = clean_geometry_weight(wave,cut)
            edit, error = [], []
            for raw, reference in zip(wave.split(8),normalized.split(8),strict=True):
                output = model(raw,clean_cut=cut)
                edit.append(relative_edit(output,raw))
                error.append(aligned_nmse(output,reference))
                if name == screen.CONTEXT_MODES[3]:
                    localized = counterfactual(raw,clean_cut=cut)
                    changed.append(relative_edit(localized,output))
                    masked_errors.append(aligned_nmse(localized,reference))
            report[name] = dict(activated=int((gate>0).sum()), fully_activated=int((gate==1).sum()),
                                rms_edit=describe(edit), aligned_nmse=describe(error))
        report['global_with_local_mask'] = dict(relative_change=describe(changed), aligned_nmse=describe(masked_errors))
        results[view] = report
print(json.dumps(dict(dataset=dataset,n=160,targets=0,TX_reads=0,F_reads=0,context_diagnostics=results),indent=2))
'''
(local/'diagnose_context.py').write_text(text+tail,encoding='utf-8')
runner = (local.parent/'20261128-phase1-lora-wisig-closure-detail-s2026113167-r01'/'run_cpu.py').read_text(encoding='utf-8').replace("data['closure_diagnostics']","data['context_diagnostics']")
(local/'run_cpu.py').write_text(runner,encoding='utf-8')
