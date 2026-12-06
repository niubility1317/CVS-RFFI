from pathlib import Path

path = Path(__file__).with_name('diagnose_shared.py')
base = path.read_text(encoding='utf-8')
begin = base.index('report = {}')
tail = '''report = {}
model, _ = frozen(rt,dataset,'cpu')[0]

def aligned_error(signal, clean):
    unit = signal / capture_scale(signal)
    reference = clean / capture_scale(clean)
    phase = (reference * unit.conj()).mean(dim=-1, keepdim=True).angle()
    aligned = unit * torch.polar(torch.ones_like(phase), phase)
    return (aligned-reference).abs().square().mean(dim=-1)

with torch.no_grad():
    clean = packets('clean')
    for view in screen.SCREEN_VIEWS:
        wave = clean if view == 'clean' else packets(view)
        strength, raw_error, proposal_error = [], [], []
        for raw, reference in zip(wave.split(8), clean.split(8), strict=True):
            proposal = model.restoration(raw)[0][-1]
            strength.append((capture_scale(proposal)/capture_scale(raw)).flatten())
            raw_error.append(aligned_error(raw, reference))
            proposal_error.append(aligned_error(proposal, reference))
        report[view] = dict(relative_proposal_rms=describe(strength), aligned_input_nmse=describe(raw_error),
                            aligned_proposal_nmse=describe(proposal_error))
print(json.dumps(dict(dataset=dataset,n=160,targets=0,TX_reads=0,F_reads=0,waveform=report),indent=2))
'''
path.with_name('diagnose_shared_waveform.py').write_text(base[:begin]+tail,encoding='utf-8')
