from pathlib import Path
import json
import re
import subprocess

RUN = '20261126-phase1-lora-w24-third-prior-s2026112991-r01'
OUTER = '20261125-phase1-lora-w24-formal-outer-objective-s2026092702-r01'


def summarize(root):
    release = root.parent.parent / 'releases' / f'{root.name}-release'
    submit = json.loads((release/'submit.json').read_text())
    controller = Path('/proc') / str(submit['pid'])
    try:
        pid_cmd = (controller/'cmdline').read_bytes().split(b'\0')
        live = (str(release/'runtime.json').encode() in pid_cmd
                and (controller/'cwd').readlink() == release)
    except FileNotFoundError:
        live = False
    result = dict(run=root.name, pid=submit['pid'], live=live, state=json.loads((root/'state.json').read_text()))
    if root.name == OUTER:
        return dict(result, completed_shards=len(list(root.glob('predictions/*/complete.json'))),
                    receivers_predicted=len(list(root.glob('predictions/*/*.npz'))))
    result['fit'] = {}
    for arm in ('two','three'):
        rows = (root/f'{arm}-fit.log').read_text(errors='replace').splitlines()
        steps = [int(row.split()[1]) for row in rows if row.startswith('CHANNEL_BLIND_FIT ')]
        finished = root/arm/f'w24_{arm}_prior-complete.json'
        fitted = json.loads(finished.read_text()) if finished.exists() else {}
        result['fit'][arm] = dict(last_step=steps[-1] if steps else None,
            log_bytes=(root/f'{arm}-fit.log').stat().st_size,
            error=next((row for row in reversed(rows) if re.match(r'^[A-Z][a-zA-Z]*(Error|Exception):', row)),None),
            frozen={k:fitted[k] for k in ('parameters','steps','n_fit','n_held','n_calibration',
                                          'worker_seconds','peak_cuda_allocated_bytes','held_waveform',
                                          'held_trajectory','prior_gradient_norms') if k in fitted})
    for route in ('full_native','native_residual_w24_v1'):
        path = root/route/'source-scores.json'
        if path.exists():
            raw = json.loads(path.read_text())
            result[route] = dict(status=raw['status'], truth_last=raw['source_truth_last'],
                                 target_reads=raw['target_reads'], n_packets=raw['n_packets'],
                                 modes={name:dict(six=v['six_correct'], low=v['low_urban_correct'],
                                                   clean=v['by_scene']['clean'], repairs=v['six_corr'],
                                                   harms=v['six_harm'], by_receiver=v['net_six_by_rx'])
                                        for name,v in raw['scores'].items()},
                                 contrasts=raw['paired_contrasts'])
    return result


if __name__ == '__main__':
    project=Path.cwd()
    print(json.dumps([summarize(project/'runs'/name) for name in (RUN, OUTER)]))
