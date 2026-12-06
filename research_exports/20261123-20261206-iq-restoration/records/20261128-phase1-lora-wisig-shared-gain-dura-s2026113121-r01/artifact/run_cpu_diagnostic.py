import json
from pathlib import Path
import subprocess
import sys

script = Path(sys.argv[1])
dataset = sys.argv[2]
call = ['ssh', '-F', 'project:/tools/n607_ssh_config', '-o', 'BatchMode=yes', '-o',
        'ConnectTimeout=8', '-T', 'N607', '<host-home>/.conda/envs/CVS-RFFI/bin/python',
        '-', dataset]
done = subprocess.run(call, input=script.read_bytes(), capture_output=True, check=False)
if done.returncode:
    sys.stderr.write(done.stderr.decode('utf-8', errors='replace'))
    sys.exit(done.returncode)
data = json.loads(done.stdout)
assert data['dataset'] == dataset and not data.get('target_reads', data.get('targets'))
folder = script.parent / 'readback'
folder.mkdir(exist_ok=True)
with (folder/f'{dataset}-{script.stem}.json').open('x', encoding='utf-8') as out:
    json.dump(data, out, ensure_ascii=False, indent=2)
if 'results' in data:
    summary = {view: {name: [d['activated'],d['fully_activated'],d['edit_rms_before']['median'],
                              d['edit_rms_after']['median']] for name,d in arms.items()}
               for view,arms in data['results'].items()}
elif 'waveform' in data:
    summary = {view: {metric: result['median'] for metric, result in stats.items()}
               for view,stats in data['waveform'].items()}
else:
    def sample(row):
        metrics = ('block_scalar_residual', 'adjacent_phase_drift', 'adjacent_residual_coherence')
        return [row[name]['median'] for name in metrics]
    summary = {'actual': sample(data['actual'])}
    for name in ('generic', 'structured'):
        row = data['severity_matched_' + name]
        summary[name] = sample(row['medians']) + [row['median_strength_error']]
print(json.dumps({dataset: summary}, ensure_ascii=False))
