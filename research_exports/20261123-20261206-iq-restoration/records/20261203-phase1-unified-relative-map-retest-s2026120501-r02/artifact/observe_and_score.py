"""Read verified progress and run two independent CPU scorers after the formal freeze."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
from time import sleep


root = Path(__file__).resolve().parent
artifacts = root.parent
ssh_config = Path('project:/tools/n607_ssh_config')
connection = ['-F', str(ssh_config), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8']
flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


spec = read(root / 'registration-spec.json')
receipt = read(root / 'release/submit.json')
expected = spec['execution']['launch_command'].split()
python, _, _, module, _, runtime = expected
remote = PurePosixPath(receipt['run_root'])
cwd = str(PurePosixPath(runtime).parent)
local_repo = str(root / 'released-code')
run = spec['run_id']


def ssh_python(source, timeout=30):
    result = subprocess.run(['ssh', *connection, '-T', 'N607', shlex.join([python, '-'])],
                            input=source, text=True, encoding='utf-8', capture_output=True,
                            check=True, timeout=timeout, creationflags=flags)
    return json.loads(result.stdout)


STATUS_CODE = r"""
import json
from pathlib import Path
state = Path(RUNROOT) / 'state.json'
print(state.read_text(encoding='utf-8') if state.is_file() else '{}')
""".replace('RUNROOT', repr(str(remote)))


MONITOR_CODE = r"""
import json
from pathlib import Path
import re
import subprocess

directory = Path(RUNROOT)
release = Path(RELEASE)
expected = ARGV

def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def proc_state(pid, argv, gpu=None):
    proc = Path('/proc') / str(pid)
    try:
        cmdline = (proc / 'cmdline').read_bytes().rstrip(b'\x00').decode().split('\x00')
        cwd = str((proc / 'cwd').readlink())
        valid_gpu_env = gpu is None or f'CUDA_VISIBLE_DEVICES={gpu}'.encode() in (proc / 'environ').read_bytes().split(b'\x00')
        return dict(pid=pid, alive=True, command_and_cwd=(cwd == str(release) and cmdline == argv), visible_gpu=valid_gpu_env)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return dict(pid=pid, alive=False, command_and_cwd=False, visible_gpu=False)

def query(kind, fields):
    out = subprocess.check_output(['nvidia-smi', f'--query-{kind}={fields}', '--format=csv,noheader,nounits'], text=True)
    return [line.split(', ') for line in out.splitlines() if ', ' in line]

def log_summary(path):
    if not path.is_file():
        return dict(bytes=0, step=0, scenes_done=0, last=None)
    lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    steps = [int(m[1]) for line in lines if (m := re.search(r'^OBSERVATION_INCREMENT_FIT \w+ (\d+) ', line))]
    errors = [line for line in lines if line.startswith(('ValueError:', 'RuntimeError:', 'FileNotFoundError:', 'FloatingPointError:'))]
    return dict(bytes=path.stat().st_size, step=max(steps, default=0),
                scenes_done=sum(line.startswith('R17_FORMAL_VIEW ') for line in lines),
                source_smoke=any('REAL_SOURCE_NO_QUERY_SMOKE_PASS' in line or 'RELATIVE_MAP_REAL_SOURCE_SMOKE_PASS' in line for line in lines),
                last=lines[-1] if lines else None, error=errors[-1] if errors else None)

state = read(directory / 'state.json')
idx_by_uuid = {uuid: int(index) for index, uuid, free in query('gpu', 'index,uuid,memory.free')}
contexts = {(idx_by_uuid[uuid], int(pid)) for uuid, pid in query('compute-apps', 'gpu_uuid,pid') if uuid in idx_by_uuid}
jobs = {}
for name, item in state.get('workers', {}).items():
    pid, gpu = item['pid'], item['gpu']
    claims = proc_state(pid, [*expected[:-2], 'worker', expected[-1], name, str(gpu)], gpu)
    jobs[name] = dict(claims, gpu=gpu, cuda_bound=(gpu, pid) in contexts)
fit_fields = ('status','steps','seed','training_rows','source_holdout_rows','train_seconds','fit_pair_cache_seconds','parameters','trainable_parameters','peak_cuda_allocated_bytes')
fits = {dataset: {field: proof.get(field) for field in fit_fields}
        for dataset in ('lora','wisig') if (proof := read(directory / dataset / 'fit.json'))}
jobs_names = ('fit-lora','fit-wisig','lora-0','lora-1','wisig-0','wisig-1')
logs = {name: log_summary(directory / (name + '.log')) for name in jobs_names}
print(json.dumps(dict(state=state, controller=proc_state(PID, expected), jobs=jobs, fits=fits, logs=logs,
                       controller_log=log_summary(release / 'controller.log'))))
"""
MONITOR_CODE = MONITOR_CODE.replace('RUNROOT', repr(str(remote))).replace('RELEASE', repr(cwd)).replace('ARGV', repr(expected)).replace('PID', str(receipt['pid']))


def monitor():
    status = ssh_python(MONITOR_CODE)
    last = root / 'last-monitor.json'
    previous = read(last) if last.is_file() else {}
    growing = {name: log['bytes'] > previous.get('logs', {}).get(name, {}).get('bytes', 0)
               for name, log in status['logs'].items()}
    status.update(log_grew=growing, verified_at=datetime.now(timezone.utc).isoformat())
    last.write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
    evidence = root / 'launch-verified.json'
    if status['controller']['command_and_cwd'] and not evidence.exists():
        verified = [name for name, job in status['jobs'].items()
                    if job['command_and_cwd'] and job['visible_gpu'] and job['cuda_bound'] and growing[name]]
        if verified:
            with evidence.open('x', encoding='utf-8') as out:
                json.dump(dict(status, verification='VERIFIED', verified_workers=verified), out, indent=2)
    return status


def scores():
    state = ssh_python(STATUS_CODE)
    if (state.get('run_id'), state.get('status'), state.get('target_truth_read')) != (run, 'PREDICTIONS_FROZEN', False):
        raise ValueError('Independent scoring requires the two frozen current prediction matrices')
    destination = root / 'readback'
    destination.mkdir(exist_ok=False)
    out = root / 'score'
    (out / 'lora').mkdir(parents=True, exist_ok=False)
    (out / 'wisig').mkdir(exist_ok=False)
    environ = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')

    def lora():
        dataset = Path('G:/SAVE/\u6570\u636e\u96c6/F_Research_20261126/FULL wisig/Radio Frequency Fingerprint LoRa Dataset With Multiple Receivers')
        if (dataset / 'multiple_receiver_test.zip').stat().st_size != 11737606817:
            raise ValueError('Wrong official LoRa truth archive')
        subprocess.run(['scp','-r',*connection,*[f'N607:{remote / item}' for item in ('lora','wisig','state.json')],str(destination)],
                       check=True, timeout=600, creationflags=flags)
        control = artifacts/'20261129-phase1-phasegain-formal-r01/controls/lora-r69'
        historical = artifacts/'20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01/formal/predictions'
        panel = artifacts/'20261202-phase1-unified-r17-relative-map-s2026122861-r01/readback/lora/panel.json'
        result = out/'lora/scores.json'
        command = [sys.executable,'-u','-m',module,'score-lora','--root',str(destination),'--control',str(control),
                   '--historical',str(historical),'--data',str(dataset),'--panel',str(panel),'--output',str(result)]
        subprocess.run(command, cwd=local_repo, env=environ, check=True, timeout=1200, creationflags=flags)
        return result

    def wisig():
        remote_score = remote/'score/wisig/scores.json'
        command = ['env', 'CUDA_VISIBLE_DEVICES=', 'OMP_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=1',
                   python, '-u', '-m', module, 'score-wisig', '--project', str(remote.parent.parent), '--output', str(remote_score)]
        cmd = 'cd ' + shlex.quote(cwd) + ' && ' + shlex.join(command)
        subprocess.run(['ssh',*connection,'N607',cmd],check=True,timeout=600,creationflags=flags)
        result = out/'wisig/scores.json'
        subprocess.run(['scp',*connection,f'N607:{remote_score}',str(result)],check=True,timeout=90,creationflags=flags)
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = dict(lora=pool.submit(lora), wisig=pool.submit(wisig))
        artifacts_by_dataset = {name:future.result() for name,future in tasks.items()}
    scores_complete = {}
    for name,path in artifacts_by_dataset.items():
        v = read(path)
        if v.get('status') != 'ANALYZED' or not v.get('truth_last') or v.get('n_physical') != {'lora':30000,'wisig':168000}[name]:
            raise ValueError(f'Incomplete independent {name} scores')
        scores_complete[name] = dict(path=str(path), checks=v['numeric_acceptance'])
    with (out/'complete.json').open('x',encoding='utf-8') as proof:
        json.dump(dict(run_id=run,status='ANALYZED',truth_last=True,datasets=scores_complete),proof,indent=2)
    print(json.dumps(scores_complete),flush=True)



def stage(status, evidence, value):
    path = root/evidence
    if path.is_file():
        return
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2)
    sys.path.insert(0, 'project:/tools')
    import experiment_registry
    experiment_registry.event(Path('project:'), run, status, [str(path)],
                              'VERIFIED exact source fits or complete locked prediction matrices.')


def watch():
    while True:
        try:
            current = monitor()
            s = current['state']
        except (subprocess.SubprocessError, json.JSONDecodeError) as error:
            print(f'Retrying read-only progress after {type(error).__name__}', flush=True)
            sleep(55)
            continue
        if len(current['fits']) == 2 and all(f['steps'] == 4800 and f['status'] == 'FIT_FROZEN' for f in current['fits'].values()):
            stage('TRAINING_COMPLETE', 'training-complete.json', current['fits'])
        if s.get('status') == 'PREDICTIONS_FROZEN':
            stage('PREDICTIONS_COMPLETE', 'predictions-complete.json', s)
            scores()
            return
        if s.get('status') == 'FAILED':
            raise RuntimeError('N607 reported a failed worker; frozen evidence has been preserved')
        sleep(55)


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == 'monitor':
        print(json.dumps(monitor()), flush=True)
    elif len(sys.argv) == 2 and sys.argv[1] == 'watch':
        watch()
    else:
        raise ValueError('Use monitor or watch')
