"""Transfer the existing CIS run's queue to a memory-based parallel owner.

The already-running training process is adopted by PID; all later workers
execute the unchanged original release and retain their existing output roots.
"""
import argparse
from collections import Counter, deque
import os
from pathlib import Path
import signal
import subprocess
import time

from . import cis_comparison_run as original
from . import ra_author_pl as base


def _alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z'
    except FileNotFoundError:
        return False


def _argv(pid):
    try:
        return Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1]
    except FileNotFoundError:
        return []


def _children(pid):
    result = subprocess.run(['ps', '-o', 'pid=', '--ppid', str(pid)], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr)
    return {int(line.strip()) for line in result.stdout.splitlines() if line.strip()}


def _marker(root, job):
    kind, method, seed = job
    row = f'{method}-{seed}'
    folder = root / ('F' if kind == 'train' else 'predictions') / row
    try:
        record = base._read(folder / 'complete.json')
    except (FileNotFoundError, ValueError):
        return False
    expected = 'SOURCE_FROZEN' if kind == 'train' else 'PREDICTIONS_FROZEN'
    return record.get('status') == expected and record.get('seed') == seed


def _snapshot(pid, old_rt):
    """Pause only our dispatcher; reconcile its actual children before transfer."""
    root = Path(old_rt['run_root'])
    dispatcher = ['-m', 'experiments.pamf_lora_main.cis_comparison_run', 'dispatch',
                  str(Path(old_rt['release_root']) / 'runtime.json')]
    for _ in range(10):
        cmd = _argv(pid)
        if not _alive(pid) or not all(part in cmd for part in dispatcher):
            raise RuntimeError('Original dispatcher PID or command changed')
        os.kill(pid, signal.SIGSTOP)
        try:
            time.sleep(.1)
            state = base._read(root / 'state.json')
            if state['status'] != 'RUNNING':
                raise ValueError('Original dispatcher is not in a transferable state')
            active = {int(gpu): dict(info) for gpu, info in state['active'].items()}
            active_pids = {int(info['pid']) for info in active.values()}
            children = _children(pid)
            if children != active_pids:
                raise ValueError('Controller state and owned child list differ')
            for info in active.values():
                job = (info['kind'], info['method'], int(info['seed']))
                child = int(info['pid'])
                if _alive(child):
                    config = str(root / 'configs' / f'{job[0]}-{job[1]}-{job[2]}.json')
                    args = _argv(child)
                    if (original.__name__ not in args or job[0] not in args or config not in args):
                        raise ValueError('An active child does not belong to this run')
                elif not _marker(root, job):
                    raise ValueError('An exited child lacks a frozen artifact')
        except (ValueError, KeyError, FileNotFoundError):
            os.kill(pid, signal.SIGCONT)
            time.sleep(1)
            continue
        except BaseException:
            os.kill(pid, signal.SIGCONT)
            raise
        # Only the checked dispatcher is stopped. Its worker processes continue.
        os.kill(pid, signal.SIGKILL)
        for _ in range(50):
            if not _alive(pid):
                return state
            time.sleep(.1)
        raise RuntimeError('Old dispatcher did not exit after ownership transfer')
    raise RuntimeError('Could not obtain a consistent running queue snapshot')


def _available(allowed, active):
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                    '--format=csv,noheader,nounits'], text=True)
    values = [tuple(int(x.strip()) for x in row.split(',')) for row in rows.splitlines()]
    return [gpu for gpu, free in sorted(values, key=lambda item: (-item[1], item[0]))
            if gpu in allowed and gpu not in active and free >= 8192]


def _priority(pending):
    rank = {'star_b': 0, 'sdg': 1, 'drift': 2, 'ibrff': 3, 'resnet18': 4, 'riei': 5}
    return deque(sorted((tuple(item) for item in pending),
                        key=lambda item: (0 if item[0] == 'predict' else 1, rank[item[1]])))


def _single_seed(pending):
    """Cancel only queued extra-seed work; preserve completed/frozen predictions."""
    kept, removed = [], []
    for item in pending:
        job = tuple(item)
        (removed if job[0] == 'train' and int(job[2]) != original.PILOT else kept).append(job)
    return _priority(kept), removed


def dispatch(rt):
    root = Path(rt['run_root'])
    root.mkdir(parents=True, exist_ok=False)
    old_rt = base._read(rt['original_runtime'])
    if old_rt['run_id'] != original.RUN or Path(old_rt['run_root']).name != original.RUN:
        raise ValueError('Unexpected original CIS experiment')
    original_root = Path(old_rt['run_root'])
    takeover = _snapshot(rt['original_controller_pid'], old_rt)
    pending, removed = _single_seed(takeover['pending'])
    base._write(root / 'takeover.json', dict(original_run=original.RUN,
                previous_controller=rt['original_controller_pid'],
                adopted=takeover['active'], pending=list(pending), removed_extra_seed_jobs=removed,
                requested_seeds=[original.PILOT], target_reads=0))
    completed = list(takeover['completed'])
    failed = dict(takeover['failed'])
    decisions = dict(takeover['source_decisions'])
    active = {int(gpu): (None, (info['kind'], info['method'], int(info['seed'])), int(info['pid']))
              for gpu, info in takeover['active'].items()}
    source_failures = Counter()
    systemic_stop = False
    try:
        while pending or active:
            for gpu, (child, job, pid) in list(active.items()):
                code = (None if _alive(pid) else (0 if _marker(original_root, job) else 1)) if child is None else child.poll()
                if code is None:
                    continue
                del active[gpu]
                kind, method, seed = job
                row = f'{method}-{seed}'
                if code:
                    failed[f'{kind}-{row}'] = f'worker exit {code}'
                    if kind == 'train':
                        log = original_root / 'logs' / f'{kind}-{row}.log'
                        lines = [line.strip() for line in log.read_text(encoding='utf-8', errors='replace')
                                 .splitlines() if line.strip()]
                        signature = lines[-1] if lines else f'worker exit {code}'
                        source_failures[signature] += 1
                        if source_failures[signature] >= 2:
                            systemic_stop = True
                            failed['systemic_stop'] = f'Two matching source failures: {signature}'
                            pending = deque(item for item in pending if item[0] == 'predict')
                    continue
                if kind == 'train':
                    frozen = base._read(original_root / 'F' / row / 'complete.json')
                    if seed == original.PILOT:
                        val = frozen['validation']
                        decision = dict(pilot=seed, validation=val, threshold=original.SOURCE_FLOOR,
                                        extra_seeds=[], single_seed_by_user=True, target_reads=0)
                        decisions[method] = decision
                        base._write(original_root / 'source_decisions' / f'{method}.json', decision)
                    pending.appendleft(('predict', method, seed))
                else:
                    completed.append(row)
                print('CIS_PARALLEL_COMPLETE', kind, row, flush=True)
            free = _available(rt['allowed_gpus'], active)
            for gpu in free:
                if len(active) >= rt['max_workers'] or not pending:
                    break
                kind, method, seed = pending.popleft()
                child = original._job(old_rt, kind, method, seed, gpu)
                active[gpu] = (child, (kind, method, seed), child.pid)
            base._write(original_root / 'state.json', dict(status='RUNNING', completed=completed,
                        failed=failed, source_decisions=decisions, pending=list(pending),
                        active={str(gpu): dict(kind=job[0], method=job[1], seed=job[2], pid=pid)
                                for gpu, (_, job, pid) in active.items()}, u_cache=takeover['u_cache'],
                        controller='parallel_takeover', requested_seeds=[original.PILOT]), update=True)
            time.sleep(15)
        base._write(original_root / 'state.json', dict(status='FINISHED' if not failed else 'PARTIAL_FAILED',
                    completed=completed, failed=failed, source_decisions=decisions,
                    target_truth_read=False, controller='parallel_takeover',
                    requested_seeds=[original.PILOT]), update=True)
    except Exception as error:
        base._write(original_root / 'state.json', dict(status='FAILED', error=str(error),
                    completed=completed, failed=failed), update=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('dispatch',))
    parser.add_argument('runtime', type=Path)
    arguments = parser.parse_args()
    dispatch(base._read(arguments.runtime))
