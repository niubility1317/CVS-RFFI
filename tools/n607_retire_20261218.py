"""Retire only verified inactive derivatives from the December 18 inventory."""
from collections import Counter
from pathlib import Path
import json
import os
import re
import stat
import sys
from n607_retire_20261217 import ROOT, check, idle

OUT = ROOT / 'local_artifacts/cleanup_20261218_deep'
RUNS = ROOT / 'runs'
PLAN = OUT / 'retire.json'
EVENTS = OUT / 'retire.events'
PAWR = '20261214-phase1-lora-pawr18-practical-m24-r02'
LINEAGE = '20261021-phase1-T1-DURA-G-lineage-m35-r01'
HARD = '20261126-phase1-wisig-dura-hardmix-s2026092701-m3-r01'
SHARDS = {67, 68, 71, 72, 74, 75, 78, 80, 81, 82, 85, 87, 88, 89, 90}
RESUME = {26, 28, 31, 36, 37, 38}
SOURCES = {44: r'source', 47: r'fresh|replay|uniform', 51: r'(?:DC0|DC1|HR5|LR2)-(?:fresh|replay|uniform)',
           52: r'NA(?:0\d|1[0-5])-(?:uniform|fresh)'}
SCENES = {'clean', 'practical_high', 'practical_mid', 'practical_low_suburban',
          'practical_high_urban', 'practical_mid_urban', 'practical_low_urban'}


def read(p):
    return json.loads(p.read_bytes())


def intact(paths):
    for p in paths:
        check(p.is_file() and p.stat().st_size > 0, p)


def info(p):
    s = p.lstat()
    check(p.resolve() == p and p.is_relative_to(RUNS) and '..' not in p.parts
          and stat.S_ISREG(s.st_mode) and s.st_uid == os.getuid() and s.st_nlink == 1
          and s.st_dev == ROOT.stat().st_dev, p)
    return [s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_blocks * 512]


def complete_iq(d, rid):
    check(rid in SHARDS | RESUME | SOURCES.keys(), d)
    status = read(d / 'remote_complete.json')
    check(status['pending'] == [] and status['failed'] == status['running'] == {} and status['done'], d)
    row_count = int(re.search(r'-m(\d+)-r\d+$', d.name)[1])
    arms = [p.parent for side in ('lora', 'wisig') for p in (d / side).glob('*/complete.json')]
    check(len(arms) == row_count, (d, row_count, len(arms)))
    for row in arms:
        intact([row / f for f in ('final.pt', 'predictions.npz', 'frozen.json', 'complete.json')])
        check(set(read(row / 'complete.json')['views']) == SCENES, row)
    return arms


def select(d):
    if d.name == LINEAGE:
        stages = list(d.glob('*/source/r69/final.pt'))
        check(len(stages) == 35, d)
        for final in stages:
            intact([final])
            check(read(final.parents[1] / 'complete.json')['status'] == 'SOURCE_FROZEN', final)
        for label in ('ManySig', 'ManyRx'):
            cache = d / 'g_data' / label
            intact([cache / v for v in ['physical_ids.npy', 'clean.npy', 'day.npy', 'rx.npy']])
            cfg = read(cache / 'complete.json')
            check(cfg['status'] == 'ALL_SOURCE_OBSERVATIONS_READY' and cfg['epochs'] == 20, cache)
            for i in range(1, 21):
                sub = cache / 'epochs' / f'{i:02d}'
                m = read(sub / 'complete.json')
                check(m['epoch'] == i and m['count'] == cfg['count'] and m['target_reads'] == 0, sub)
                for item in ('received', 'coarse', 'coefficients', 'kernel', 'variance'):
                    yield 'oct_training_arrays', sub / (item + '.npy')
    elif d.name == HARD:
        for arm in ('balanced', 'hard', 'scratch'):
            folder = d / 'models' / arm
            check(read(folder / 'complete.json')['status'] == 'SOURCE_FROZEN', folder)
            intact([folder / ('r69/final.pt' if arm == 'scratch' else 'final.pt')])
        for i in range(1, 31):
            folder = d / 'source' / f'{i:02d}'
            m = read(folder / 'complete.json')
            check(m['status'] == 'SOURCE_EPOCH_COMPLETE' and m['epoch'] == i, folder)
            intact([folder / 'scenes.npz'])
            for name in ('balanced', 'hard', 'coarse', 'coefficients', 'kernel', 'variance'):
                p = folder / (name + '.npy')
                if p.is_file():
                    yield 'nov_training_arrays', p
    elif d.name == PAWR:
        state = read(d / 'state.json')
        check(state['status'] == 'PREDICTIONS_FROZEN' and len(set(state['completed'])) == 24, d)
        intact([d / 'front/frozen.json', d / 'front/branches.pt', d / 'front/decisions.pt'])
        for arm in state['completed']:
            intact([d / 'predictions' / arm / s for s in ('complete.json', 'pred.npy')])
        files = list((d / 'restored').glob('*.npy'))
        check(len(files) == 105 and all(p.stem.split('-')[-1] in SCENES for p in files), d)
        for p in files:
            yield 'dec_restored_iq', p
    elif re.fullmatch(r'2026102[01]-diagnostic-restoration-[\w-]+-formal-analytic-TX-s2026092701-m\d+-r\d+', d.name):
        check(read(d / 'complete.json')['status'] == 'ANALYZED', d)
        intact([d / 'physical_ids.npy', d / 'summary.json', d / 'resolved_config.json'])
        m = read(d / 'feature_complete.json')
        check(m['status'] == 'FEATURES_COMPLETE' and m['count'] == 168000 and set(m['views']) == SCENES, d)
        for p in (d / 'features').glob('*.npy'):
            scene, variant, group = p.stem.split('__')
            check(scene in SCENES and group in ('combined', 'mirror', 'reference', 'spectral'), p)
            if variant not in {'raw', 'r46_350521', 'r17_unshared', 'r17_unroll_unshared'}:
                yield 'oct_diagnostic_arrays', p
    else:
        check(re.fullmatch(r'2026121[567]-phase1-iq-[\w-]+-m\d+-r\d+', d.name), d)
        rid = int(d.name.rsplit('-r', 1)[1])
        arms = complete_iq(d, rid)
        if rid in RESUME:
            for row in arms:
                for p in row.glob('recovery-*.pt'):
                    if re.fullmatch(r'recovery-\d+\.pt', p.name):
                        yield 'dec_resume', p
        else:
            pattern = r'shard[BC]?[0-3]' if rid in SHARDS else SOURCES[rid]
            for side in ('lora', 'wisig'):
                for p in (d / side).glob('*.pt'):
                    if re.fullmatch(pattern, p.stem):
                        yield 'dec_training_streams', p


def plan():
    rows = []
    skipped = {}
    for name in read(OUT / 'retire.inputs'):
        d = RUNS / name
        check(d.name == name and d.resolve() == d, d)
        try:
            group = [[kind, str(p.relative_to(ROOT)), info(p)] for kind, p in select(d)]
        except (OSError, RuntimeError, KeyError, ValueError) as e:
            skipped[name] = str(e)
            continue
        if not group:
            skipped[name] = 'no eligible files'
        rows.extend(group)
    check(len(rows) == len(set(r[1] for r in rows)), 'duplicate paths')
    with PLAN.open('x') as f:
        json.dump(rows, f)
    with (OUT / 'retire.skipped').open('x') as f:
        json.dump(skipped, f)
    print(Counter(k for k, _, _ in rows), sum(s[4] for _, _, s in rows), skipped)


def apply():
    rows = read(PLAN)
    with EVENTS.open('x', buffering=1) as out:
        for name in sorted({Path(n).parts[1] for _, n, _ in rows}):
            group = [(k, n, s) for k, n, s in rows if Path(n).parts[1] == name]
            idle([name])
            live = {(k, str(p.relative_to(ROOT))) for k, p in select(RUNS / name)}
            check(all((k, n) in live for k, n, s in group), name)
            for k, n, s in group:
                p = ROOT / n
                check(info(p) == s, p)
                p.unlink()
                print(n, file=out)
    print('APPLIED', len(rows))


def verify():
    rows = read(PLAN)
    done = EVENTS.read_text().splitlines()
    check(sorted(done) == sorted(n for k, n, s in rows) and all(not os.path.lexists(n) for n in done), 'incomplete')
    count = 0
    for name in sorted({Path(n).parts[1] for n in done}):
        d = RUNS / name
        if name.startswith('202612') and name != PAWR:
            count += len(complete_iq(d, int(name[-2:])))
        elif name in {LINEAGE, HARD}:
            list(select(d))
        elif name == PAWR:
            intact([d / 'front/branches.pt', d / 'front/decisions.pt'])
            for arm in read(d / 'state.json')['completed']:
                intact([d / 'predictions' / arm / 'pred.npy'])
        else:
            intact([d / 'physical_ids.npy', d / 'summary.json', d / 'complete.json'])
    print('VERIFIED', len(done), sum(s[4] for _, _, s in rows), 'retained IQ arms', count)


if __name__ == '__main__':
    check(Path.cwd() == ROOT == ROOT.resolve() and OUT.resolve() == OUT, ROOT)
    {'plan': plan, 'apply': apply, 'verify': verify}[sys.argv[1]]()
