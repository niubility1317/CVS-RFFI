"""Complete the 17 December cleanup with retired augmentation caches and old large logs."""
from pathlib import Path
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from n607_retire_20261217 import ROOT, check, idle, info
from n607_deep_20261217 import OUT, save

AUG = {
    'oct': ('20261030-phase2-group1-concat-midPL-threepool-m4-r01-source-augmentation', 1313),
    'nov': ('20261124-phase1-pamf-advisor-external-m96-r01/augmentation', 7162),
}


def one_epoch(d):
    root = d.parents[1]
    files = {p.name for p in d.iterdir()}
    check(files == {'complete.json', 'ids.npy', 'scene.npy', 'x.npy'}, d)
    m = json.loads((d / 'complete.json').read_bytes())
    r = m['request']
    check(m['status'] == 'L_AUGMENTATION_READY' and m['target_reads'] == 0
          and r['protocol_id'] == d.parent.name and r['cache_root'] == str(root)
          and re.fullmatch(r'stage[12]-epoch\d+-p\d+', d.name), d)
    name = r['protocol_id'] + '__' + d.name
    request = root / 'requests' / (name + '.json')
    check(json.loads(request.read_bytes()) == r and request.with_suffix('.done').is_file(), request)
    for f in [Path(r['source_cache']) / 'L_s_x.npy', Path(r['source_cache']) / 'L_s_metadata.npz',
              Path(r['source_contract'])]:
        check(f.is_file() and f.resolve().is_relative_to(ROOT), f)
    p = d / 'x.npy'
    check(p.stat().st_size == 128 + 2048 * m['count'], p)
    return str(p.relative_to(root)), info(p)


def augment(batch, action):
    sub, count = AUG[batch]
    root = ROOT / 'runs' / sub
    backup = OUT / (batch + '_metadata')
    plan, events = OUT / (batch + '.json'), OUT / (batch + '.events')
    check(root.resolve() == root and backup.resolve() == backup, sub)
    if action == 'plan':
        groups = [p for p in root.iterdir() if p.name not in ['requests', 'stop']]
        check(all(re.fullmatch(r'F0|receivers[1-6]-group[1-3]|budget(630|3150|6300)|forwardD2|leaveD[0-3]', p.name) and p.is_dir()
                  and not p.is_symlink() for p in groups), groups)
        dirs = [d for p in groups for d in p.iterdir()]
        check(len(dirs) == count and len(list((root / 'requests').iterdir())) == count * 2, root)
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            rows = dict(pool.map(one_epoch, sorted(dirs)))
        save(plan, rows)
        print(batch, len(rows), sum(s[4] for s in rows.values()))
        return
    rows = json.loads(plan.read_bytes())
    if action == 'verify':
        check(not os.path.lexists(root) and events.read_text().splitlines() == list(rows), root)
        for n in rows:
            p = backup / n
            req = backup / 'requests' / (p.parents[1].name + '__' + p.parent.name + '.json')
            check(not os.path.lexists(p) and req.is_file() and req.with_suffix('.done').is_file()
                  and all((p.parent / f).is_file() for f in ['complete.json', 'ids.npy', 'scene.npy']), n)
        print('VERIFIED', batch, len(rows), sum(s[4] for s in rows.values()))
        return
    check(action == 'apply' and len(rows) == count and not os.path.lexists(backup), sub)
    idle([sub])
    with events.open('x', buffering=1) as out:
        # Only the dedicated cache moves. Its ID, scene and request records remain on this volume.
        root.rename(backup)
        for n, s in rows.items():
            p = backup / n
            check(p.is_relative_to(backup) and '..' not in p.parts and p.name == 'x.npy'
                  and info(p) == s, n)
            p.unlink()
            print(n, file=out)
    print('APPLIED', batch, len(rows))


def logs(action):
    plan, events = OUT / 'logs.json', OUT / 'logs.events'
    if action == 'plan':
        rows = {}
        for n in json.loads((OUT / 'logs.inputs').read_bytes()):
            p = ROOT / n
            check(p.is_relative_to(ROOT / 'runs') and '..' not in p.parts
                  and p.name in ['metrics_epoch.csv', 'metrics_epoch.jsonl', 'actions.jsonl']
                  and re.search('20260[89]', Path(n).parts[1]) and not os.path.lexists(n + '.zst'), n)
            rows[n] = info(p)
        save(plan, rows)
        print('planned', len(rows), sum(s[4] for s in rows.values()))
        return
    rows = json.loads(plan.read_bytes())
    if action == 'verify':
        done = dict(json.loads(line) for line in events.read_text().splitlines())
        saved = 0
        for n, size in done.items():
            z = Path(n + '.zst')
            check(not os.path.lexists(n) and z.is_file() and z.stat().st_size == size, n)
            saved += rows[n][4] - z.stat().st_blocks * 512
        print('archived', len(done), 'of', len(rows), 'net', saved)
        check(set(done) == set(rows), 'missing')
        return
    check(action == 'apply', action)
    with events.open('x', buffering=1) as out:
        for n, s in rows.items():
            p = ROOT / n
            check(info(p) == s and p.name in ('metrics_epoch.csv', 'metrics_epoch.jsonl', 'actions.jsonl'), p)
            idle([Path(n).parts[1]])
            z = Path(n + '.zst')
            with z.open('xb') as dest:
                os.fchmod(dest.fileno(), p.stat().st_mode & 0o777)
                subprocess.run(['zstd', '-q', '-2', '-T2', '-c', '--', n], stdout=dest, check=True)
                os.fsync(dest.fileno())
            with subprocess.Popen(['zstd', '-q', '-dc', '--', str(z)], stdout=subprocess.PIPE) as read:
                subprocess.run(['cmp', '-s', '--', n, '-'], stdin=read.stdout, check=True)
                check(read.wait() == 0, z)
            idle([Path(n).parts[1]])
            check(info(p) == s and z.stat().st_size < s[1], n)
            p.unlink()
            print(json.dumps([n, z.stat().st_size]), file=out)


if __name__ == '__main__':
    check(ROOT == Path.cwd() == ROOT.resolve() and OUT.resolve() == OUT, ROOT)
    batch, action = sys.argv[1:]
    if batch == 'logs':
        logs(action)
    else:
        augment(batch, action)
