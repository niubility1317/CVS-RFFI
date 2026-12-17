"""Dated N607 maintenance. Only archive October D92 work streams, never parse scores."""
from pathlib import Path
import json
import os
import subprocess
import sys
from n607_retire_20261217 import ROOT, check, idle, info

OUT = ROOT / 'local_artifacts/cleanup_20261217_deep'


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream)


def archive(action):
    plan = OUT / 'streams.json'
    if action == 'plan':
        rows = {}
        for p in sorted(ROOT.glob('runs/2026100[12]-phase2-d92-*-joint-repeat-m2-r0[12]/rx*-cvs-daot-rc4-s*/predictions/query_score_work.jsonl')):
            check(not os.path.lexists(str(p) + '.zst'), p)
            rows[str(p.relative_to(ROOT))] = info(p)
        check(len(rows) == 32, len(rows))
        save(plan, rows)
        print('planned', len(rows), sum(s[4] for s in rows.values()))
        return
    rows = json.loads(plan.read_bytes())
    events = OUT / 'streams.events'
    if action == 'verify':
        saved = 0
        done = dict(json.loads(entry) for entry in events.read_text().splitlines())
        for n, newsize in done.items():
            z = Path(n + '.zst')
            check(not os.path.lexists(n) and z.is_file() and z.stat().st_size == newsize, n)
            saved += rows[n][4] - z.stat().st_blocks * 512
        print(len(done), 'archived of', len(rows), 'net', saved)
        check(set(done) == set(rows), 'incomplete')
        return
    check(action == 'apply', action)
    with events.open('x', buffering=1) as log:
        for n, before in rows.items():
            p = ROOT / n
            check(p.name == 'query_score_work.jsonl' and p.parent.name == 'predictions'
                  and p.parts[-4].startswith(('20261001-phase2-d92-', '20261002-phase2-d92-'))
                  and info(p) == before, n)
            idle([p.parts[-4]])
            z = Path(str(p) + '.zst')
            with z.open('xb') as dest:
                os.fchmod(dest.fileno(), p.stat().st_mode & 0o777)
                subprocess.run(['zstd', '-q', '-2', '-T2', '-c', '--', str(p)], stdout=dest, check=True)
                os.fsync(dest.fileno())
            with subprocess.Popen(['zstd', '-q', '-dc', '--', str(z)], stdout=subprocess.PIPE) as read:
                subprocess.run(['cmp', '-s', '--', str(p), '-'], stdin=read.stdout, check=True)
                check(read.wait() == 0, z)
            check(info(p) == before and z.stat().st_size < before[1], n)
            idle([p.parts[-4]])
            p.unlink()
            print(json.dumps([n, z.stat().st_size]), file=log)


if __name__ == '__main__':
    check(Path.cwd() == ROOT == ROOT.resolve() and OUT.resolve() == OUT, ROOT)
    archive(sys.argv[1])
