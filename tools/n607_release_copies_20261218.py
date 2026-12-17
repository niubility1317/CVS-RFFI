"""Reclaim obsolete transfer copies with matching retained local archives."""
from pathlib import Path
import json
import os
import sys
from n607_retire_20261217 import ROOT, check, idle, info

OUT = ROOT / 'local_artifacts/cleanup_20261218_deep_r02'


def run(action):
    selected = json.loads((OUT / 'matched.json').read_bytes())
    log = OUT / 'archives.events'
    if action == 'verify':
        check(log.read_text().splitlines() == [r[0] for r in selected], 'incomplete')
        check(all(not os.path.lexists(r[0]) for r in selected), 'archive path remains')
        print('VERIFIED', len(selected), sum(r[1][4] for r in selected))
        return
    check(action == 'apply' and len({r[0] for r in selected}) == len(selected), action)
    with log.open('x', buffering=1) as out:
        for i in range(0, len(selected), 100):
            batch = selected[i:i+100]
            idle([Path(r[0]).name for r in batch])
            for name, before, remote_sha, local, local_size, local_mtime, local_sha in batch:
                p = ROOT / name
                check(p.parent in (ROOT, ROOT / 'releases') and p.resolve() == p
                      and name.endswith(('.tar', '.tar.gz', '.tgz', '.zip'))
                      and before[1] == local_size and remote_sha == local_sha
                      and len(remote_sha) == 64 and local and info(p) == before, name)
                p.unlink()
                print(name, file=out)
    print('APPLIED', len(selected))


if __name__ == '__main__':
    check(ROOT == Path.cwd() == ROOT.resolve() and OUT.resolve() == OUT, ROOT)
    run(sys.argv[1])
