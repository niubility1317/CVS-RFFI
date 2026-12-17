"""Deduplicate immutable report snapshots in historical, unpacked October releases."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
import sys
from n607_retire_20261217 import ROOT, check, idle, info

OUT = ROOT / 'local_artifacts/cleanup_20261218_deep'
MASTER = 'pamf_action_fidelity_20261019_r13'
PLAN = OUT / 'copies.json'
EVENTS = OUT / 'copies.events'


def inspect_release(d):
    landed = d / 'landing.json'
    if not landed.is_file() or d.resolve() != d or (d / '.git').exists():
        return []
    m = json.loads(landed.read_bytes())
    if m.get('status') != 'LANDED_COMPILED' or m.get('cwd') != str(d) or not m.get('archive_SHA_match'):
        return []
    rows = []
    for rel, size in inputs.items():
        name = Path(rel)
        check(name.parts[:2] == ('automation_reports', 'CV-SincNet')
              and '..' not in name.parts and name.suffix in ('.json', '.csv'), rel)
        p = d / rel
        if p.is_file() and p.stat().st_size == size and p.stat().st_nlink == 1:
            rows.append([d.name, rel, info(p), p.stat().st_mode])
    return rows


def verify():
    count = saved = 0
    checked = set()
    for line in EVENTS.read_text().splitlines():
        release, rel, before, inode = json.loads(line)
        keep = ROOT / 'releases' / MASTER / rel
        p = ROOT / 'releases' / release / rel
        if inode is None:
            check(info(p) == before, p)
            continue
        check(keep.samefile(p) and keep.stat().st_ino == inode and p.stat().st_size == before[1], p)
        checked.add(rel)
        count += 1
        saved += before[4]
    expected = [r for r in json.loads(PLAN.read_bytes()) if r[0] != MASTER]
    check(len(EVENTS.read_text().splitlines()) == len(expected), 'incomplete')
    print('VERIFIED', count, saved, 'distinct retained', len(checked), 'unchanged', len(expected)-count)


def apply():
    rows = json.loads(PLAN.read_bytes())
    idle(set(row[0] for row in rows))
    masters = {}
    for name, rel, state, mode in rows:
        if name == MASTER:
            p = ROOT / 'releases' / name / rel
            check(info(p) == state, p)
            masters[rel] = p, p.read_bytes(), state, mode
    check(len(masters) > 0, MASTER)

    def compare(row):
        name, rel, before, mode = row
        p = ROOT / 'releases' / name / rel
        check(info(p) == before, p)
        if rel not in masters:
            return False
        keep, data, state, master_mode = masters[rel]
        return mode == master_mode and p.stat().st_gid == keep.stat().st_gid and p.read_bytes() == data

    pending = [r for r in rows if r[0] != MASTER]
    with EVENTS.open('x', buffering=1) as out, ThreadPoolExecutor(4) as pool:
        for n in range(0, len(pending), 200):
            batch = pending[n:n + 200]
            idle({MASTER} | {r[0] for r in batch})
            for (name, rel, before, mode), equal in zip(batch, pool.map(compare, batch)):
                inode = None
                if equal:
                    keep, data, state, _ = masters[rel]
                    p = ROOT / 'releases' / name / rel
                    s = keep.stat()
                    check((s.st_ino, s.st_size, s.st_mtime_ns) == tuple(state[:3]) and info(p) == before, p)
                    tmp = p.with_name(p.name + '.link_20261218')
                    os.link(keep, tmp)
                    os.replace(tmp, p)
                    inode = s.st_ino
                print(json.dumps([name, rel, before, inode]), file=out)


if __name__ == '__main__':
    check(Path.cwd() == ROOT == ROOT.resolve() and OUT.resolve() == OUT, ROOT)
    action = sys.argv[1]
    if action == 'plan':
        inputs = json.loads((OUT / 'reports.inputs').read_bytes())
        dirs = sorted(d for d in (ROOT / 'releases').glob('pamf_*')
                      if re.fullmatch(r'pamf_[\w-]+_202610(19|20|21)_r\d+', d.name))
        with ThreadPoolExecutor(5) as pool:
            rows = [r for group in pool.map(inspect_release, dirs) for r in group]
        check(any(r[0] == MASTER for r in rows), MASTER)
        with PLAN.open('x') as out:
            json.dump(rows, out)
        print('candidate files', len(rows), sum(r[2][4] for r in rows))
    elif action == 'apply':
        apply()
    elif action == 'verify':
        verify()
    else:
        raise ValueError(action)
