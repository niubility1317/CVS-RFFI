"""One-time retirement of superseded N607 experiments, 18 December 2026."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import re
import sys
from n607_retire_20261217 import ROOT, idle, check
from n607_retire_20261218 import info, intact, read

OUT = ROOT / 'local_artifacts/cleanup_20261218_deep_r02'
RUNS = ROOT / 'runs'
OLD = ['20261114-phase2-mopc-public-clean-full-m4-r01',
       '20261115-phase2-mopc-clean-affine-resume-m21-r01']
AUTHOR = '20261118-phase2-mopc-author-clean-full-mix3-m3-r02'
SCORE = RUNS / '20261116-phase2-clean-incremental-score-cpu4-r01/jobs'
R49 = '20261216-phase1-iq-cross-replay-wisig-lora-m48-r49'
R51 = '20261216-phase1-iq-cross-replay-recovery-wisig-lora-m48-r51'
R01 = '20261214-phase1-lora-pawr18-practical-m24-r01'
R02 = R01[:-1] + '2'
CE = ('20261010-phase1-standard-ce-baselines-manysig-m56-r01',
      '20261012-phase1-standard-ce-seed-extension-manysig-m52-r01')
ENROLL = {'adv3b02_unfrozen_paperfull_ci_20260723_v7',
          'adv3b02_csil_mopc_cvs_adapter_opt_20260724_v3',
          'adv3b02_mrior_preadapt_ci_20260817_v6'}


def marker(p):
    return read(p) if p.is_file() else {}


def recovered():
    first = read(RUNS / R49 / 'state.json')
    last = read(RUNS / R51 / 'remote_complete.json')
    check(not first['running'] and not last['running'] and not last['failed'] and not last['pending'], R49)
    arms = [f.parent for side in ('lora', 'wisig') for f in (RUNS / R51 / side).glob('*/complete.json')]
    check(len(arms) == 48, R51)
    for row in arms:
        intact([row / n for n in ('final.pt', 'reader.pt', 'frozen.json', 'predictions.npz')])
    m = read(RUNS / R02 / 'front/frozen.json')
    result = read(RUNS / R02 / 'state.json')
    check(m['waveform_run'] == R01 and result['status'] == 'PREDICTIONS_FROZEN'
          and len(set(result['completed'])) == 24, R02)
    for run in (R01, R02):
        intact([RUNS / run / 'front' / n for n in ('branches.pt', 'decisions.pt', 'frozen.json')])
    intact([RUNS / R02 / 'predictions' / arm / 'pred.npy' for arm in result['completed']])
    return first['done']


def author_check():
    marker = read(RUNS / AUTHOR / 'scheduler/complete.json')
    check(marker['status'] == 'COMPLETED_WITH_QUARANTINE' and marker['scored'] == 1062, AUTHOR)
    config = (ROOT / 'preparations' / AUTHOR / 'scheduler.json').read_text()
    check(not any(old in config for old in OLD), 'dependency on the old clean runs')


def eligible(p):
    parts = p.relative_to(RUNS).parts
    d, name = p.parent, p.name
    run = parts[0]
    if run in OLD and len(parts) == 4 and parts[1] == 'tasks' and re.fullmatch(r'B-K(1|5|10|20)\.pt', name):
        score = SCORE / run / d.name
        m, s = marker(d / 'complete.json'), marker(score / 'complete.json')
        if (m.get('status') == 'PREDICTIONS_COMPLETE' and m.get('truth_read') is False
                and m.get('query_fit') is False and s.get('status') == 'SCORED_COMPLETE'
                and s.get('truth_last') is True and s.get('rows') == m.get('rows')
                and s.get('target_feedback') is False and m.get('rows', 0) > 0):
            intact([d / 'predictions.json', score / 'metrics.json'])
            # These two profiles can finish without any iterative fit events.
            trace = d / 'fit.jsonl'
            check(trace.is_file() and (trace.stat().st_size or m.get('profile') in
                  ('protonet_cda', 'tweak_m1')), trace)
            return 'old_clean_B'
    elif run in CE and name == 'initial_smoke.pt' and d.name == 'source':
        m, s = marker(d / 'freeze.json'), marker(d.parent / 'scores/complete.json')
        if (m.get('status') == 'FROZEN' and m.get('checkpoint') == str(d / 'last.pt')
                and s.get('status') == 'SCORED_COMPLETE' and s.get('truth_last') is True):
            intact([d / 'last.pt', d / 'initialization.json', d.parent / 'scores/scores.json'])
            return 'scratch_smoke'
    elif run in ENROLL and d.name == 'predictor' and name == 'enrolled_models.pt':
        cell = d.parent
        if (cell.parent.name == 'cells' and re.search(
                r'__(mopc_hr_paper_full|mrior_sda_then_mopc_hr_paper_full|mopc_hr_official_repo_sequential5_cvs_adapter)__', cell.name)):
            m = marker(cell / 'cell_receipt.json')
            if (m.get('scoring_status') == 'PASS' or m.get('status') == 'PASS') and m.get('cell_id') == cell.name:
                intact([d / 'prediction_artifact.cvspred', d / 'enrollment_receipt.json',
                        d / 'predictor_receipt.json', cell / 'scoring/formal_rows.json',
                        cell / 'scoring/formal_predictions.json', cell / 'scoring/scoring_receipt.json'])
                return 'old_mopc_enrollment'
    elif (len(parts) == 3 and re.search('20260[56][0-3][0-9]', run)
          and name in ('latest_model.pth', 'best_val_model_test_worst_rx.pth')
          and not re.search('paper|repro|baseline|official|final|ablation|staged|resume|stage2|compare|cmp|validation', str(d).lower())):
        intact([d / 'best_val_model.pth', d / 'best_primary_ood_model.pth', d / 'best_strict_udu_model.pth'])
        return 'early_extra_snapshots'
    elif run == R49 and len(parts) == 3 and parts[1] == 'lora' and re.fullmatch(
            r'(DC0|DC1|LR2|HR5)-(fresh|uniform|replay)\.pt', name):
        if 'lora-' + p.stem in read(RUNS / R49 / 'state.json')['done']:
            return 'consumed_r49_stream'
    elif run == R01 and len(parts) == 3 and parts[1] == 'restored' and re.fullmatch(
            r'[\w-]+-(clean|practical_high|practical_mid|practical_low_suburban|practical_high_urban|practical_mid_urban|practical_low_urban)\.npy', name):
        if p.stat().st_size == 131072128:
            return 'replaced_teacher_waveform'


def candidate(n):
    p = ROOT / n
    try:
        s = info(p)
        kind = eligible(p)
        if kind:
            return [kind, n, s]
        return [None, n, 'not eligible']
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        return [None, n, str(exc)]


def plan():
    recovered()
    author_check()
    paths = read(OUT / 'old.inputs') + read(OUT / 'enrolled.inputs')
    for run, pattern in [(R49, 'lora/*.pt'), (R01, 'restored/*.npy')]:
        paths.extend(str(p.relative_to(ROOT)) for p in (RUNS / run).glob(pattern))
    for run in OLD:
        paths.extend(str(p.relative_to(ROOT)) for p in (RUNS / run).glob('tasks/*/B-K*.pt'))
    for run in CE:
        paths.extend(str(p.relative_to(ROOT)) for p in (RUNS / run).glob('*/source/initial_smoke.pt'))
    with ThreadPoolExecutor(6) as pool:
        result = list(pool.map(candidate, sorted(set(paths))))
    rows = [r for r in result if r[0]]
    with (OUT / 'old.json').open('x') as f:
        json.dump(rows, f)
    with (OUT / 'old.skip').open('x') as f:
        json.dump([r for r in result if not r[0]], f)
    print('eligible', Counter(r[0] for r in rows), sum(r[2][4] for r in rows), 'skipped', len(result)-len(rows))


def prune(action):
    if action == 'plan':
        return plan()
    rows = read(OUT / 'old.json')
    events = OUT / 'old.events'
    recovered()
    author_check()
    if action == 'verify':
        check(events.read_text().splitlines() == [r[1] for r in rows], 'incomplete removal')
        for kind, n, s in rows:
            check(not os.path.lexists(n), n)
            if kind != 'replaced_teacher_waveform':
                check(eligible(ROOT / n) == kind, n)
        print('VERIFIED', len(rows), sum(s[4] for _, _, s in rows))
        return
    check(action == 'apply', action)
    with events.open('x', buffering=1) as out:
        for i in range(0, len(rows), 160):
            batch = rows[i:i+160]
            idle({Path(n).parts[1] for k, n, s in batch} | {R51, R02})
            for kind, n, s in batch:
                p = ROOT / n
                check(info(p) == s and eligible(p) == kind, p)
                p.unlink()
                print(n, file=out)
    print('APPLIED', len(rows))


def pairs(action):
    events = OUT / 'links.events'
    names = read(OUT / 'links.inputs')
    if action == 'verify':
        saved = count = 0
        entries = [json.loads(line) for line in events.read_text().splitlines()]
        check([x[0] for x in entries] == names, 'partial')
        for n, state, retained, digest in entries:
            if not retained:
                continue
            p = ROOT / n
            k = p.parents[1] / p.name
            check(p.samefile(k) and k.stat().st_ino == retained[0]
                  and hashlib.sha256(k.read_bytes()).hexdigest() == digest, p)
            saved += state[4]
            count += 1
        print('VERIFIED', count, saved, 'unchanged', len(names)-count)
        return
    check(action == 'apply', action)
    with events.open('x', buffering=1) as out:
        for i in range(0, len(names), 100):
            batch = names[i:i+100]
            idle(set(Path(n).parts[1] for n in batch))
            for n in batch:
                p = ROOT / n
                check(p.is_relative_to(RUNS) and p.parts[-3:] == ('source','segment50','final_ssdg.pth')
                      and Path(n).parts[1].startswith(('202610','202611')), n)
                k = p.parents[1] / p.name
                row = [n, None, None, None]
                if (k.is_file() and p.is_file() and not p.samefile(k)
                        and p.stat().st_nlink == k.stat().st_nlink == 1
                        and p.stat().st_size == k.stat().st_size and p.stat().st_mode == k.stat().st_mode
                        and p.stat().st_gid == k.stat().st_gid
                        and marker(k.parent/'complete.json').get('status') == 'SOURCE_FROZEN'
                        and marker(p.parent/'complete.json').get('status') == 'SOURCE_FROZEN'):
                    a, b = info(p), info(k)
                    data = k.read_bytes()
                    if p.read_bytes() == data:
                        row = [n, a, b, hashlib.sha256(data).hexdigest()]
                        check(info(p) == a and info(k) == b, p)
                        tmp = p.with_name(p.name+'.dup-20261218-r02')
                        os.link(k, tmp)
                        os.replace(tmp, p)
                print(json.dumps(row), file=out)


if __name__ == '__main__':
    check(Path.cwd() == ROOT == ROOT.resolve() and OUT.resolve() == OUT, ROOT)
    {'old':prune,'links':pairs}[sys.argv[1]](sys.argv[2])
